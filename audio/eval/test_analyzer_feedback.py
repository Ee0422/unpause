"""Deterministic unit tests for Stage 2 (`audio/analyzer/`) and Stage 3 (`audio/feedback/`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ai.fusion import load_signal_events
from audio.analyzer.metrics import RollingAnalyzer
from audio.analyzer.scorer import (
    compute_session_score,
    extract_audio_feature_exports,
    write_audio_features_json,
)
from audio.features.vad import PauseInterval
from audio.feedback.echo_gate import HalfDuplexEchoGate
from audio.feedback.policy import CoachingPolicy
from audio.feedback.tts import MockTTSBackend
from audio.schemas import AcousticFeatures, DisfluencyHit, TranscriptWindow, WordToken


def _make_acoustic(
    t_ms: int,
    *,
    window_ms: int = 8000,
    is_speech: bool = True,
    voiced_ratio: float = 0.80,
    voiced_frame_count: int = 120,
    rms_dbfs: float = -22.0,
    rms_std_dbfs: float = 3.5,
    rms_drop_db: float = 2.0,
    pitch_std_semitones: float = 2.2,
    pitch_range_p90_p10_semitones: float = 5.0,
    active_pause_ms: int = 0,
) -> AcousticFeatures:
    return AcousticFeatures(
        t_ms=t_ms,
        window_ms=window_ms,
        is_speech=is_speech,
        speech_prob=0.92 if is_speech else 0.05,
        rms_dbfs=rms_dbfs,
        rms_std_dbfs=rms_std_dbfs,
        rms_drop_db=rms_drop_db,
        pitch_semitones=0.0 if is_speech else None,
        pitch_std_semitones=pitch_std_semitones,
        pitch_range_p90_p10_semitones=pitch_range_p90_p10_semitones,
        active_pause_ms=active_pause_ms,
        voiced_ratio=voiced_ratio,
        voiced_frame_count=voiced_frame_count,
    )


def _make_transcript(
    t_ms: int,
    *,
    effective_window_ms: int = 8000,
    word_count: int = 20,
    filler_count: int = 0,
    repetition_count: int = 0,
    hedge_count: int = 0,
    mean_word_confidence: float = 0.90,
) -> TranscriptWindow:
    win_start = max(0, t_ms - 8000)
    words = tuple(
        WordToken(
            word="word",
            start_ms=win_start + i * 320,
            end_ms=win_start + i * 320 + 220,
            probability=mean_word_confidence,
        )
        for i in range(word_count)
    )
    disfluencies = tuple(
        DisfluencyHit(
            t_ms=win_start + 500 + i * 1000,
            end_ms=win_start + 700 + i * 1000,
            text="um",
            kind="filler",
            confidence=0.80,
        )
        for i in range(filler_count)
    )
    return TranscriptWindow(
        window_start_ms=win_start,
        window_end_ms=t_ms,
        effective_window_ms=effective_window_ms,
        text=" ".join(w.word for w in words),
        words=words,
        disfluencies=disfluencies,
        word_count=word_count,
        filler_count=filler_count,
        repetition_count=repetition_count,
        hedge_count=hedge_count,
        mean_word_confidence=mean_word_confidence,
        language="en",
    )


class TestStage2Analyzer(unittest.TestCase):
    def test_minimum_speech_gate_prevents_false_fails_on_silence_or_short_bursts(self) -> None:
        analyzer = RollingAnalyzer()
        # Below 4000 ms effective window and low voiced_ratio -> must pass neutrally
        m = analyzer.evaluate(
            t_ms=2000,
            acoustic=_make_acoustic(t_ms=2000, is_speech=False, voiced_ratio=0.05, voiced_frame_count=3, rms_drop_db=14.0),
            transcript=_make_transcript(t_ms=2000, effective_window_ms=2000, word_count=2, mean_word_confidence=0.20),
        )
        self.assertFalse(m.has_sufficient_speech)
        self.assertTrue(m.pace_passed)
        self.assertTrue(m.fluency_passed)
        self.assertTrue(m.steadiness_passed)
        self.assertTrue(m.clarity_passed)
        self.assertLess(analyzer.last_compute_ms, 50.0)

    def test_clarity_confidence_floor_050_vs_075(self) -> None:
        analyzer = RollingAnalyzer()
        # 0.55 word confidence with clean disfluency/hedge/fragment ratios -> clarity_index ~0.80 -> PASS
        m_ok = analyzer.evaluate(
            t_ms=10000,
            acoustic=_make_acoustic(t_ms=10000),
            transcript=_make_transcript(t_ms=10000, mean_word_confidence=0.55),
        )
        self.assertTrue(m_ok.clarity_passed)

        # 0.45 word confidence (< 0.50 floor) -> FAIL
        m_low = analyzer.evaluate(
            t_ms=12000,
            acoustic=_make_acoustic(t_ms=12000),
            transcript=_make_transcript(t_ms=12000, mean_word_confidence=0.45),
        )
        self.assertFalse(m_low.clarity_passed)

    def test_session_score_and_audio_features_json_compat_with_ai_fusion(self) -> None:
        analyzer = RollingAnalyzer()
        m1 = analyzer.evaluate(
            t_ms=10000,
            acoustic=_make_acoustic(t_ms=10000, rms_drop_db=10.5),
            transcript=_make_transcript(t_ms=10000, word_count=34),  # 204 WPM -> fast
        )
        score = compute_session_score(10000, 10000, [m1], alerts=[])
        self.assertGreaterEqual(score.overall_score_0_100, 0.0)
        self.assertLessEqual(score.overall_score_0_100, 100.0)
        self.assertEqual(score.total_alerts_triggered, 0)

        pauses = [PauseInterval(start_ms=5200, end_ms=6900, duration_ms=1700)]
        tw = _make_transcript(t_ms=10000, filler_count=1)
        exports = extract_audio_feature_exports([m1], pauses=pauses, transcripts=[tw])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "audio_features.json"
            write_audio_features_json(out_path, exports)
            loaded, found = load_signal_events(out_path, default_source="audio")

        self.assertTrue(found)
        types = {ev["type"] for ev in loaded}
        self.assertIn("long_pause", types)
        self.assertIn("rms_drop", types)
        self.assertIn("speed_up", types)
        self.assertIn("filler_word", types)
        self.assertTrue(all(ev["source"] == "audio" for ev in loaded))

    def test_tts_mute_excluded_from_rolling_wpm_prevents_fake_slow_pace(self) -> None:
        analyzer = RollingAnalyzer(window_ms=8000)
        # 11 words spoken across 5,500 ms ungated inside an 8,000 ms window (2,500 ms TTS mute) = 120.0 WPM
        policy = CoachingPolicy()
        for t_ms in (8000, 10000, 12000):
            m = analyzer.evaluate(
                t_ms=t_ms,
                acoustic=_make_acoustic(t_ms=t_ms),
                transcript=_make_transcript(t_ms=t_ms, effective_window_ms=8000, word_count=11),
                gated_tts_ms=2500,
            )
            self.assertTrue(m.has_sufficient_speech)
            self.assertAlmostEqual(m.wpm, 120.0, delta=0.5)
            self.assertTrue(m.pace_passed)
            self.assertIsNone(policy.on_hop(m))

        self.assertEqual([e for e in policy.delivered_events if e.dimension == "pace"], [])

        # When TTS mute leaves < 4,000 ms ungated speech in the window, rate gates stay neutral.
        m_insufficient = analyzer.evaluate(
            t_ms=14000,
            acoustic=_make_acoustic(t_ms=14000),
            transcript=_make_transcript(t_ms=14000, effective_window_ms=8000, word_count=7),
            gated_tts_ms=4500,
        )
        self.assertFalse(m_insufficient.has_sufficient_speech)
        self.assertTrue(m_insufficient.pace_passed)

    def test_leading_silence_excluded_from_pace_prevents_false_slow_cue(self) -> None:
        analyzer = RollingAnalyzer(window_ms=8000)
        policy = CoachingPolicy()

        def _window_at(t_ms: int, words: list[WordToken]) -> TranscriptWindow:
            win_start = max(0, t_ms - 8000)
            return TranscriptWindow(
                window_start_ms=win_start,
                window_end_ms=t_ms,
                effective_window_ms=min(8000, t_ms),
                text=" ".join(w.word for w in words),
                words=tuple(words),
                disfluencies=(),
                word_count=len(words),
                filler_count=0,
                repetition_count=0,
                hedge_count=0,
                mean_word_confidence=0.92,
                language="en",
            )

        # 5 s of leading silence followed by normal 150 WPM speech starting at 7,000 ms (no pause events)
        words_h1 = [WordToken(word="word", start_ms=7000 + i * 400, end_ms=7220 + i * 400, probability=0.92) for i in range(8)]
        m1 = analyzer.evaluate(10200, _make_acoustic(10200, voiced_ratio=0.40, voiced_frame_count=60), _window_at(10200, words_h1))
        self.assertGreaterEqual(m1.wpm, 120.0)
        self.assertTrue(m1.pace_passed)
        self.assertIsNone(policy.on_hop(m1))

        words_h2 = [WordToken(word="word", start_ms=7000 + i * 400, end_ms=7220 + i * 400, probability=0.92) for i in range(12)]
        m2 = analyzer.evaluate(11800, _make_acoustic(11800, voiced_ratio=0.55, voiced_frame_count=90), _window_at(11800, words_h2))
        self.assertGreaterEqual(m2.wpm, 120.0)
        self.assertTrue(m2.pace_passed)
        self.assertIsNone(policy.on_hop(m2))
        self.assertEqual([e for e in policy.delivered_events if e.dimension == "pace"], [])

        # Sustained slow speech (~82.5 WPM across 8 s without >=1500 ms pauses) must still fail & cue slow pace
        slow_events = []
        for t_ms in (24000, 26000):
            win_start = t_ms - 8000
            slow_words = [
                WordToken(word="word", start_ms=win_start + 100 + i * 700, end_ms=win_start + 300 + i * 700, probability=0.92)
                for i in range(11)
            ]
            m_slow = analyzer.evaluate(t_ms, _make_acoustic(t_ms), _window_at(t_ms, slow_words))
            self.assertLess(m_slow.wpm, 105.0)
            self.assertFalse(m_slow.pace_passed)
            ev = policy.on_hop(m_slow)
            if ev is not None:
                slow_events.append(ev)
        self.assertTrue(any(e.reason_code == "pace_too_slow" for e in slow_events))

    def test_turn_start_excludes_prior_turn_words_and_thinking_silence(self) -> None:
        analyzer = RollingAnalyzer(window_ms=8000, trailing_lookahead_ms=500)
        analyzer.set_turn_start(32500)

        t_ms = 39800  # win_start = 31800, so turn_start (32500) is inside the 8 s window
        prior_words = [
            WordToken(word="prior", start_ms=31900, end_ms=32100, probability=0.92),
            WordToken(word="done", start_ms=32150, end_ms=32350, probability=0.92),
        ]
        # 3.5 s thinking silence from 32500..36000, then 9 normal words across ~3.5 s (~154 WPM)
        turn_words = [
            WordToken(word="word", start_ms=36000 + i * 390, end_ms=36220 + i * 390, probability=0.92)
            for i in range(9)
        ]
        tw = TranscriptWindow(
            window_start_ms=31800,
            window_end_ms=t_ms,
            effective_window_ms=8000,
            text=" ".join(w.word for w in (prior_words + turn_words)),
            words=tuple(prior_words + turn_words),
            disfluencies=(),
            word_count=len(prior_words) + len(turn_words),
            filler_count=0,
            repetition_count=0,
            hedge_count=0,
            mean_word_confidence=0.92,
            language="en",
        )
        m = analyzer.evaluate(t_ms, _make_acoustic(t_ms, voiced_ratio=0.45, voiced_frame_count=70), tw)
        self.assertGreaterEqual(m.wpm, 120.0)
        self.assertLessEqual(m.wpm, 180.0)
        self.assertTrue(m.pace_passed)

        # A 2-word warm-up burst right after turn_start must report 0.0 WPM (no noisy spike)
        burst_words = [
            WordToken(word="so", start_ms=36000, end_ms=36200, probability=0.92),
            WordToken(word="basically", start_ms=36300, end_ms=36700, probability=0.92),
        ]
        tw_burst = TranscriptWindow(
            window_start_ms=30000,
            window_end_ms=37500,
            effective_window_ms=8000,
            text=" ".join(w.word for w in (prior_words + burst_words)),
            words=tuple(prior_words + burst_words),
            disfluencies=(),
            word_count=len(prior_words) + len(burst_words),
            filler_count=0,
            repetition_count=0,
            hedge_count=0,
            mean_word_confidence=0.92,
            language="en",
        )
        m_burst = analyzer.evaluate(37500, _make_acoustic(37500, voiced_ratio=0.45, voiced_frame_count=70), tw_burst)
        self.assertEqual(m_burst.wpm, 0.0)
        self.assertTrue(m_burst.pace_passed)

    def test_slow_speech_with_natural_pauses_does_not_inflate_wpm(self) -> None:
        analyzer = RollingAnalyzer(window_ms=8000, trailing_lookahead_ms=500)
        policy = CoachingPolicy()
        # 12 words across 6,000 ms (120 WPM true pace) with 1.0 s lead pause, 1.3 s mid pause, 0.5 s tail
        words = [
            WordToken(word="word", start_ms=1000 + i * 260, end_ms=1200 + i * 260, probability=0.92)
            for i in range(6)
        ] + [
            WordToken(word="word", start_ms=3900 + i * 260, end_ms=4100 + i * 260, probability=0.92)
            for i in range(6)
        ]
        tw = TranscriptWindow(
            window_start_ms=0,
            window_end_ms=6000,
            effective_window_ms=6000,
            text=" ".join(w.word for w in words),
            words=tuple(words),
            disfluencies=(),
            word_count=len(words),
            filler_count=0,
            repetition_count=0,
            hedge_count=0,
            mean_word_confidence=0.92,
            language="en",
        )
        m = analyzer.evaluate(6000, _make_acoustic(6000, voiced_ratio=0.50, voiced_frame_count=90), tw)
        self.assertLess(m.wpm, 140.0)
        self.assertTrue(m.pace_passed)
        self.assertIsNone(policy.on_hop(m))

    def test_brisk_clauses_with_pauses_do_not_trigger_slow_down_when_overall_wpm_normal(self) -> None:
        analyzer = RollingAnalyzer(window_ms=8000)
        policy = CoachingPolicy()
        # 12 words across 5,500 ms (~131 WPM overall) split by a 2.6 s pause -> high articulation_wpm (~248)
        words = [
            WordToken(word="word", start_ms=200 + i * 220, end_ms=360 + i * 220, probability=0.92)
            for i in range(6)
        ] + [
            WordToken(word="word", start_ms=4000 + i * 220, end_ms=4160 + i * 220, probability=0.92)
            for i in range(6)
        ]
        tw = TranscriptWindow(
            window_start_ms=0,
            window_end_ms=5500,
            effective_window_ms=5500,
            text=" ".join(w.word for w in words),
            words=tuple(words),
            disfluencies=(),
            word_count=len(words),
            filler_count=0,
            repetition_count=0,
            hedge_count=0,
            mean_word_confidence=0.92,
            language="en",
        )
        m = analyzer.evaluate(5500, _make_acoustic(5500, voiced_ratio=0.45, voiced_frame_count=80), tw)
        self.assertLessEqual(m.wpm, 165.0)
        self.assertGreater(m.articulation_wpm, 225.0)
        self.assertTrue(m.pace_passed)
        self.assertIsNone(policy.on_hop(m))

    def test_leading_vocal_fillers_do_not_shrink_pace_window(self) -> None:
        analyzer = RollingAnalyzer(window_ms=8000)
        words = [
            WordToken(word="um", start_ms=100, end_ms=600, probability=0.90),
            WordToken(word="uh", start_ms=800, end_ms=1500, probability=0.90),
        ] + [
            WordToken(word="word", start_ms=1700 + i * 360, end_ms=1920 + i * 360, probability=0.92)
            for i in range(11)
        ]
        tw = TranscriptWindow(
            window_start_ms=0,
            window_end_ms=6000,
            effective_window_ms=6000,
            text=" ".join(w.word for w in words),
            words=tuple(words),
            disfluencies=(),
            word_count=len(words),
            filler_count=2,
            repetition_count=0,
            hedge_count=0,
            mean_word_confidence=0.92,
            language="en",
        )
        m = analyzer.evaluate(6000, _make_acoustic(6000, voiced_ratio=0.60, voiced_frame_count=90), tw)
        self.assertLess(m.wpm, 120.0)
        self.assertTrue(m.pace_passed)


class TestStage3FeedbackPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = RollingAnalyzer()
        self.gate = HalfDuplexEchoGate(tail_guard_ms=400)
        self.tts = MockTTSBackend(echo_gate=self.gate)
        self.policy = CoachingPolicy()

    def _steady_metrics(self, t_ms: int) -> object:
        return self.analyzer.evaluate(
            t_ms=t_ms,
            acoustic=_make_acoustic(t_ms=t_ms),
            transcript=_make_transcript(t_ms=t_ms, word_count=20),  # 150.0 WPM
        )

    def _mild_fast_metrics(self, t_ms: int) -> object:
        return self.analyzer.evaluate(
            t_ms=t_ms,
            acoustic=_make_acoustic(t_ms=t_ms),
            transcript=_make_transcript(t_ms=t_ms, word_count=27),  # 202.5 WPM (mild: >185, <205)
        )

    def _extreme_fast_metrics(self, t_ms: int) -> object:
        return self.analyzer.evaluate(
            t_ms=t_ms,
            acoustic=_make_acoustic(t_ms=t_ms),
            transcript=_make_transcript(t_ms=t_ms, word_count=28),  # 210.0 WPM (extreme: >=195)
        )

    def test_consecutive_persistence_ignores_single_blip_triggers_on_two(self) -> None:
        # Single mild blip followed by recovery -> 0 triggers
        self.assertIsNone(self.policy.on_hop(self._mild_fast_metrics(6000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(8000)))

        # Two consecutive mild failing hops -> triggers at 12000 ms
        self.assertIsNone(self.policy.on_hop(self._mild_fast_metrics(10000)))
        ev = self.policy.on_hop(self._mild_fast_metrics(12000))
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.dimension, "pace")
        self.assertEqual(ev.reason_code, "pace_too_fast")

    def test_severity_tiered_persistence_extreme_vs_mild(self) -> None:
        # Extreme pace (>= 195 WPM) triggers immediately on 1st failing hop.
        ev = self.policy.on_hop(self._extreme_fast_metrics(6000))
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.reason_code, "pace_too_fast")

    def test_repeated_words_interrupt_at_once_and_name_the_word(self) -> None:
        rep = lambda t, text: DisfluencyHit(t_ms=t, end_ms=t + 300, text=text, kind="repetition", confidence=0.9)

        # One natural "I, I think" never interrupts.
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(4000), repetitions=[rep(2500, "i i")]))
        # Same hit seen again on the next hop is not double-counted.
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(6000), repetitions=[rep(2500, "i i")]))

        # "we we we" (two hits) fires on the very next hop: no persistence, no minimum-speech wait.
        ev = self.policy.on_hop(
            self._steady_metrics(8000),
            repetitions=[rep(2500, "i i"), rep(7000, "we we"), rep(7300, "we we")],
        )
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.reason_code, "fluency_repetition_burst")
        self.assertEqual(ev.cue_text, 'You repeated "we". Say it once, then move on.')

    def test_repetitions_outside_window_do_not_add_up(self) -> None:
        rep = lambda t, text: DisfluencyHit(t_ms=t, end_ms=t + 300, text=text, kind="repetition", confidence=0.9)
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(4000), repetitions=[rep(3000, "and then")]))
        # 20 s later: the first one has aged out of the 15 s window.
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(24000), repetitions=[rep(23000, "was was")]))

    def test_three_in_30s_non_consecutive_persistence(self) -> None:
        # Isolated mild blips within 30s: fail at 6s, pass at 8s, fail at 14s, pass at 16s, fail at 22s -> trigger!
        self.assertIsNone(self.policy.on_hop(self._mild_fast_metrics(6000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(8000)))
        self.assertIsNone(self.policy.on_hop(self._mild_fast_metrics(14000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(16000)))
        ev = self.policy.on_hop(self._mild_fast_metrics(22000))
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.dimension, "pace")

        # Spread > 30s should NOT trigger: reset and test 6s, 20s, 40s (window cuts off 6s by 40s)
        self.policy.reset()
        self.assertIsNone(self.policy.on_hop(self._mild_fast_metrics(6000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(8000)))
        self.assertIsNone(self.policy.on_hop(self._mild_fast_metrics(20000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(22000)))
        self.assertIsNone(self.policy.on_hop(self._mild_fast_metrics(40000)))

    def test_live_stall_requires_prior_speech_and_3000ms_threshold(self) -> None:
        # Pre-speech silence (before any active speech) must NEVER trigger live stall.
        for step_ms in range(0, 5000, 250):
            ev = self.policy.on_dsp_tick(
                t_ms=step_ms,
                acoustic=_make_acoustic(
                    t_ms=step_ms,
                    is_speech=False,
                    voiced_ratio=0.0,
                    voiced_frame_count=0,
                    active_pause_ms=step_ms,
                ),
            )
            self.assertIsNone(ev)

        # Once active speech has been seen, 2600 ms is below 3000 ms stall threshold; >= 3000 ms fires critical.
        self.policy.on_vad_frame(5100, is_speech=True, tts=self.tts)
        ev_2600 = self.policy.on_dsp_tick(
            t_ms=7700,
            acoustic=_make_acoustic(t_ms=7700, is_speech=False, voiced_frame_count=20, active_pause_ms=2600),
        )
        self.assertIsNone(ev_2600)

        ev_3100 = self.policy.on_dsp_tick(
            t_ms=8200,
            acoustic=_make_acoustic(t_ms=8200, is_speech=False, voiced_frame_count=20, active_pause_ms=3100),
        )
        self.assertIsNotNone(ev_3100)
        assert ev_3100 is not None
        self.assertEqual(ev_3100.reason_code, "fluency_long_pause")
        self.assertEqual(ev_3100.severity, "critical")

    def test_discrete_pause_rule_and_3000ms_stall_override(self) -> None:
        # Single 1,800 ms pause does NOT trigger even across multiple hops
        p1 = PauseInterval(start_ms=5000, end_ms=6800, duration_ms=1800)
        m1 = self.analyzer.evaluate(8000, _make_acoustic(8000), _make_transcript(8000), [p1])
        m2 = self.analyzer.evaluate(10000, _make_acoustic(10000), _make_transcript(10000), [p1])
        self.assertIsNone(self.policy.on_hop(m1, recent_pauses=[p1]))
        self.assertIsNone(self.policy.on_hop(m2, recent_pauses=[p1]))

        # Second 1,650 ms pause within 30 s -> triggers fluency_long_pause
        p2 = PauseInterval(start_ms=13000, end_ms=14650, duration_ms=1650)
        m3 = self.analyzer.evaluate(16000, _make_acoustic(16000), _make_transcript(16000), [p1, p2])
        ev = self.policy.on_hop(m3, recent_pauses=[p1, p2])
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.reason_code, "fluency_long_pause")
        self.assertEqual(ev.severity, "warning")

        # Single >= 3,000 ms live stall triggers immediately with severity='critical' once speech was seen
        self.policy.reset()
        m_stall = self.analyzer.evaluate(
            12000,
            _make_acoustic(12000, is_speech=False, active_pause_ms=3100),
            _make_transcript(12000),
        )
        ev_stall = self.policy.on_hop(m_stall, active_pause_ms=3100)
        self.assertIsNotNone(ev_stall)
        assert ev_stall is not None
        self.assertEqual(ev_stall.reason_code, "fluency_long_pause")
        self.assertEqual(ev_stall.severity, "critical")

    def test_priority_tie_breaking_and_cooldowns(self) -> None:
        # Simultaneous fluency (fillers) + pace + steadiness + clarity failure -> fluency wins first
        def _all_fail(t_ms: int):
            return self.analyzer.evaluate(
                t_ms=t_ms,
                acoustic=_make_acoustic(t_ms, rms_drop_db=11.5, pitch_std_semitones=6.6),
                transcript=_make_transcript(t_ms, word_count=28, filler_count=4, mean_word_confidence=0.40),
            )

        ev = self.policy.on_hop(_all_fail(8000))
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.dimension, "fluency")

        # Deliver at ~8352 ms gap -> mock TTS speaks ~1120 ms -> global cooldown (~6s) until ~15472 ms
        delivered = None
        for step in range(12):
            delivered = self.policy.on_vad_frame(8032 + step * 32, is_speech=False, tts=self.tts)
            if delivered is not None:
                break
        self.assertIsNotNone(delivered)

        # Within 6s global cooldown (t=10000..14000) -> suppressed
        self.assertIsNone(self.policy.on_hop(_all_fail(10000)))
        self.assertIsNone(self.policy.on_hop(_all_fail(14000)))

        # Past 6s global cooldown (t=16000) while fluency_filler is in 15s cooldown -> pace rotates in!
        ev2 = self.policy.on_hop(_all_fail(16000))
        self.assertIsNotNone(ev2)
        assert ev2 is not None
        self.assertEqual(ev2.dimension, "pace")

    def test_cue_diversity_anti_starvation_dual_fault_35s(self) -> None:
        # Scenario A: Repeated 1,700 ms pauses + frequent fillers over 35 s -> BOTH pauses & fillers must fire.
        pauses_seq: list[PauseInterval] = []
        pause_windows = [(6000, 7700), (14000, 15700), (22000, 23700), (30000, 31700)]
        for t_ms in range(0, 36000, 32):
            active_p = 0
            in_pause = False
            for ps, pe in pause_windows:
                if ps <= t_ms < pe:
                    in_pause = True
                    active_p = t_ms - ps
                elif t_ms >= pe and PauseInterval(ps, pe, pe - ps) not in pauses_seq:
                    pauses_seq.append(PauseInterval(ps, pe, pe - ps))
            if t_ms > 0 and t_ms % 2000 == 0:
                m = self.analyzer.evaluate(
                    t_ms=t_ms,
                    acoustic=_make_acoustic(t_ms, is_speech=not in_pause, active_pause_ms=active_p),
                    transcript=_make_transcript(t_ms, word_count=18, filler_count=4),
                    recent_pauses=pauses_seq,
                )
                self.policy.on_hop(m, recent_pauses=pauses_seq, active_pause_ms=active_p)
            self.policy.on_vad_frame(t_ms, is_speech=not in_pause, frame_duration_ms=32, tts=self.tts)

        delivered_a = self.policy.delivered_events
        reasons_a = [e.reason_code for e in delivered_a]
        self.assertIn("fluency_long_pause", reasons_a)
        self.assertIn("fluency_filler_spike", reasons_a)
        max_share_a = max(reasons_a.count(r) for r in set(reasons_a)) / len(reasons_a)
        self.assertLessEqual(max_share_a, 0.60, msg=f"Reasons dominated: {reasons_a}")

        # Scenario B: Simultaneous filler failure + steadiness failure over 35 s with periodic phrase gaps.
        self.policy.reset()
        gap_windows = [(4200, 4700), (12200, 12700), (24200, 24700), (33200, 33700)]
        last_dsp_tick_ms = -250
        for t_ms in range(0, 35000, 32):
            in_gap = any(gs <= t_ms < ge for gs, ge in gap_windows)
            feats = _make_acoustic(t_ms, is_speech=not in_gap, rms_drop_db=11.5, pitch_std_semitones=6.4)
            if t_ms > 0 and (t_ms - last_dsp_tick_ms) >= 250:
                last_dsp_tick_ms = t_ms
                self.policy.on_dsp_tick(t_ms, feats)
            if t_ms > 0 and t_ms % 2000 == 0:
                m = self.analyzer.evaluate(
                    t_ms=t_ms,
                    acoustic=feats,
                    transcript=_make_transcript(t_ms, word_count=20, filler_count=4),
                )
                self.policy.on_hop(m)
            self.policy.on_vad_frame(t_ms, is_speech=not in_gap, frame_duration_ms=32, tts=self.tts)

        delivered_b = self.policy.delivered_events
        dims_b = [e.dimension for e in delivered_b]
        self.assertIn("fluency", dims_b)
        self.assertIn("steadiness", dims_b)
        reasons_b = [e.reason_code for e in delivered_b]
        max_share_b = max(reasons_b.count(r) for r in set(reasons_b)) / len(reasons_b)
        self.assertLessEqual(max_share_b, 0.60, msg=f"Reasons dominated: {reasons_b}")

    def test_natural_gap_gate_ttl_expiry_and_echo_gate_tail_guard(self) -> None:
        # Use non-pace cue (clarity) to verify 8,000 ms TTL silent expiry when user speaks nonstop.
        low_clarity = self.analyzer.evaluate(
            t_ms=8000,
            acoustic=_make_acoustic(8000),
            transcript=_make_transcript(8000, word_count=20, mean_word_confidence=0.35),
        )
        pending = self.policy.on_hop(low_clarity)
        self.assertIsNotNone(pending)

        # Continuous speech for > 8,000 ms expires the clarity cue silently without starting cooldown
        for t in range(8032, 16200, 32):
            self.assertIsNone(self.policy.on_vad_frame(t, is_speech=True, tts=self.tts))
        self.assertEqual(len(self.policy.expired_events), 1)
        self.assertIsNone(self.policy.pending_event)
        self.assertEqual(len(self.tts.spoken_cues), 0)

        # Rapid pace_too_fast uses 4,000 ms soft override during nonstop speech so pace alerts aren't lost.
        pace_pending = self.policy.on_hop(self._extreme_fast_metrics(18000))
        self.assertIsNotNone(pace_pending)
        delivered = None
        for t in range(18032, 22200, 32):
            res = self.policy.on_vad_frame(t, is_speech=True, tts=self.tts)
            if res is not None:
                delivered = res
                break
        self.assertIsNotNone(delivered)
        assert delivered is not None and delivered.spoken_at_ms is not None
        self.assertEqual(delivered.reason_code, "pace_too_fast")
        start_ms, end_ms, _ = self.tts.spoken_cues[-1]

        # Echo gate muted during playback and for full 400 ms tail guard after end_ms
        self.assertTrue(self.gate.is_mic_muted(start_ms))
        self.assertTrue(self.gate.is_mic_muted(end_ms))
        self.assertTrue(self.gate.is_mic_muted(end_ms + 399))
        self.assertFalse(self.gate.is_mic_muted(end_ms + 400))

    def test_long_pause_cue_cancels_on_speech_recovery_and_delivers_on_real_stall(self) -> None:
        self.policy.on_vad_frame(3000, is_speech=True, tts=self.tts)
        p1 = PauseInterval(start_ms=4000, end_ms=5650, duration_ms=1650)
        p2 = PauseInterval(start_ms=9000, end_ms=10650, duration_ms=1650)
        m = self.analyzer.evaluate(12000, _make_acoustic(12000), _make_transcript(12000), [p1, p2])
        pending = self.policy.on_hop(m, recent_pauses=[p1, p2])
        self.assertIsNotNone(pending)
        assert pending is not None
        self.assertEqual(pending.reason_code, "fluency_long_pause")

        # Short 384 ms breath between phrases (< 800 ms) must not fire "Keep going."
        for i in range(12):
            self.assertIsNone(self.policy.on_vad_frame(12032 + i * 32, is_speech=False, tts=self.tts))

        # Resuming speech also must never deliver "Keep going"; without another >=800ms pause, it expires cleanly at TTL.
        for t in range(12416, 20200, 32):
            self.assertIsNone(self.policy.on_vad_frame(t, is_speech=True, tts=self.tts))
        self.assertIsNone(self.policy.pending_event)
        self.assertEqual(len(self.tts.spoken_cues), 0)
        self.assertEqual(len(self.policy.expired_events), 1)

        # A real >= 3,000 ms silent stall still fires immediately.
        for i in range(26):
            self.policy.on_vad_frame(21000 + i * 32, is_speech=False, tts=self.tts)
        stall_ev = self.policy.on_dsp_tick(
            t_ms=21800,
            acoustic=_make_acoustic(21800, is_speech=False, voiced_frame_count=20, active_pause_ms=3100),
        )
        self.assertIsNotNone(stall_ev)
        delivered = self.policy.on_vad_frame(21832, is_speech=False, tts=self.tts)
        self.assertIsNotNone(delivered)
        assert delivered is not None
        self.assertEqual(delivered.reason_code, "fluency_long_pause")


if __name__ == "__main__":
    unittest.main()
