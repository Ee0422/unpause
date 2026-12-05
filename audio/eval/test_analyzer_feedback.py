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
        window_ms=10000,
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
    effective_window_ms: int = 10000,
    word_count: int = 24,
    filler_count: int = 0,
    repetition_count: int = 0,
    hedge_count: int = 0,
    mean_word_confidence: float = 0.90,
) -> TranscriptWindow:
    win_start = max(0, t_ms - 10000)
    words = tuple(
        WordToken(
            word="word",
            start_ms=win_start + i * 350,
            end_ms=win_start + i * 350 + 250,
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
            transcript=_make_transcript(t_ms=t_ms, word_count=24),
        )

    def _fast_metrics(self, t_ms: int) -> object:
        return self.analyzer.evaluate(
            t_ms=t_ms,
            acoustic=_make_acoustic(t_ms=t_ms),
            transcript=_make_transcript(t_ms=t_ms, word_count=34),  # 204 WPM
        )

    def test_consecutive_persistence_ignores_single_blip_triggers_on_two(self) -> None:
        # Single blip followed by recovery -> 0 triggers
        self.assertIsNone(self.policy.on_hop(self._fast_metrics(6000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(8000)))

        # Two consecutive failing hops -> triggers at 12000 ms
        self.assertIsNone(self.policy.on_hop(self._fast_metrics(10000)))
        ev = self.policy.on_hop(self._fast_metrics(12000))
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.dimension, "pace")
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
        # Isolated blips within 30s: fail at 6s, pass at 8s, fail at 14s, pass at 16s, fail at 22s -> trigger!
        self.assertIsNone(self.policy.on_hop(self._fast_metrics(6000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(8000)))
        self.assertIsNone(self.policy.on_hop(self._fast_metrics(14000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(16000)))
        ev = self.policy.on_hop(self._fast_metrics(22000))
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.dimension, "pace")

        # Spread > 30s should NOT trigger: reset and test 6s, 20s, 40s (window cuts off 6s by 40s)
        self.policy.reset()
        self.assertIsNone(self.policy.on_hop(self._fast_metrics(6000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(8000)))
        self.assertIsNone(self.policy.on_hop(self._fast_metrics(20000)))
        self.assertIsNone(self.policy.on_hop(self._steady_metrics(22000)))
        self.assertIsNone(self.policy.on_hop(self._fast_metrics(40000)))

    def test_discrete_pause_rule_and_2500ms_stall_override(self) -> None:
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

        # Single >= 2,500 ms live stall triggers immediately with severity='critical'
        self.policy.reset()
        m_stall = self.analyzer.evaluate(
            12000,
            _make_acoustic(12000, is_speech=False, active_pause_ms=2600),
            _make_transcript(12000),
        )
        ev_stall = self.policy.on_hop(m_stall, active_pause_ms=2600)
        self.assertIsNotNone(ev_stall)
        assert ev_stall is not None
        self.assertEqual(ev_stall.reason_code, "fluency_long_pause")
        self.assertEqual(ev_stall.severity, "critical")

    def test_priority_tie_breaking_and_cooldowns(self) -> None:
        # Simultaneous fluency (fillers) + pace + steadiness + clarity failure -> fluency wins
        def _all_fail(t_ms: int):
            return self.analyzer.evaluate(
                t_ms=t_ms,
                acoustic=_make_acoustic(t_ms, rms_drop_db=11.0, pitch_std_semitones=6.5),
                transcript=_make_transcript(t_ms, word_count=34, filler_count=4, mean_word_confidence=0.40),
            )

        self.assertIsNone(self.policy.on_hop(_all_fail(6000)))
        ev = self.policy.on_hop(_all_fail(8000))
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.dimension, "fluency")

        # Deliver at 8400 ms gap -> mock TTS speaks 8400..9440 -> global cooldown until 19440, fluency until 28400
        delivered = None
        for step in range(12):
            delivered = self.policy.on_vad_frame(8032 + step * 32, is_speech=False, tts=self.tts)
            if delivered is not None:
                break
        self.assertIsNotNone(delivered)

        # Within 10s global cooldown (t=12000..18000) -> suppressed
        self.assertIsNone(self.policy.on_hop(_all_fail(12000)))
        self.assertIsNone(self.policy.on_hop(_all_fail(14000)))

        # Past 10s global cooldown (t=20000) while fluency still in 20s dim cooldown -> pace (priority #2) wins!
        ev2 = self.policy.on_hop(_all_fail(20000))
        self.assertIsNotNone(ev2)
        assert ev2 is not None
        self.assertEqual(ev2.dimension, "pace")

    def test_natural_gap_gate_ttl_expiry_and_echo_gate_tail_guard(self) -> None:
        self.policy.on_hop(self._fast_metrics(6000))
        pending = self.policy.on_hop(self._fast_metrics(8000))
        self.assertIsNotNone(pending)

        # Continuous speech for > 8,000 ms expires the cue silently without starting cooldown
        for t in range(8032, 16200, 32):
            self.assertIsNone(self.policy.on_vad_frame(t, is_speech=True, tts=self.tts))
        self.assertEqual(len(self.policy.expired_events), 1)
        self.assertIsNone(self.policy.pending_event)
        self.assertEqual(len(self.tts.spoken_cues), 0)

        # Since expired cue never triggered cooldown, next failing hop re-arms cleanly
        rearmed = self.policy.on_hop(self._fast_metrics(18000))
        self.assertIsNotNone(rearmed)

        # Wait for >= 350 ms continuous silence (11 * 32 ms = 352 ms)
        delivered = None
        for i in range(12):
            res = self.policy.on_vad_frame(18032 + i * 32, is_speech=False, tts=self.tts)
            if res is not None:
                delivered = res
                break
        self.assertIsNotNone(delivered)
        assert delivered is not None and delivered.spoken_at_ms is not None
        start_ms, end_ms, _ = self.tts.spoken_cues[-1]

        # Echo gate muted during playback and for full 400 ms tail guard after end_ms
        self.assertTrue(self.gate.is_mic_muted(start_ms))
        self.assertTrue(self.gate.is_mic_muted(end_ms))
        self.assertTrue(self.gate.is_mic_muted(end_ms + 399))
        self.assertFalse(self.gate.is_mic_muted(end_ms + 400))


if __name__ == "__main__":
    unittest.main()
