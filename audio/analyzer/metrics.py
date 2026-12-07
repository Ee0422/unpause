"""Stage 2 rolling 10 s evaluator across Pace, Fluency, Steadiness, and Clarity."""

from __future__ import annotations

import time
from typing import Sequence

from audio.features.disfluency import is_vocal_filler, normalize_token
from audio.features.vad import PauseInterval
from audio.schemas import AcousticFeatures, DimensionMetrics, TranscriptWindow


def _clip(val: float, low: float, high: float) -> float:
    return float(max(low, min(high, val)))


def _compute_fragment_ratio(transcript: TranscriptWindow, gap_ms: int = 800) -> float:
    """Compute fraction of pause-bounded speech bursts with < 3 non-filler words."""
    words = transcript.words
    if not words:
        return 0.0

    filler_spans = [
        (d.t_ms, d.end_ms) for d in transcript.disfluencies if d.kind in ("filler", "contextual_so")
    ]

    def _is_filler_word(idx: int) -> bool:
        w = words[idx]
        return any(w.start_ms >= fs and w.end_ms <= fe for fs, fe in filler_spans)

    phrases: list[int] = []
    cur_content_words = 0
    for idx, w in enumerate(words):
        if idx > 0 and (w.start_ms - words[idx - 1].end_ms) >= gap_ms:
            phrases.append(cur_content_words)
            cur_content_words = 0
        if not _is_filler_word(idx) and normalize_token(w.word):
            cur_content_words += 1
    phrases.append(cur_content_words)

    if len(phrases) < 2:
        return 0.0
    abandoned = sum(1 for cnt in phrases if cnt < 3)
    return float(abandoned / len(phrases))


class RollingAnalyzer:
    """Deterministic Stage 2 evaluator operating on 8 s rolling windows."""

    def __init__(
        self,
        window_ms: int = 8000,
        clarity_word_conf_fail: float = 0.50,
        clarity_word_conf_optimal: float = 0.75,
        trailing_lookahead_ms: int = 0,
    ) -> None:
        self.window_ms = int(window_ms)
        self.clarity_word_conf_fail = float(clarity_word_conf_fail)
        self.clarity_word_conf_optimal = float(clarity_word_conf_optimal)
        self.trailing_lookahead_ms = max(0, int(trailing_lookahead_ms))
        self._turn_start_ms: int = 0
        self._smoothed_wpm: float | None = None
        self._smoothed_wpm_t_ms: int = -1
        self._compute_times_ms: list[float] = []
        self._last_compute_ms = 0.0

    @property
    def last_compute_ms(self) -> float:
        return self._last_compute_ms

    @property
    def compute_times_ms(self) -> list[float]:
        return self._compute_times_ms

    def set_turn_start(self, start_ms: int) -> None:
        """Mark the active answer turn boundary so pre-turn silence/words are excluded from pace."""
        self._turn_start_ms = max(0, int(start_ms))
        self._smoothed_wpm = None
        self._smoothed_wpm_t_ms = -1

    def reset(self) -> None:
        self._turn_start_ms = 0
        self._smoothed_wpm = None
        self._smoothed_wpm_t_ms = -1
        self._compute_times_ms.clear()
        self._last_compute_ms = 0.0

    def evaluate(
        self,
        t_ms: int,
        acoustic: AcousticFeatures,
        transcript: TranscriptWindow,
        recent_pauses: Sequence[PauseInterval] = (),
        voiced_rms_mean_dbfs: float | None = None,
        gated_tts_ms: int = 0,
    ) -> DimensionMetrics:
        """Evaluate all 4 objective English dimensions on the current rolling window."""
        t0 = time.perf_counter()

        clamped_gated_ms = max(0, min(int(gated_tts_ms), transcript.effective_window_ms))
        ungated_window_ms = max(0, transcript.effective_window_ms - clamped_gated_ms)

        has_sufficient_speech = (
            ungated_window_ms >= 4000
            and acoustic.voiced_ratio >= 0.30
            and transcript.word_count >= 5
            and acoustic.voiced_frame_count >= 40
        )

        win_start = max(0, t_ms - self.window_ms)
        win_pauses = [p for p in recent_pauses if p.end_ms >= win_start and p.start_ms <= t_ms]
        longest_pause_ms = max(
            [acoustic.active_pause_ms] + [p.duration_ms for p in win_pauses],
            default=0,
        )
        unnatural_pause_count = sum(1 for p in win_pauses if p.duration_ms >= 1200) + (
            1 if acoustic.active_pause_ms >= 1200 else 0
        )

        effective_s = max(ungated_window_ms / 1000.0, 1.0)

        turn_start = self._turn_start_ms
        turn_active_in_window = 0 < turn_start <= t_ms and turn_start > win_start
        eff_win_start = turn_start if turn_active_in_window else win_start
        raw_pace_words = (
            tuple(w for w in transcript.words if w.end_ms >= eff_win_start)
            if turn_active_in_window
            else transcript.words
        )
        # Keep raw_pace_words for window boundaries so leading fillers never shrink the span,
        # while counting only lexical non-filler words toward WPM.
        pace_word_count = sum(
            1
            for w in raw_pace_words
            if (tok := normalize_token(w.word)) and not is_vocal_filler(tok)
        )
        pace_window_ms = ungated_window_ms
        if len(raw_pace_words) > 0:
            first_word_ms = max(eff_win_start, raw_pace_words[0].start_ms)
            leading_silence_ms = max(0, first_word_ms - eff_win_start)
            pace_end_ms = t_ms
            if self.trailing_lookahead_ms > 0 and acoustic.active_pause_ms < 1200:
                pace_end_ms = min(t_ms, max(raw_pace_words[-1].end_ms, t_ms - self.trailing_lookahead_ms))
            if (
                pace_end_ms < t_ms
                and pace_end_ms == raw_pace_words[-1].end_ms
                and len(raw_pace_words) >= 2
            ):
                avg_step_ms = (raw_pace_words[-1].start_ms - raw_pace_words[0].start_ms) / (
                    len(raw_pace_words) - 1
                )
                last_dur_ms = max(0, raw_pace_words[-1].end_ms - raw_pace_words[-1].start_ms)
                cadence_tail_ms = int(round(max(0.0, min(500.0, avg_step_ms - last_dur_ms))))
                pace_end_ms = min(t_ms, pace_end_ms + cadence_tail_ms)
            if turn_active_in_window or leading_silence_ms >= 1500:
                pace_start_ms = first_word_ms
                trimmed_left_ms = max(0, pace_start_ms - win_start)
                rem_gated_ms = max(0, clamped_gated_ms - trimmed_left_ms)
                pace_window_ms = min(ungated_window_ms, max(0, (pace_end_ms - pace_start_ms) - rem_gated_ms))
            elif pace_end_ms < t_ms:
                trimmed_right_ms = t_ms - pace_end_ms
                pace_window_ms = max(0, ungated_window_ms - trimmed_right_ms)
        else:
            pace_window_ms = 0

        pace_effective_s = max(pace_window_ms / 1000.0, 1.0)
        pause_gap_s = sum(
            (w2.start_ms - w1.end_ms) / 1000.0
            for w1, w2 in zip(raw_pace_words, raw_pace_words[1:])
            if (w2.start_ms - w1.end_ms) >= 250
        )
        max_word_gap_ms = max(
            ((w2.start_ms - w1.end_ms) for w1, w2 in zip(raw_pace_words, raw_pace_words[1:])),
            default=0,
        )
        voiced_speech_s = max(
            0.5,
            pace_effective_s - pause_gap_s,
            pace_effective_s * max(acoustic.voiced_ratio, 0.45),
        )

        pace_ready = pace_word_count >= 6 and pace_window_ms >= 3000
        raw_wpm = _clip((pace_word_count / pace_effective_s) * 60.0, 0.0, 500.0) if pace_ready else 0.0
        if pace_ready:
            stale = (
                self._smoothed_wpm is None
                or self._smoothed_wpm_t_ms < 0
                or t_ms < self._smoothed_wpm_t_ms
                or (t_ms - self._smoothed_wpm_t_ms) > self.window_ms
            )
            wpm = raw_wpm if stale else _clip(0.70 * raw_wpm + 0.30 * float(self._smoothed_wpm), 0.0, 500.0)
            self._smoothed_wpm = wpm
            self._smoothed_wpm_t_ms = t_ms
        else:
            wpm = 0.0
            if self._smoothed_wpm_t_ms >= 0 and (
                t_ms < self._smoothed_wpm_t_ms or (t_ms - self._smoothed_wpm_t_ms) > 4000
            ):
                self._smoothed_wpm = None
                self._smoothed_wpm_t_ms = -1
        articulation_wpm = (
            _clip((pace_word_count / voiced_speech_s) * 60.0, 0.0, 600.0)
            if pace_ready
            else 0.0
        )

        fillers_per_min = _clip((transcript.filler_count / effective_s) * 60.0, 0.0, 300.0)
        filler_ratio = _clip(transcript.filler_count / max(transcript.word_count, 1), 0.0, 1.0)

        rms_mean_dbfs = _clip(
            voiced_rms_mean_dbfs if voiced_rms_mean_dbfs is not None else acoustic.rms_dbfs,
            -120.0,
            0.0,
        )

        disfluency_ratio = _clip(
            (transcript.filler_count + transcript.repetition_count) / max(transcript.word_count, 1),
            0.0,
            1.0,
        )
        hedge_ratio = _clip(transcript.hedge_count / max(transcript.word_count, 1), 0.0, 1.0)
        fragment_ratio = _clip(_compute_fragment_ratio(transcript), 0.0, 1.0)

        clarity_index = _clip(
            0.45 * transcript.mean_word_confidence
            + 0.25 * (1.0 - min(1.0, 5.0 * disfluency_ratio))
            + 0.15 * (1.0 - min(1.0, 8.0 * hedge_ratio))
            + 0.15 * (1.0 - fragment_ratio),
            0.0,
            1.0,
        )

        if not has_sufficient_speech:
            pace_passed = True
            fluency_passed = True
            steadiness_passed = True
            clarity_passed = True
            pace_score = 100.0
            fluency_score = 100.0
            steadiness_score = 100.0
            clarity_score = 100.0
        else:
            # 1. Pace Control
            effective_longest_pause_ms = max(longest_pause_ms, max_word_gap_ms)
            too_fast = (
                pace_window_ms >= 5000
                and pace_word_count >= 10
                and (wpm > 185.0 or (wpm > 165.0 and articulation_wpm > 260.0))
            )
            too_slow = (
                pace_window_ms >= 4000
                and pace_word_count >= 6
                and wpm < 105.0
                and effective_longest_pause_ms < 1500
            )
            pace_passed = not (too_fast or too_slow)
            if not pace_ready or (pace_window_ms < 4000 and wpm < 125.0):
                pace_score = 100.0
            elif 125.0 <= wpm <= 165.0:
                pace_score = 100.0
            elif wpm < 125.0:
                pace_score = _clip(100.0 * (wpm - 75.0) / 50.0, 0.0, 100.0)
            else:
                pace_score = _clip(100.0 * (235.0 - wpm) / 70.0, 0.0, 100.0)

            # 2. Fluency
            filler_fail = (fillers_per_min >= 12.0 and filler_ratio >= 0.06) or (
                transcript.filler_count + transcript.repetition_count >= 3
            )
            rep_fail = transcript.repetition_count >= 2
            pause_fail = longest_pause_ms >= 1500 or unnatural_pause_count >= 2
            fluency_passed = not (filler_fail or rep_fail or pause_fail)
            fluency_score = _clip(
                100.0
                - 400.0 * filler_ratio
                - 15.0 * transcript.repetition_count
                - 25.0 * max(0.0, (longest_pause_ms - 1000.0) / 1000.0)
                - 10.0 * unnatural_pause_count,
                0.0,
                100.0,
            )

            # 3. Vocal Steadiness
            pitch_fail = (
                acoustic.pitch_std_semitones > 5.8 or acoustic.pitch_range_p90_p10_semitones > 13.8
            )
            rms_fail = acoustic.rms_std_dbfs > 7.5 or acoustic.rms_drop_db >= 9.0
            steadiness_passed = not (pitch_fail or rms_fail)
            steadiness_score = _clip(
                100.0
                - 12.0 * max(0.0, acoustic.pitch_std_semitones - 4.5)
                - 10.0 * max(0.0, acoustic.rms_std_dbfs - 5.5)
                - 8.0 * max(0.0, acoustic.rms_drop_db - 7.0)
                - 25.0 * max(0.0, 0.8 - acoustic.pitch_std_semitones),
                0.0,
                100.0,
            )

            # 4. Content Clarity (local deterministic proxy)
            clarity_passed = not (
                clarity_index < 0.65 or transcript.mean_word_confidence < self.clarity_word_conf_fail
            )
            clarity_score = round(clarity_index * 100.0, 1)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_compute_ms = elapsed_ms
        self._compute_times_ms.append(elapsed_ms)

        return DimensionMetrics(
            t_ms=t_ms,
            window_ms=self.window_ms,
            has_sufficient_speech=has_sufficient_speech,
            wpm=round(wpm, 2),
            articulation_wpm=round(articulation_wpm, 2),
            pace_passed=pace_passed,
            pace_score_0_100=round(pace_score, 1),
            fillers_per_min=round(fillers_per_min, 2),
            filler_ratio=round(filler_ratio, 4),
            repetition_count=transcript.repetition_count,
            longest_pause_ms=longest_pause_ms,
            unnatural_pause_count=unnatural_pause_count,
            fluency_passed=fluency_passed,
            fluency_score_0_100=round(fluency_score, 1),
            pitch_std_semitones=round(acoustic.pitch_std_semitones, 3),
            pitch_range_p90_p10_semitones=round(acoustic.pitch_range_p90_p10_semitones, 3),
            rms_mean_dbfs=round(rms_mean_dbfs, 2),
            rms_std_dbfs=round(acoustic.rms_std_dbfs, 3),
            rms_drop_db=round(acoustic.rms_drop_db, 3),
            steadiness_passed=steadiness_passed,
            steadiness_score_0_100=round(steadiness_score, 1),
            mean_word_confidence=round(transcript.mean_word_confidence, 4),
            disfluency_ratio=round(disfluency_ratio, 4),
            hedge_ratio=round(hedge_ratio, 4),
            fragment_ratio=round(fragment_ratio, 4),
            clarity_index=round(clarity_index, 4),
            clarity_passed=clarity_passed,
            clarity_score_0_100=round(clarity_score, 1),
        )
