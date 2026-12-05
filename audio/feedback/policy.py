"""Stage 3 anti-nag persistence, cooldown, priority, and natural-gap policy."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Sequence

from audio.features.vad import PauseInterval
from audio.feedback.tts import TTSBackend
from audio.schemas import DimensionMetrics, DimensionName, DisfluencyHit, FeedbackEvent, FeedbackSeverity

PRIORITY_ORDER: tuple[DimensionName, ...] = ("fluency", "pace", "steadiness", "clarity")

CUE_TEMPLATES: dict[str, tuple[DimensionName, FeedbackSeverity, str]] = {
    "fluency_long_pause": ("fluency", "warning", "Keep going. What happened next?"),
    "fluency_filler_spike": ("fluency", "warning", "Drop the fillers. Pause silently instead."),
    "fluency_repetition_burst": ("fluency", "warning", "Say it once, then move on."),
    "pace_too_fast": ("pace", "warning", "Slow down. Let each point land."),
    "pace_too_slow": ("pace", "warning", "Pick up the pace a little."),
    "steadiness_volume_drop": ("steadiness", "warning", "Keep your voice up to the end."),
    "steadiness_pitch_erratic": ("steadiness", "warning", "Steady your voice."),
    "clarity_low": ("clarity", "warning", "Say each key word clearly."),
}


def repetition_cue_text(hit_text: str) -> str:
    """Name what was repeated: "we we" -> 'You repeated "we".', "and then" -> 'You repeated "and then".'"""
    tokens = [t for t in str(hit_text or "").split() if t]
    if not tokens:
        return CUE_TEMPLATES["fluency_repetition_burst"][2]
    phrase = tokens[0] if len(set(tokens)) == 1 else " ".join(tokens)
    return f'You repeated "{phrase}". Say it once, then move on.'


class CoachingPolicy:
    """Anti-nag coaching trigger and natural-gap TTS delivery state machine."""

    def __init__(
        self,
        consecutive_fail_hops: int = 2,
        repeated_fail_count: int = 3,
        repeated_window_ms: int = 30000,
        pause_severe_ms: int = 1500,
        pause_stall_ms: int = 2500,
        pause_repeat_count: int = 2,
        pause_window_ms: int = 30000,
        dimension_cooldown_ms: int = 20000,
        global_cooldown_ms: int = 10000,
        natural_gap_ms: int = 350,
        cue_ttl_ms: int = 8000,
        tail_guard_ms: int = 400,
        repetition_burst_count: int = 2,
        repetition_window_ms: int = 15000,
        repetition_cooldown_ms: int = 12000,
    ) -> None:
        self.consecutive_fail_hops = int(consecutive_fail_hops)
        self.repeated_fail_count = int(repeated_fail_count)
        self.repeated_window_ms = int(repeated_window_ms)
        self.pause_severe_ms = int(pause_severe_ms)
        self.pause_stall_ms = int(pause_stall_ms)
        self.pause_repeat_count = int(pause_repeat_count)
        self.pause_window_ms = int(pause_window_ms)
        self.dimension_cooldown_ms = int(dimension_cooldown_ms)
        self.global_cooldown_ms = int(global_cooldown_ms)
        self.natural_gap_ms = int(natural_gap_ms)
        self.cue_ttl_ms = int(cue_ttl_ms)
        self.tail_guard_ms = int(tail_guard_ms)
        self.repetition_burst_count = int(repetition_burst_count)
        self.repetition_window_ms = int(repetition_window_ms)
        self.repetition_cooldown_ms = int(repetition_cooldown_ms)
        self.reset()

    def reset(self) -> None:
        self._consecutive: dict[DimensionName, int] = {d: 0 for d in PRIORITY_ORDER}
        self._fail_history: dict[DimensionName, deque[int]] = {d: deque() for d in PRIORITY_ORDER}
        self._severe_pauses: list[tuple[int, int]] = []  # (start_ms, duration_ms)
        self._seen_pause_starts: set[int] = set()
        # Repeated words are discrete events (like long pauses): (t_ms, text) of each new hit.
        self._repetitions: list[tuple[int, str]] = []
        self._seen_repetition_starts: set[int] = set()
        self._active_stall_triggered = False
        self._dim_cooldown_until_ms: dict[DimensionName, int] = {d: 0 for d in PRIORITY_ORDER}
        self._global_cooldown_until_ms = 0
        self._pending: FeedbackEvent | None = None
        self._continuous_silence_ms = 0
        self._event_seq = 0
        self._delivered_events: list[FeedbackEvent] = []
        self._expired_events: list[FeedbackEvent] = []

    @property
    def pending_event(self) -> FeedbackEvent | None:
        return self._pending

    @property
    def delivered_events(self) -> tuple[FeedbackEvent, ...]:
        return tuple(self._delivered_events)

    @property
    def expired_events(self) -> tuple[FeedbackEvent, ...]:
        return tuple(self._expired_events)

    def _next_event_id(self) -> str:
        self._event_seq += 1
        return f"audio-fb-{self._event_seq:04d}"

    def _record_continuous_result(self, dim: DimensionName, t_ms: int, failed: bool) -> bool:
        cutoff = t_ms - self.repeated_window_ms
        hist = self._fail_history[dim]
        while hist and hist[0] < cutoff:
            hist.popleft()

        if failed:
            self._consecutive[dim] += 1
            hist.append(t_ms)
        else:
            self._consecutive[dim] = 0

        return (
            self._consecutive[dim] >= self.consecutive_fail_hops
            or len(hist) >= self.repeated_fail_count
        )

    def _select_reason(
        self,
        dim: DimensionName,
        metrics: DimensionMetrics,
        pause_triggered: bool,
        max_severe_pause_ms: int,
    ) -> tuple[str, FeedbackSeverity, str, float, float]:
        if dim == "fluency":
            if pause_triggered:
                sev: FeedbackSeverity = "critical" if max_severe_pause_ms >= self.pause_stall_ms else "warning"
                return (
                    "fluency_long_pause",
                    sev,
                    "longest_pause_ms",
                    float(max_severe_pause_ms),
                    float(self.pause_severe_ms),
                )
            if metrics.repetition_count >= 2:
                return (
                    "fluency_repetition_burst",
                    "warning",
                    "repetition_count",
                    float(metrics.repetition_count),
                    2.0,
                )
            return (
                "fluency_filler_spike",
                "warning",
                "fillers_per_min",
                float(metrics.fillers_per_min),
                12.0,
            )

        if dim == "pace":
            if metrics.wpm < 105.0:
                return ("pace_too_slow", "warning", "wpm", float(metrics.wpm), 105.0)
            return ("pace_too_fast", "warning", "wpm", float(metrics.wpm), 180.0)

        if dim == "steadiness":
            if metrics.rms_drop_db >= 9.0 or metrics.rms_std_dbfs > 7.5:
                if metrics.rms_drop_db >= 9.0:
                    return ("steadiness_volume_drop", "warning", "rms_drop_db", float(metrics.rms_drop_db), 9.0)
                return ("steadiness_volume_drop", "warning", "rms_std_dbfs", float(metrics.rms_std_dbfs), 7.5)
            if metrics.pitch_range_p90_p10_semitones > 12.0:
                return (
                    "steadiness_pitch_erratic",
                    "warning",
                    "pitch_range_p90_p10_semitones",
                    float(metrics.pitch_range_p90_p10_semitones),
                    12.0,
                )
            return (
                "steadiness_pitch_erratic",
                "warning",
                "pitch_std_semitones",
                float(metrics.pitch_std_semitones),
                5.5,
            )

        return (
            "clarity_low",
            "warning",
            "clarity_index",
            float(metrics.clarity_index),
            0.65,
        )

    def on_hop(
        self,
        metrics: DimensionMetrics,
        recent_pauses: Sequence[PauseInterval] = (),
        active_pause_ms: int = 0,
        repetitions: Sequence[DisfluencyHit] = (),
    ) -> FeedbackEvent | None:
        """Evaluate anti-nag persistence and cooldowns at a 2.0 s hop."""
        t_ms = metrics.t_ms

        # Register newly transcribed repetitions ("we we", "and then and then").
        for hit in repetitions:
            if hit.kind == "repetition" and hit.t_ms not in self._seen_repetition_starts:
                self._seen_repetition_starts.add(hit.t_ms)
                self._repetitions.append((hit.t_ms, hit.text))
        rep_cutoff = t_ms - self.repetition_window_ms
        self._repetitions = [(st, txt) for st, txt in self._repetitions if st >= rep_cutoff]
        # Fires straight away (no persistence, no minimum speech): a stutter like "we we we" is
        # already two hits. A single natural "I, I think" does not interrupt.
        repetition_burst = len(self._repetitions) >= self.repetition_burst_count

        # Expire stale pending cue if TTL elapsed before a gap occurred.
        if self._pending is not None and (t_ms - self._pending.t_ms) > self.cue_ttl_ms:
            self._expired_events.append(self._pending)
            self._pending = None

        # Register completed severe pauses (>= 1,500 ms) into the 30 s discrete-pause window.
        for p in recent_pauses:
            if p.duration_ms >= self.pause_severe_ms and p.start_ms not in self._seen_pause_starts:
                self._seen_pause_starts.add(p.start_ms)
                self._severe_pauses.append((p.start_ms, p.duration_ms))

        pause_cutoff = t_ms - self.pause_window_ms
        self._severe_pauses = [(st, dur) for st, dur in self._severe_pauses if st >= pause_cutoff]

        if active_pause_ms < self.pause_stall_ms:
            self._active_stall_triggered = False

        max_completed_pause_ms = max((dur for _, dur in self._severe_pauses), default=0)
        max_pause_ms = max(max_completed_pause_ms, active_pause_ms)

        # Discrete pause rule: >= 2 pauses >= 1,500 ms in 30 s OR 1 stall >= 2,500 ms.
        live_stall = active_pause_ms >= self.pause_stall_ms and not self._active_stall_triggered
        completed_stall = max_completed_pause_ms >= self.pause_stall_ms
        repeated_pauses = len(self._severe_pauses) >= self.pause_repeat_count
        pause_eligible = repeated_pauses or completed_stall or live_stall

        # Continuous non-pause fluency check (filler / repetition fails only).
        if metrics.has_sufficient_speech:
            non_pause_fluency_fail = (
                (metrics.fillers_per_min >= 12.0 and metrics.filler_ratio >= 0.06)
                or (metrics.repetition_count >= 2)
                or (metrics.filler_ratio > 0 and not metrics.fluency_passed and metrics.longest_pause_ms < 1500 and metrics.unnatural_pause_count < 2)
            )
            fluency_cont_eligible = self._record_continuous_result("fluency", t_ms, non_pause_fluency_fail)
            pace_eligible = self._record_continuous_result("pace", t_ms, not metrics.pace_passed)
            steadiness_eligible = self._record_continuous_result("steadiness", t_ms, not metrics.steadiness_passed)
            clarity_eligible = self._record_continuous_result("clarity", t_ms, not metrics.clarity_passed)
        else:
            fluency_cont_eligible = False
            pace_eligible = False
            steadiness_eligible = False
            clarity_eligible = False

        if t_ms < self._global_cooldown_until_ms:
            return None

        eligible_map: dict[DimensionName, bool] = {
            "fluency": repetition_burst or pause_eligible or fluency_cont_eligible,
            "pace": pace_eligible,
            "steadiness": steadiness_eligible,
            "clarity": clarity_eligible,
        }

        chosen_dim: DimensionName | None = None
        for dim in PRIORITY_ORDER:
            if not eligible_map[dim]:
                continue
            if t_ms < self._dim_cooldown_until_ms[dim]:
                continue
            chosen_dim = dim
            break

        if chosen_dim is None:
            return None

        # Do not overwrite an active higher-or-equal priority pending cue.
        if self._pending is not None:
            if PRIORITY_ORDER.index(self._pending.dimension) <= PRIORITY_ORDER.index(chosen_dim):
                return None

        if chosen_dim == "fluency" and repetition_burst:
            reason_code, severity = "fluency_repetition_burst", "warning"
            metric_name, metric_val, thresh_val = (
                "repetition_count",
                float(len(self._repetitions)),
                float(self.repetition_burst_count),
            )
            cue_text = repetition_cue_text(self._repetitions[-1][1])
        else:
            reason_code, severity, metric_name, metric_val, thresh_val = self._select_reason(
                dim=chosen_dim,
                metrics=metrics,
                pause_triggered=(chosen_dim == "fluency" and pause_eligible),
                max_severe_pause_ms=max_pause_ms,
            )
            _, _, cue_text = CUE_TEMPLATES[reason_code]

        consec_count = max(1, self._consecutive[chosen_dim])
        if chosen_dim == "fluency" and repetition_burst:
            consec_count = max(1, len(self._repetitions))
        elif chosen_dim == "fluency" and pause_eligible:
            consec_count = max(1, len(self._severe_pauses))

        candidate = FeedbackEvent(
            event_id=self._next_event_id(),
            t_ms=t_ms,
            spoken_at_ms=None,
            dimension=chosen_dim,
            reason_code=reason_code,
            severity=severity,
            cue_text=cue_text,
            trigger_metric_name=metric_name,
            trigger_metric_value=round(metric_val, 3),
            threshold_value=round(thresh_val, 3),
            consecutive_fail_hops=consec_count,
            tail_guard_ms=self.tail_guard_ms,
            delivered_via_tts=False,
        )
        if live_stall:
            self._active_stall_triggered = True
        self._pending = candidate
        return candidate

    def _deliver_pending(self, t_ms: int, tts: TTSBackend | None) -> FeedbackEvent:
        assert self._pending is not None
        pending = self._pending
        self._pending = None

        if tts is not None:
            start_ms, end_ms = tts.speak(pending.cue_text, now_ms=t_ms)
        else:
            start_ms, end_ms = t_ms, t_ms + 800

        delivered = replace(
            pending,
            spoken_at_ms=start_ms,
            delivered_via_tts=True,
        )

        # Start cooldowns only upon actual delivery; clear that dimension's fail buffer.
        dim_cooldown = (
            self.repetition_cooldown_ms
            if delivered.reason_code == "fluency_repetition_burst"
            else self.dimension_cooldown_ms
        )
        self._dim_cooldown_until_ms[delivered.dimension] = start_ms + dim_cooldown
        self._global_cooldown_until_ms = end_ms + self.global_cooldown_ms
        self._consecutive[delivered.dimension] = 0
        self._fail_history[delivered.dimension].clear()
        if delivered.reason_code == "fluency_long_pause":
            self._severe_pauses.clear()
        if delivered.reason_code == "fluency_repetition_burst":
            self._repetitions.clear()

        self._delivered_events.append(delivered)
        return delivered

    def on_vad_frame(
        self,
        t_ms: int,
        is_speech: bool,
        frame_duration_ms: int = 32,
        tts: TTSBackend | None = None,
    ) -> FeedbackEvent | None:
        """Check natural-gap silence (>= 350 ms) and TTL (3,000 ms) per 32 ms VAD frame."""
        if is_speech:
            self._continuous_silence_ms = 0
        else:
            self._continuous_silence_ms += int(frame_duration_ms)

        if self._pending is None:
            return None

        if (t_ms - self._pending.t_ms) > self.cue_ttl_ms:
            self._expired_events.append(self._pending)
            self._pending = None
            return None

        if not is_speech and self._continuous_silence_ms >= self.natural_gap_ms:
            return self._deliver_pending(t_ms=t_ms, tts=tts)

        return None

    def flush(self, t_ms: int, tts: TTSBackend | None = None) -> FeedbackEvent | None:
        """Deliver an unexpired pending cue at end of utterance/session."""
        if self._pending is None:
            return None
        if (t_ms - self._pending.t_ms) > self.cue_ttl_ms:
            self._expired_events.append(self._pending)
            self._pending = None
            return None
        return self._deliver_pending(t_ms=t_ms, tts=tts)
