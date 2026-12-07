"""Stage 3 anti-nag persistence, cooldown, priority, and natural-gap policy."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Sequence

from audio.features.vad import PauseInterval
from audio.feedback.tts import TTSBackend
from audio.schemas import AcousticFeatures, DimensionMetrics, DimensionName, DisfluencyHit, FeedbackEvent, FeedbackSeverity

PRIORITY_ORDER: tuple[DimensionName, ...] = ("fluency", "pace", "steadiness", "clarity")
COACH_BUCKETS: tuple[str, ...] = ("fluency_pause", "fluency_filler", "pace", "steadiness", "clarity")
_BUCKET_TO_DIMENSION: dict[str, DimensionName] = {
    "fluency_pause": "fluency",
    "fluency_filler": "fluency",
    "pace": "pace",
    "steadiness": "steadiness",
    "clarity": "clarity",
}
_BUCKET_TIE_RANK: dict[str, int] = {bucket: idx for idx, bucket in enumerate(COACH_BUCKETS)}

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
    """Anti-nag coaching trigger, least-recently-coached rotation, and natural-gap delivery."""

    def __init__(
        self,
        consecutive_fail_hops: int = 2,
        repeated_fail_count: int = 3,
        repeated_window_ms: int = 30000,
        pause_severe_ms: int = 1500,
        pause_stall_ms: int = 3000,
        pause_repeat_count: int = 2,
        pause_window_ms: int = 30000,
        dimension_cooldown_ms: int = 20000,
        global_cooldown_ms: int = 6000,
        natural_gap_ms: int = 350,
        cue_ttl_ms: int = 8000,
        tail_guard_ms: int = 400,
        pause_cooldown_ms: int = 25000,
        filler_cooldown_ms: int = 15000,
        pace_micro_gap_ms: int = 150,
        pace_micro_gap_after_ms: int = 3500,
        pace_soft_override_ms: int = 4000,
        dsp_mild_sustain_ms: int = 1800,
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
        self.pause_cooldown_ms = int(pause_cooldown_ms)
        self.filler_cooldown_ms = int(filler_cooldown_ms)
        self.global_cooldown_ms = int(global_cooldown_ms)
        self.natural_gap_ms = int(natural_gap_ms)
        self.cue_ttl_ms = int(cue_ttl_ms)
        self.tail_guard_ms = int(tail_guard_ms)
        self.pace_micro_gap_ms = int(pace_micro_gap_ms)
        self.pace_micro_gap_after_ms = int(pace_micro_gap_after_ms)
        self.pace_soft_override_ms = int(pace_soft_override_ms)
        self.dsp_mild_sustain_ms = int(dsp_mild_sustain_ms)
        self.repetition_burst_count = int(repetition_burst_count)
        self.repetition_window_ms = int(repetition_window_ms)
        self.repetition_cooldown_ms = int(repetition_cooldown_ms)
        self.reset()

    def reset(self) -> None:
        self._consecutive: dict[DimensionName, int] = {d: 0 for d in PRIORITY_ORDER}
        self._fail_history: dict[DimensionName, deque[int]] = {d: deque() for d in PRIORITY_ORDER}
        self._severe_pauses: list[tuple[int, int]] = []  # (start_ms, duration_ms)
        self._seen_pause_starts: set[int] = set()
        self._has_seen_speech = False
        # Repeated words are discrete events (like long pauses): (t_ms, text) of each new hit.
        self._repetitions: list[tuple[int, str]] = []
        self._seen_repetition_starts: set[int] = set()
        self._active_stall_triggered = False
        self._active_second_pause_triggered = False
        self._dsp_steadiness_fail_since_ms: int | None = None
        self._bucket_cooldown_until_ms: dict[str, int] = {b: 0 for b in COACH_BUCKETS}
        self._last_coached_ms: dict[str, int] = {b: -1 for b in COACH_BUCKETS}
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

    @staticmethod
    def _is_extreme_breach(bucket: str, metrics: DimensionMetrics) -> bool:
        if bucket == "pace":
            return metrics.wpm >= 205.0 or (metrics.wpm > 175.0 and metrics.articulation_wpm >= 265.0)
        if bucket == "fluency_filler":
            return (
                (metrics.fillers_per_min >= 20.0 and metrics.filler_ratio >= 0.12)
                or metrics.repetition_count >= 3
            )
        if bucket == "steadiness":
            return (
                metrics.rms_drop_db >= 11.0
                or metrics.pitch_range_p90_p10_semitones >= 14.5
                or metrics.pitch_std_semitones >= 6.8
            )
        if bucket == "clarity":
            return metrics.clarity_index < 0.50 or metrics.mean_word_confidence < 0.40
        return False

    def _record_continuous_result(
        self,
        dim: DimensionName,
        t_ms: int,
        failed: bool,
        extreme_breach: bool = False,
    ) -> bool:
        cutoff = t_ms - self.repeated_window_ms
        hist = self._fail_history[dim]
        while hist and hist[0] < cutoff:
            hist.popleft()

        if failed:
            self._consecutive[dim] += 1
            hist.append(t_ms)
        else:
            self._consecutive[dim] = 0
            return False

        return (
            extreme_breach
            or self._consecutive[dim] >= self.consecutive_fail_hops
            or len(hist) >= self.repeated_fail_count
        )

    def _update_pause_state(
        self,
        t_ms: int,
        recent_pauses: Sequence[PauseInterval],
        active_pause_ms: int,
    ) -> tuple[bool, bool, int]:
        """Update 30 s pause window and return `(pause_eligible, live_stall, max_pause_ms)`."""
        if recent_pauses:
            self._has_seen_speech = True

        for p in recent_pauses:
            if p.duration_ms >= self.pause_severe_ms and p.start_ms not in self._seen_pause_starts:
                self._seen_pause_starts.add(p.start_ms)
                self._severe_pauses.append((p.start_ms, p.duration_ms))

        pause_cutoff = t_ms - self.pause_window_ms
        self._severe_pauses = [(st, dur) for st, dur in self._severe_pauses if st >= pause_cutoff]

        if active_pause_ms < self.pause_stall_ms:
            self._active_stall_triggered = False
        if active_pause_ms < self.pause_severe_ms:
            self._active_second_pause_triggered = False

        max_completed_pause_ms = max((dur for _, dur in self._severe_pauses), default=0)
        max_pause_ms = max(max_completed_pause_ms, active_pause_ms)

        completed_stall = max_completed_pause_ms >= self.pause_stall_ms
        repeated_pauses = len(self._severe_pauses) >= self.pause_repeat_count
        live_stall = (
            self._has_seen_speech
            and active_pause_ms >= self.pause_stall_ms
            and not self._active_stall_triggered
        )
        active_second_pause = (
            self._has_seen_speech
            and len(self._severe_pauses) >= 1
            and active_pause_ms >= self.pause_severe_ms
            and not self._active_second_pause_triggered
        )
        pause_eligible = repeated_pauses or completed_stall or live_stall or active_second_pause
        return pause_eligible, live_stall, max_pause_ms

    def _select_reason_for_bucket(
        self,
        bucket: str,
        *,
        max_severe_pause_ms: int,
        metrics: DimensionMetrics | None = None,
        acoustic: AcousticFeatures | None = None,
    ) -> tuple[str, FeedbackSeverity, str, float, float]:
        if bucket == "fluency_pause":
            sev: FeedbackSeverity = "critical" if max_severe_pause_ms >= self.pause_stall_ms else "warning"
            return (
                "fluency_long_pause",
                sev,
                "longest_pause_ms",
                float(max_severe_pause_ms),
                float(self.pause_stall_ms if sev == "critical" else self.pause_severe_ms),
            )

        if bucket == "fluency_filler":
            assert metrics is not None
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

        if bucket == "pace":
            assert metrics is not None
            if metrics.wpm < 105.0:
                return ("pace_too_slow", "warning", "wpm", float(metrics.wpm), 105.0)
            return ("pace_too_fast", "warning", "wpm", float(metrics.wpm), 185.0)

        if bucket == "steadiness":
            rms_drop = float(metrics.rms_drop_db if metrics is not None else acoustic.rms_drop_db)  # type: ignore[union-attr]
            rms_std = float(metrics.rms_std_dbfs if metrics is not None else acoustic.rms_std_dbfs)  # type: ignore[union-attr]
            pitch_rng = float(
                metrics.pitch_range_p90_p10_semitones
                if metrics is not None
                else acoustic.pitch_range_p90_p10_semitones  # type: ignore[union-attr]
            )
            pitch_std = float(
                metrics.pitch_std_semitones if metrics is not None else acoustic.pitch_std_semitones  # type: ignore[union-attr]
            )
            if rms_drop >= 9.0 or rms_std > 7.5:
                if rms_drop >= 9.0:
                    return ("steadiness_volume_drop", "warning", "rms_drop_db", rms_drop, 9.0)
                return ("steadiness_volume_drop", "warning", "rms_std_dbfs", rms_std, 7.5)
            if pitch_rng > 13.8:
                return ("steadiness_pitch_erratic", "warning", "pitch_range_p90_p10_semitones", pitch_rng, 13.8)
            return ("steadiness_pitch_erratic", "warning", "pitch_std_semitones", pitch_std, 5.8)

        assert metrics is not None
        return ("clarity_low", "warning", "clarity_index", float(metrics.clarity_index), 0.65)

    def _choose_and_arm(
        self,
        *,
        t_ms: int,
        eligible_buckets: list[str],
        max_pause_ms: int,
        live_stall: bool,
        active_pause_ms: int,
        metrics: DimensionMetrics | None = None,
        acoustic: AcousticFeatures | None = None,
        repetition_burst: bool = False,
    ) -> FeedbackEvent | None:
        if t_ms < self._global_cooldown_until_ms or not eligible_buckets:
            return None

        ready = [b for b in eligible_buckets if t_ms >= self._bucket_cooldown_until_ms[b]]
        if not ready:
            return None

        # Only critical >= 3,000 ms stalls override fair least-recently-coached rotation.
        critical_stall = "fluency_pause" in ready and max_pause_ms >= self.pause_stall_ms
        if critical_stall:
            chosen_bucket = "fluency_pause"
        else:
            chosen_bucket = min(ready, key=lambda b: (self._last_coached_ms[b], _BUCKET_TIE_RANK[b]))

        chosen_dim = _BUCKET_TO_DIMENSION[chosen_bucket]
        if chosen_bucket == "fluency_filler" and repetition_burst and self._repetitions:
            reason_code = "fluency_repetition_burst"
            severity: FeedbackSeverity = "warning"
            metric_name = "repetition_count"
            metric_val = float(len(self._repetitions))
            thresh_val = float(self.repetition_burst_count)
            cue_text = repetition_cue_text(self._repetitions[-1][1])
            consec_count = max(1, len(self._repetitions))
        else:
            reason_code, severity, metric_name, metric_val, thresh_val = self._select_reason_for_bucket(
                chosen_bucket,
                max_severe_pause_ms=max_pause_ms,
                metrics=metrics,
                acoustic=acoustic,
            )
            _, _, cue_text = CUE_TEMPLATES[reason_code]
            if chosen_bucket == "fluency_pause":
                consec_count = max(1, len(self._severe_pauses))
            else:
                consec_count = max(1, self._consecutive[chosen_dim])

        # Keep an existing pending cue unless upgrading to a critical stall.
        if self._pending is not None:
            if self._pending.severity == "critical" or severity != "critical":
                return None
            if self._pending.reason_code == reason_code:
                return None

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
        if chosen_bucket == "fluency_pause" and active_pause_ms >= self.pause_severe_ms:
            self._active_second_pause_triggered = True
        self._pending = candidate
        return candidate

    def on_dsp_tick(
        self,
        t_ms: int,
        acoustic: AcousticFeatures,
        recent_pauses: Sequence[PauseInterval] = (),
        voiced_rms_mean_dbfs: float | None = None,
    ) -> FeedbackEvent | None:
        """Evaluate 250 ms fast-path pure-DSP cues (`long_pause`, `rms_drop`, `pitch_erratic`)."""
        del voiced_rms_mean_dbfs  # AcousticFeatures already carries rolling rms_drop_db & rms_std_dbfs.
        if acoustic.is_speech or acoustic.voiced_frame_count >= 10:
            self._has_seen_speech = True

        if self._pending is not None and (t_ms - self._pending.t_ms) > self.cue_ttl_ms:
            self._expired_events.append(self._pending)
            self._pending = None

        pause_eligible, live_stall, max_pause_ms = self._update_pause_state(
            t_ms=t_ms,
            recent_pauses=recent_pauses,
            active_pause_ms=acoustic.active_pause_ms,
        )

        steadiness_fast_eligible = False
        if (
            self._has_seen_speech
            and t_ms >= 4000
            and acoustic.voiced_ratio >= 0.30
            and acoustic.voiced_frame_count >= 40
        ):
            dsp_fail = (
                acoustic.rms_drop_db >= 9.0
                or acoustic.rms_std_dbfs > 7.5
                or acoustic.pitch_std_semitones > 5.8
                or acoustic.pitch_range_p90_p10_semitones > 13.8
            )
            if dsp_fail:
                if self._dsp_steadiness_fail_since_ms is None:
                    self._dsp_steadiness_fail_since_ms = t_ms
                dsp_extreme = (
                    acoustic.rms_drop_db >= 11.0
                    or acoustic.pitch_range_p90_p10_semitones >= 14.5
                    or acoustic.pitch_std_semitones >= 6.8
                )
                dsp_sustained = (t_ms - self._dsp_steadiness_fail_since_ms) >= self.dsp_mild_sustain_ms
                steadiness_fast_eligible = dsp_extreme or dsp_sustained
            else:
                self._dsp_steadiness_fail_since_ms = None
        else:
            self._dsp_steadiness_fail_since_ms = None

        eligible_buckets: list[str] = []
        if pause_eligible:
            eligible_buckets.append("fluency_pause")
        if steadiness_fast_eligible:
            eligible_buckets.append("steadiness")

        return self._choose_and_arm(
            t_ms=t_ms,
            eligible_buckets=eligible_buckets,
            max_pause_ms=max_pause_ms,
            live_stall=live_stall,
            active_pause_ms=acoustic.active_pause_ms,
            acoustic=acoustic,
        )

    def on_hop(
        self,
        metrics: DimensionMetrics,
        recent_pauses: Sequence[PauseInterval] = (),
        active_pause_ms: int = 0,
        repetitions: Sequence[DisfluencyHit] = (),
    ) -> FeedbackEvent | None:
        """Evaluate anti-nag persistence, severity tiers, and fair rotation on each hop."""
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

        if metrics.has_sufficient_speech:
            self._has_seen_speech = True

        if self._pending is not None and (t_ms - self._pending.t_ms) > self.cue_ttl_ms:
            self._expired_events.append(self._pending)
            self._pending = None

        pause_eligible, live_stall, max_pause_ms = self._update_pause_state(
            t_ms=t_ms,
            recent_pauses=recent_pauses,
            active_pause_ms=active_pause_ms,
        )

        eligible_buckets: list[str] = []
        if pause_eligible:
            eligible_buckets.append("fluency_pause")
        if repetition_burst:
            eligible_buckets.append("fluency_filler")

        if metrics.has_sufficient_speech:
            non_pause_fluency_fail = (
                (metrics.fillers_per_min >= 12.0 and metrics.filler_ratio >= 0.06)
                or (metrics.repetition_count >= 2)
                or (
                    metrics.filler_ratio > 0
                    and not metrics.fluency_passed
                    and metrics.longest_pause_ms < 1500
                    and metrics.unnatural_pause_count < 2
                )
            )
            if self._record_continuous_result(
                "fluency",
                t_ms,
                non_pause_fluency_fail,
                extreme_breach=self._is_extreme_breach("fluency_filler", metrics),
            ) and "fluency_filler" not in eligible_buckets:
                eligible_buckets.append("fluency_filler")

            if self._record_continuous_result(
                "pace",
                t_ms,
                not metrics.pace_passed,
                extreme_breach=self._is_extreme_breach("pace", metrics),
            ):
                eligible_buckets.append("pace")

            if self._record_continuous_result(
                "steadiness",
                t_ms,
                not metrics.steadiness_passed,
                extreme_breach=self._is_extreme_breach("steadiness", metrics),
            ):
                eligible_buckets.append("steadiness")

            if self._record_continuous_result(
                "clarity",
                t_ms,
                not metrics.clarity_passed,
                extreme_breach=self._is_extreme_breach("clarity", metrics),
            ):
                eligible_buckets.append("clarity")

        return self._choose_and_arm(
            t_ms=t_ms,
            eligible_buckets=eligible_buckets,
            max_pause_ms=max_pause_ms,
            live_stall=live_stall,
            active_pause_ms=active_pause_ms,
            metrics=metrics,
            repetition_burst=repetition_burst,
        )

    def _cooldown_for_reason(self, reason_code: str, dimension: DimensionName) -> tuple[str, int]:
        if reason_code == "fluency_long_pause":
            return "fluency_pause", self.pause_cooldown_ms
        if reason_code == "fluency_repetition_burst":
            return "fluency_filler", self.repetition_cooldown_ms
        if dimension == "fluency":
            return "fluency_filler", self.filler_cooldown_ms
        return str(dimension), self.dimension_cooldown_ms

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

        # Start split cooldowns & fairness timestamp only upon delivery.
        bucket, bucket_cooldown_ms = self._cooldown_for_reason(delivered.reason_code, delivered.dimension)
        self._bucket_cooldown_until_ms[bucket] = start_ms + bucket_cooldown_ms
        self._last_coached_ms[bucket] = start_ms
        self._global_cooldown_until_ms = end_ms + self.global_cooldown_ms

        self._consecutive[delivered.dimension] = 0
        self._fail_history[delivered.dimension].clear()
        if delivered.reason_code == "fluency_long_pause":
            self._severe_pauses.clear()
        if delivered.dimension == "steadiness":
            self._dsp_steadiness_fail_since_ms = None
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
        """Check natural-gap silence (>= 350 ms), pace micro-gap/override, and TTL per 32 ms VAD frame."""
        if is_speech:
            self._has_seen_speech = True
            self._continuous_silence_ms = 0
        else:
            self._continuous_silence_ms += int(frame_duration_ms)

        if self._pending is None:
            return None

        pending_age_ms = t_ms - self._pending.t_ms
        if pending_age_ms > self.cue_ttl_ms:
            self._expired_events.append(self._pending)
            self._pending = None
            return None

        if not is_speech:
            required_gap_ms = (
                max(self.natural_gap_ms, 800)
                if self._pending.reason_code == "fluency_long_pause"
                else self.natural_gap_ms
            )
            if self._continuous_silence_ms >= required_gap_ms:
                return self._deliver_pending(t_ms=t_ms, tts=tts)

        if self._pending.reason_code == "pace_too_fast":
            if pending_age_ms >= self.pace_soft_override_ms:
                return self._deliver_pending(t_ms=t_ms, tts=tts)
            if (
                not is_speech
                and pending_age_ms >= self.pace_micro_gap_after_ms
                and self._continuous_silence_ms >= self.pace_micro_gap_ms
            ):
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
