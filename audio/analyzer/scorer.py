"""Display-only SessionScore computation and `outputs/audio_features.json` export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from audio.features.vad import PauseInterval
from audio.schemas import (
    AudioFeatureExport,
    DimensionMetrics,
    DimensionName,
    FeedbackEvent,
    SessionScore,
    TranscriptWindow,
)


def compute_session_score(
    t_ms: int,
    duration_ms: int,
    metrics_history: Sequence[DimensionMetrics],
    alerts: Sequence[FeedbackEvent] = (),
) -> SessionScore:
    """Compute a display/summary-only 0-100 composite SessionScore (never triggers TTS)."""
    active = [m for m in metrics_history if m.has_sufficient_speech]
    if active:
        pace_avg = sum(m.pace_score_0_100 for m in active) / len(active)
        fluency_avg = sum(m.fluency_score_0_100 for m in active) / len(active)
        steadiness_avg = sum(m.steadiness_score_0_100 for m in active) / len(active)
        clarity_avg = sum(m.clarity_score_0_100 for m in active) / len(active)
    else:
        pace_avg = 100.0
        fluency_avg = 100.0
        steadiness_avg = 100.0
        clarity_avg = 100.0

    overall = round(
        0.30 * fluency_avg + 0.25 * pace_avg + 0.25 * steadiness_avg + 0.20 * clarity_avg,
        1,
    )

    counts: dict[DimensionName, int] = {
        "fluency": 0,
        "pace": 0,
        "steadiness": 0,
        "clarity": 0,
    }
    for alert in alerts:
        counts[alert.dimension] += 1

    return SessionScore(
        t_ms=t_ms,
        duration_ms=duration_ms,
        overall_score_0_100=max(0.0, min(100.0, overall)),
        pace_score_0_100=round(pace_avg, 1),
        fluency_score_0_100=round(fluency_avg, 1),
        steadiness_score_0_100=round(steadiness_avg, 1),
        clarity_score_0_100=round(clarity_avg, 1),
        total_alerts_triggered=len(alerts),
        alerts_by_dimension=counts,
    )


class AudioFeatureExporter:
    """Collects deduplicated `AudioFeatureExport` events compatible with `ai/fusion.py`."""

    def __init__(self, cooldown_ms: int = 4000) -> None:
        self.cooldown_ms = int(cooldown_ms)
        self._events: list[AudioFeatureExport] = []
        self._seen_pause_starts: set[int] = set()
        self._seen_disfluency_keys: set[tuple[int, str]] = set()
        self._last_type_t_ms: dict[str, int] = {}

    @property
    def events(self) -> tuple[AudioFeatureExport, ...]:
        return tuple(sorted(self._events, key=lambda e: (e.t_ms, e.type)))

    def reset(self) -> None:
        self._events.clear()
        self._seen_pause_starts.clear()
        self._seen_disfluency_keys.clear()
        self._last_type_t_ms.clear()

    def _emit_throttled(self, t_ms: int, event_type: str, value: float | int | str) -> None:
        last_t = self._last_type_t_ms.get(event_type)
        if last_t is not None and (t_ms - last_t) < self.cooldown_ms:
            return
        self._last_type_t_ms[event_type] = t_ms
        self._events.append(AudioFeatureExport(t_ms=t_ms, type=event_type, value=value))  # type: ignore[arg-type]

    def record_pauses(self, pauses: Sequence[PauseInterval]) -> None:
        for p in pauses:
            if p.duration_ms >= 1200 and p.start_ms not in self._seen_pause_starts:
                self._seen_pause_starts.add(p.start_ms)
                self._events.append(
                    AudioFeatureExport(t_ms=p.start_ms, type="long_pause", value=p.duration_ms)
                )

    def record_transcript(self, transcript: TranscriptWindow) -> None:
        for d in transcript.disfluencies:
            key = (d.t_ms, d.kind)
            if key in self._seen_disfluency_keys:
                continue
            self._seen_disfluency_keys.add(key)
            if d.kind in ("filler", "contextual_so"):
                self._events.append(
                    AudioFeatureExport(t_ms=d.t_ms, type="filler_word", value=d.text)
                )
            elif d.kind == "repetition":
                self._events.append(
                    AudioFeatureExport(t_ms=d.t_ms, type="word_repetition", value=d.text)
                )

    def record_hop(self, metrics: DimensionMetrics) -> None:
        if not metrics.has_sufficient_speech:
            return
        if not metrics.pace_passed:
            if metrics.wpm > 185.0 or (metrics.wpm > 165.0 and metrics.articulation_wpm > 260.0):
                self._emit_throttled(metrics.t_ms, "speed_up", round(metrics.wpm / 145.0, 2))
            elif metrics.wpm < 105.0:
                self._emit_throttled(metrics.t_ms, "slow_pace", round(metrics.wpm, 1))
        if not metrics.steadiness_passed:
            if metrics.rms_drop_db >= 9.0 or metrics.rms_std_dbfs > 7.5:
                self._emit_throttled(metrics.t_ms, "rms_drop", round(-metrics.rms_drop_db, 2))
            if metrics.pitch_std_semitones > 5.5 or metrics.pitch_range_p90_p10_semitones > 12.0:
                self._emit_throttled(
                    metrics.t_ms, "pitch_instability", round(metrics.pitch_std_semitones, 2)
                )
        if not metrics.clarity_passed:
            self._emit_throttled(metrics.t_ms, "low_clarity", round(metrics.clarity_index, 3))


def extract_audio_feature_exports(
    metrics_history: Sequence[DimensionMetrics],
    pauses: Sequence[PauseInterval] = (),
    transcripts: Sequence[TranscriptWindow] = (),
) -> list[AudioFeatureExport]:
    """Batch-extract deduplicated `AudioFeatureExport` events from Stage 1/2 histories."""
    exporter = AudioFeatureExporter()
    exporter.record_pauses(pauses)
    for tw in transcripts:
        exporter.record_transcript(tw)
    for m in metrics_history:
        exporter.record_hop(m)
    return list(exporter.events)


def write_audio_features_json(
    output_path: str | Path,
    events: Sequence[AudioFeatureExport],
) -> Path:
    """Write `AudioFeatureExport` events as a JSON list matching `outputs/audio_features.json`."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = [ev.to_dict() for ev in sorted(events, key=lambda e: (e.t_ms, e.type))]
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest
