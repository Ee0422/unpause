"""Strict typed contracts for the real-time English audio coaching pipeline (`audio/`).

All quantities carry explicit unit suffixes in field names (`_ms`, `_hz`, `_dbfs`,
`_db`, `_semitones`, `_wpm`, `_ratio`, `_0_100`). This module is a pure stdlib leaf
contract layer: zero third-party imports, zero DSP/STT/TTS logic, and zero warm-up
or personal-baseline state.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any, Literal

DimensionName = Literal["fluency", "pace", "steadiness", "clarity"]
DisfluencyKind = Literal["filler", "contextual_so", "repetition"]
FeedbackSeverity = Literal["warning", "critical"]
AudioExportEventType = Literal[
    "long_pause",
    "volume_drop",
    "rms_drop",
    "speed_up",
    "slow_pace",
    "filler_word",
    "word_repetition",
    "pitch_instability",
    "low_clarity",
]


def _require_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


def _require_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _require_finite_float(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def _require_range(name: str, value: float, low: float, high: float) -> None:
    _require_finite_float(name, value)
    num = float(value)
    if num < low or num > high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {value!r}")


def _require_non_empty_str(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")


@dataclass(frozen=True, slots=True)
class WordToken:
    """Single English word emitted by chunked STT with millisecond timestamps."""

    word: str
    start_ms: int
    end_ms: int
    probability: float

    def __post_init__(self) -> None:
        _require_non_empty_str("word", self.word)
        _require_non_negative_int("start_ms", self.start_ms)
        _require_non_negative_int("end_ms", self.end_ms)
        if self.end_ms < self.start_ms:
            raise ValueError(f"end_ms ({self.end_ms}) must be >= start_ms ({self.start_ms})")
        _require_range("probability", self.probability, 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "probability": float(self.probability),
        }


@dataclass(frozen=True, slots=True)
class DisfluencyHit:
    """Detected filler word, contextual hesitation 'so', or repeated word."""

    t_ms: int
    end_ms: int
    text: str
    kind: DisfluencyKind
    confidence: float

    def __post_init__(self) -> None:
        _require_non_negative_int("t_ms", self.t_ms)
        _require_non_negative_int("end_ms", self.end_ms)
        if self.end_ms < self.t_ms:
            raise ValueError(f"end_ms ({self.end_ms}) must be >= t_ms ({self.t_ms})")
        _require_non_empty_str("text", self.text)
        if self.kind not in ("filler", "contextual_so", "repetition"):
            raise ValueError(f"Invalid DisfluencyKind: {self.kind!r}")
        _require_range("confidence", self.confidence, 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_ms": self.t_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "kind": self.kind,
            "confidence": float(self.confidence),
        }


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """Raw 16 kHz mono signed 16-bit PCM frame from live mic or .wav replay."""

    frame_index: int
    t_ms: int
    duration_ms: int
    sample_rate_hz: int
    channels: int
    pcm_s16le: bytes
    is_gated_tts: bool = False

    def __post_init__(self) -> None:
        _require_non_negative_int("frame_index", self.frame_index)
        _require_non_negative_int("t_ms", self.t_ms)
        _require_positive_int("duration_ms", self.duration_ms)
        if self.sample_rate_hz != 16000:
            raise ValueError(f"sample_rate_hz must be 16000, got {self.sample_rate_hz!r}")
        if self.channels != 1:
            raise ValueError(f"channels must be 1 (mono), got {self.channels!r}")
        if not isinstance(self.pcm_s16le, (bytes, bytearray)):
            raise ValueError("pcm_s16le must be bytes")
        expected_samples = round(self.sample_rate_hz * self.duration_ms / 1000.0)
        expected_bytes = expected_samples * self.channels * 2
        if len(self.pcm_s16le) != expected_bytes:
            raise ValueError(
                f"pcm_s16le length must be {expected_bytes} bytes for {self.duration_ms} ms "
                f"at {self.sample_rate_hz} Hz mono int16, got {len(self.pcm_s16le)}"
            )
        if not isinstance(self.is_gated_tts, bool):
            raise ValueError(f"is_gated_tts must be bool, got {self.is_gated_tts!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "t_ms": self.t_ms,
            "duration_ms": self.duration_ms,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "pcm_s16le_b64": base64.b64encode(bytes(self.pcm_s16le)).decode("ascii"),
            "is_gated_tts": self.is_gated_tts,
        }


@dataclass(frozen=True, slots=True)
class AcousticFeatures:
    """Stage 1A local DSP telemetry with within-window semitone pitch normalization."""

    t_ms: int
    window_ms: int
    is_speech: bool
    speech_prob: float
    rms_dbfs: float
    rms_std_dbfs: float
    rms_drop_db: float
    pitch_semitones: float | None
    pitch_std_semitones: float
    pitch_range_p90_p10_semitones: float
    active_pause_ms: int
    voiced_ratio: float
    voiced_frame_count: int

    def __post_init__(self) -> None:
        _require_non_negative_int("t_ms", self.t_ms)
        _require_positive_int("window_ms", self.window_ms)
        if not isinstance(self.is_speech, bool):
            raise ValueError(f"is_speech must be bool, got {self.is_speech!r}")
        _require_range("speech_prob", self.speech_prob, 0.0, 1.0)
        _require_range("rms_dbfs", self.rms_dbfs, -120.0, 0.0)
        _require_range("rms_std_dbfs", self.rms_std_dbfs, 0.0, 120.0)
        _require_range("rms_drop_db", self.rms_drop_db, 0.0, 120.0)
        if self.pitch_semitones is not None:
            _require_range("pitch_semitones", self.pitch_semitones, -36.0, 36.0)
        _require_range("pitch_std_semitones", self.pitch_std_semitones, 0.0, 36.0)
        _require_range("pitch_range_p90_p10_semitones", self.pitch_range_p90_p10_semitones, 0.0, 48.0)
        _require_non_negative_int("active_pause_ms", self.active_pause_ms)
        _require_range("voiced_ratio", self.voiced_ratio, 0.0, 1.0)
        _require_non_negative_int("voiced_frame_count", self.voiced_frame_count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_ms": self.t_ms,
            "window_ms": self.window_ms,
            "is_speech": self.is_speech,
            "speech_prob": float(self.speech_prob),
            "rms_dbfs": float(self.rms_dbfs),
            "rms_std_dbfs": float(self.rms_std_dbfs),
            "rms_drop_db": float(self.rms_drop_db),
            "pitch_semitones": float(self.pitch_semitones) if self.pitch_semitones is not None else None,
            "pitch_std_semitones": float(self.pitch_std_semitones),
            "pitch_range_p90_p10_semitones": float(self.pitch_range_p90_p10_semitones),
            "active_pause_ms": self.active_pause_ms,
            "voiced_ratio": float(self.voiced_ratio),
            "voiced_frame_count": self.voiced_frame_count,
        }


@dataclass(frozen=True, slots=True)
class TranscriptWindow:
    """Stage 1B stitched English STT window and extracted disfluencies."""

    window_start_ms: int
    window_end_ms: int
    effective_window_ms: int
    text: str
    words: tuple[WordToken, ...]
    disfluencies: tuple[DisfluencyHit, ...]
    word_count: int
    filler_count: int
    repetition_count: int
    hedge_count: int
    mean_word_confidence: float
    language: Literal["en"] = "en"

    def __post_init__(self) -> None:
        _require_non_negative_int("window_start_ms", self.window_start_ms)
        _require_non_negative_int("window_end_ms", self.window_end_ms)
        if self.window_end_ms < self.window_start_ms:
            raise ValueError(
                f"window_end_ms ({self.window_end_ms}) must be >= window_start_ms ({self.window_start_ms})"
            )
        _require_non_negative_int("effective_window_ms", self.effective_window_ms)
        if not isinstance(self.text, str):
            raise ValueError(f"text must be str, got {type(self.text).__name__}")
        if not isinstance(self.words, tuple) or not all(isinstance(w, WordToken) for w in self.words):
            raise ValueError("words must be a tuple[WordToken, ...]")
        if not isinstance(self.disfluencies, tuple) or not all(
            isinstance(d, DisfluencyHit) for d in self.disfluencies
        ):
            raise ValueError("disfluencies must be a tuple[DisfluencyHit, ...]")
        _require_non_negative_int("word_count", self.word_count)
        _require_non_negative_int("filler_count", self.filler_count)
        _require_non_negative_int("repetition_count", self.repetition_count)
        _require_non_negative_int("hedge_count", self.hedge_count)
        _require_range("mean_word_confidence", self.mean_word_confidence, 0.0, 1.0)
        if self.language != "en":
            raise ValueError(f"language must be 'en', got {self.language!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_start_ms": self.window_start_ms,
            "window_end_ms": self.window_end_ms,
            "effective_window_ms": self.effective_window_ms,
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
            "disfluencies": [d.to_dict() for d in self.disfluencies],
            "word_count": self.word_count,
            "filler_count": self.filler_count,
            "repetition_count": self.repetition_count,
            "hedge_count": self.hedge_count,
            "mean_word_confidence": float(self.mean_word_confidence),
            "language": self.language,
        }


@dataclass(frozen=True, slots=True)
class DimensionMetrics:
    """Stage 2 per-dimension objective English metrics and pass/fail flags for one hop."""

    t_ms: int
    window_ms: int
    has_sufficient_speech: bool

    # Pace Control
    wpm: float
    articulation_wpm: float
    pace_passed: bool
    pace_score_0_100: float

    # Fluency
    fillers_per_min: float
    filler_ratio: float
    repetition_count: int
    longest_pause_ms: int
    unnatural_pause_count: int
    fluency_passed: bool
    fluency_score_0_100: float

    # Vocal Steadiness
    pitch_std_semitones: float
    pitch_range_p90_p10_semitones: float
    rms_mean_dbfs: float
    rms_std_dbfs: float
    rms_drop_db: float
    steadiness_passed: bool
    steadiness_score_0_100: float

    # Content Clarity (100% local deterministic proxy)
    mean_word_confidence: float
    disfluency_ratio: float
    hedge_ratio: float
    fragment_ratio: float
    clarity_index: float
    clarity_passed: bool
    clarity_score_0_100: float

    def __post_init__(self) -> None:
        _require_non_negative_int("t_ms", self.t_ms)
        _require_positive_int("window_ms", self.window_ms)
        if not isinstance(self.has_sufficient_speech, bool):
            raise ValueError("has_sufficient_speech must be bool")

        _require_range("wpm", self.wpm, 0.0, 500.0)
        _require_range("articulation_wpm", self.articulation_wpm, 0.0, 600.0)
        _require_range("pace_score_0_100", self.pace_score_0_100, 0.0, 100.0)

        _require_range("fillers_per_min", self.fillers_per_min, 0.0, 300.0)
        _require_range("filler_ratio", self.filler_ratio, 0.0, 1.0)
        _require_non_negative_int("repetition_count", self.repetition_count)
        _require_non_negative_int("longest_pause_ms", self.longest_pause_ms)
        _require_non_negative_int("unnatural_pause_count", self.unnatural_pause_count)
        _require_range("fluency_score_0_100", self.fluency_score_0_100, 0.0, 100.0)

        _require_range("pitch_std_semitones", self.pitch_std_semitones, 0.0, 36.0)
        _require_range("pitch_range_p90_p10_semitones", self.pitch_range_p90_p10_semitones, 0.0, 48.0)
        _require_range("rms_mean_dbfs", self.rms_mean_dbfs, -120.0, 0.0)
        _require_range("rms_std_dbfs", self.rms_std_dbfs, 0.0, 120.0)
        _require_range("rms_drop_db", self.rms_drop_db, 0.0, 120.0)
        _require_range("steadiness_score_0_100", self.steadiness_score_0_100, 0.0, 100.0)

        _require_range("mean_word_confidence", self.mean_word_confidence, 0.0, 1.0)
        _require_range("disfluency_ratio", self.disfluency_ratio, 0.0, 1.0)
        _require_range("hedge_ratio", self.hedge_ratio, 0.0, 1.0)
        _require_range("fragment_ratio", self.fragment_ratio, 0.0, 1.0)
        _require_range("clarity_index", self.clarity_index, 0.0, 1.0)
        _require_range("clarity_score_0_100", self.clarity_score_0_100, 0.0, 100.0)

        for flag_name in ("pace_passed", "fluency_passed", "steadiness_passed", "clarity_passed"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} must be bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_ms": self.t_ms,
            "window_ms": self.window_ms,
            "has_sufficient_speech": self.has_sufficient_speech,
            "pace": {
                "wpm": float(self.wpm),
                "articulation_wpm": float(self.articulation_wpm),
                "passed": self.pace_passed,
                "score_0_100": float(self.pace_score_0_100),
            },
            "fluency": {
                "fillers_per_min": float(self.fillers_per_min),
                "filler_ratio": float(self.filler_ratio),
                "repetition_count": self.repetition_count,
                "longest_pause_ms": self.longest_pause_ms,
                "unnatural_pause_count": self.unnatural_pause_count,
                "passed": self.fluency_passed,
                "score_0_100": float(self.fluency_score_0_100),
            },
            "steadiness": {
                "pitch_std_semitones": float(self.pitch_std_semitones),
                "pitch_range_p90_p10_semitones": float(self.pitch_range_p90_p10_semitones),
                "rms_mean_dbfs": float(self.rms_mean_dbfs),
                "rms_std_dbfs": float(self.rms_std_dbfs),
                "rms_drop_db": float(self.rms_drop_db),
                "passed": self.steadiness_passed,
                "score_0_100": float(self.steadiness_score_0_100),
            },
            "clarity": {
                "mean_word_confidence": float(self.mean_word_confidence),
                "disfluency_ratio": float(self.disfluency_ratio),
                "hedge_ratio": float(self.hedge_ratio),
                "fragment_ratio": float(self.fragment_ratio),
                "clarity_index": float(self.clarity_index),
                "passed": self.clarity_passed,
                "score_0_100": float(self.clarity_score_0_100),
            },
        }


@dataclass(frozen=True, slots=True)
class SessionScore:
    """Display/summary-only 0-100 composite score (never used to trigger TTS)."""

    t_ms: int
    duration_ms: int
    overall_score_0_100: float
    pace_score_0_100: float
    fluency_score_0_100: float
    steadiness_score_0_100: float
    clarity_score_0_100: float
    total_alerts_triggered: int
    alerts_by_dimension: dict[DimensionName, int]

    def __post_init__(self) -> None:
        _require_non_negative_int("t_ms", self.t_ms)
        _require_non_negative_int("duration_ms", self.duration_ms)
        _require_range("overall_score_0_100", self.overall_score_0_100, 0.0, 100.0)
        _require_range("pace_score_0_100", self.pace_score_0_100, 0.0, 100.0)
        _require_range("fluency_score_0_100", self.fluency_score_0_100, 0.0, 100.0)
        _require_range("steadiness_score_0_100", self.steadiness_score_0_100, 0.0, 100.0)
        _require_range("clarity_score_0_100", self.clarity_score_0_100, 0.0, 100.0)
        _require_non_negative_int("total_alerts_triggered", self.total_alerts_triggered)
        if not isinstance(self.alerts_by_dimension, dict):
            raise ValueError("alerts_by_dimension must be a dict")
        for dim, count in self.alerts_by_dimension.items():
            if dim not in ("fluency", "pace", "steadiness", "clarity"):
                raise ValueError(f"Invalid dimension key in alerts_by_dimension: {dim!r}")
            _require_non_negative_int(f"alerts_by_dimension[{dim}]", count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_ms": self.t_ms,
            "duration_ms": self.duration_ms,
            "overall_score_0_100": float(self.overall_score_0_100),
            "pace_score_0_100": float(self.pace_score_0_100),
            "fluency_score_0_100": float(self.fluency_score_0_100),
            "steadiness_score_0_100": float(self.steadiness_score_0_100),
            "clarity_score_0_100": float(self.clarity_score_0_100),
            "total_alerts_triggered": self.total_alerts_triggered,
            "alerts_by_dimension": dict(self.alerts_by_dimension),
        }


@dataclass(frozen=True, slots=True)
class FeedbackEvent:
    """Stage 3 real-time coaching trigger delivered after anti-nag and natural-gap gating."""

    event_id: str
    t_ms: int
    spoken_at_ms: int | None
    dimension: DimensionName
    reason_code: str
    severity: FeedbackSeverity
    cue_text: str
    trigger_metric_name: str
    trigger_metric_value: float
    threshold_value: float
    consecutive_fail_hops: int
    tail_guard_ms: int
    delivered_via_tts: bool

    def __post_init__(self) -> None:
        _require_non_empty_str("event_id", self.event_id)
        _require_non_negative_int("t_ms", self.t_ms)
        if self.spoken_at_ms is not None:
            _require_non_negative_int("spoken_at_ms", self.spoken_at_ms)
            if self.spoken_at_ms < self.t_ms:
                raise ValueError(
                    f"spoken_at_ms ({self.spoken_at_ms}) must be >= t_ms ({self.t_ms})"
                )
        if self.dimension not in ("fluency", "pace", "steadiness", "clarity"):
            raise ValueError(f"Invalid dimension: {self.dimension!r}")
        _require_non_empty_str("reason_code", self.reason_code)
        if self.severity not in ("warning", "critical"):
            raise ValueError(f"Invalid severity: {self.severity!r}")
        _require_non_empty_str("cue_text", self.cue_text)
        _require_non_empty_str("trigger_metric_name", self.trigger_metric_name)
        _require_finite_float("trigger_metric_value", self.trigger_metric_value)
        _require_finite_float("threshold_value", self.threshold_value)
        _require_positive_int("consecutive_fail_hops", self.consecutive_fail_hops)
        _require_non_negative_int("tail_guard_ms", self.tail_guard_ms)
        if not isinstance(self.delivered_via_tts, bool):
            raise ValueError("delivered_via_tts must be bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "t_ms": self.t_ms,
            "spoken_at_ms": self.spoken_at_ms,
            "dimension": self.dimension,
            "reason_code": self.reason_code,
            "severity": self.severity,
            "cue_text": self.cue_text,
            "trigger_metric_name": self.trigger_metric_name,
            "trigger_metric_value": float(self.trigger_metric_value),
            "threshold_value": float(self.threshold_value),
            "consecutive_fail_hops": self.consecutive_fail_hops,
            "tail_guard_ms": self.tail_guard_ms,
            "delivered_via_tts": self.delivered_via_tts,
        }


@dataclass(frozen=True, slots=True)
class AudioFeatureExport:
    """Repo-compatible event record for `outputs/audio_features.json` (`ai/fusion.py`)."""

    t_ms: int
    type: AudioExportEventType
    value: float | int | str
    source: Literal["audio"] = "audio"

    def __post_init__(self) -> None:
        _require_non_negative_int("t_ms", self.t_ms)
        allowed_types = (
            "long_pause",
            "volume_drop",
            "rms_drop",
            "speed_up",
            "slow_pace",
            "filler_word",
            "word_repetition",
            "pitch_instability",
            "low_clarity",
        )
        if self.type not in allowed_types:
            raise ValueError(f"Invalid AudioExportEventType: {self.type!r}")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float, str)):
            raise ValueError(f"value must be int, float, or str, got {self.value!r}")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError(f"value float must be finite, got {self.value!r}")
        if self.source != "audio":
            raise ValueError(f"source must be 'audio', got {self.source!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_ms": self.t_ms,
            "type": self.type,
            "value": self.value,
            "source": self.source,
        }
