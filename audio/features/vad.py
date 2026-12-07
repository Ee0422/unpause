"""Windows-safe Voice Activity Detection and pause interval extraction (`audio/features/vad.py`).

Uses `silero_vad_v6.onnx` via `onnxruntime` (bundled with `faster-whisper`, no MSVC
compilation required) with a pure-NumPy energy + zero-crossing rate fallback.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from audio.schemas import AudioFrame

VadBackendName = Literal["auto", "silero", "energy"]


@dataclass(frozen=True, slots=True)
class PauseInterval:
    """Completed mid-speech silence interval meeting `min_pause_ms`."""

    start_ms: int
    end_ms: int
    duration_ms: int


@dataclass(frozen=True, slots=True)
class VadFrameResult:
    """Per-frame VAD decision and pause state."""

    t_ms: int
    is_speech: bool
    speech_prob: float
    active_pause_ms: int
    completed_pause: PauseInterval | None = None


class _FrameScorer(Protocol):
    backend_name: str

    def score(self, samples_f32: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class EnergyZcrScorer:
    """Pure-NumPy energy (dBFS) + zero-crossing rate frame scorer."""

    backend_name = "energy"

    def __init__(
        self,
        energy_threshold_dbfs: float = -38.0,
        zcr_min: float = 0.003,
        zcr_max: float = 0.35,
    ) -> None:
        self.energy_threshold_dbfs = float(energy_threshold_dbfs)
        self.zcr_min = float(zcr_min)
        self.zcr_max = float(zcr_max)

    def score(self, samples_f32: np.ndarray) -> float:
        if samples_f32.size < 2:
            return 0.0
        rms = float(np.sqrt(np.mean(samples_f32 * samples_f32)))
        rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))

        # Strict sign-change crossings ignore DC-zero silent padding.
        crossings = float(np.mean((samples_f32[:-1] * samples_f32[1:]) < 0.0))
        if rms_dbfs < self.energy_threshold_dbfs - 8.0:
            return 0.0
        if not (self.zcr_min <= crossings <= self.zcr_max):
            return 0.1

        # Linear ramp centered at energy_threshold_dbfs -> probability 0.50.
        prob = (rms_dbfs - (self.energy_threshold_dbfs - 8.0)) / 16.0
        return float(np.clip(prob, 0.0, 1.0))

    def reset(self) -> None:
        return None


class SileroOnnxScorer:
    """Stateful 32 ms (512-sample @ 16 kHz) Silero VAD v6 ONNX scorer."""

    backend_name = "silero"
    _FRAME_SAMPLES = 512
    _CONTEXT_SAMPLES = 64

    def __init__(self, model_path: str | None = None) -> None:
        import onnxruntime as ort

        if model_path is None:
            from faster_whisper.utils import get_assets_path

            model_path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Silero VAD ONNX model not found at {model_path}")

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 4

        self._session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._CONTEXT_SAMPLES), dtype=np.float32)
        self._state_resets = 0

    @property
    def state_resets(self) -> int:
        return self._state_resets

    def score(self, samples_f32: np.ndarray) -> float:
        x = samples_f32.astype(np.float32, copy=False).reshape(-1)
        if x.size != self._FRAME_SAMPLES:
            if x.size < self._FRAME_SAMPLES:
                x = np.pad(x, (0, self._FRAME_SAMPLES - x.size))
            else:
                x = x[: self._FRAME_SAMPLES]
        x_2d = x.reshape(1, self._FRAME_SAMPLES)
        inp = np.concatenate([self._context, x_2d], axis=1)
        out, self._h, self._c = self._session.run(
            None,
            {"input": inp, "h": self._h, "c": self._c},
        )
        raw_prob = float(np.asarray(out).ravel()[0])
        if (
            not math.isfinite(raw_prob)
            or not np.all(np.isfinite(self._h))
            or not np.all(np.isfinite(self._c))
        ):
            self.reset()
            self._state_resets += 1
            return 0.0
        self._context = x_2d[:, -self._CONTEXT_SAMPLES :].copy()
        return float(np.clip(raw_prob, 0.0, 1.0))

    def reset(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._context.fill(0.0)


def _create_scorer(backend: VadBackendName, energy_threshold_dbfs: float) -> _FrameScorer:
    if backend == "energy":
        return EnergyZcrScorer(energy_threshold_dbfs=energy_threshold_dbfs)
    if backend == "silero":
        return SileroOnnxScorer()
    if backend == "auto":
        try:
            return SileroOnnxScorer()
        except Exception:
            return EnergyZcrScorer(energy_threshold_dbfs=energy_threshold_dbfs)
    raise ValueError(f"Unsupported VAD backend: {backend!r}")


class VoiceActivityDetector:
    """Hysteresis VAD state machine emitting voicing flags and >= 1,200 ms pauses."""

    def __init__(
        self,
        backend: VadBackendName = "auto",
        speech_threshold: float = 0.50,
        silence_threshold: float = 0.42,
        min_speech_frames: int = 2,
        hangover_frames: int = 2,
        min_pause_ms: int = 1200,
        energy_threshold_dbfs: float = -38.0,
        silero_energy_floor_dbfs: float = -50.0,
    ) -> None:
        self.speech_threshold = float(speech_threshold)
        self.silence_threshold = float(silence_threshold)
        self.min_speech_frames = max(1, int(min_speech_frames))
        self.hangover_frames = max(1, int(hangover_frames))
        self.min_pause_ms = max(0, int(min_pause_ms))
        self.silero_energy_floor_dbfs = float(silero_energy_floor_dbfs)
        self._scorer = _create_scorer(backend=backend, energy_threshold_dbfs=energy_threshold_dbfs)
        self.reset()

    @property
    def backend_name(self) -> str:
        return self._scorer.backend_name

    @property
    def pauses(self) -> tuple[PauseInterval, ...]:
        return tuple(self._completed_pauses)

    @property
    def state_resets(self) -> int:
        return self._periodic_state_resets + int(getattr(self._scorer, "state_resets", 0))

    def reset(self) -> None:
        self._scorer.reset()
        self._has_seen_speech = False
        self._in_speech = False
        self._speech_cand_count = 0
        self._speech_cand_start_ms: int | None = None
        self._silence_cand_count = 0
        self._silence_cand_start_ms: int | None = None
        self._silence_start_ms: int | None = None
        self._completed_pauses: list[PauseInterval] = []
        self._consecutive_non_speech_frames = 0
        self._periodic_state_resets = 0

    def reset_turn_pause_state(self) -> None:
        """Reset live turn silence/speech state while keeping completed session pauses for debriefs."""
        self._scorer.reset()
        self._has_seen_speech = False
        self._in_speech = False
        self._speech_cand_count = 0
        self._speech_cand_start_ms = None
        self._silence_cand_count = 0
        self._silence_cand_start_ms = None
        self._silence_start_ms = None
        self._consecutive_non_speech_frames = 0

    def process_frame(self, frame: AudioFrame) -> VadFrameResult:
        if frame.is_gated_tts:
            self._scorer.reset()
            self._speech_cand_count = 0
            self._speech_cand_start_ms = None
            self._silence_cand_count = 0
            self._silence_cand_start_ms = None
            self._silence_start_ms = None
            self._in_speech = False
            self._consecutive_non_speech_frames = 0
            return VadFrameResult(
                t_ms=frame.t_ms,
                is_speech=False,
                speech_prob=0.0,
                active_pause_ms=0,
                completed_pause=None,
            )

        samples = np.frombuffer(frame.pcm_s16le, dtype=np.int16).astype(np.float32) / 32768.0
        prob = self._scorer.score(samples)
        if self._scorer.backend_name == "silero" and samples.size > 0:
            rms = float(np.sqrt(np.mean(samples * samples)))
            rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))
            if rms_dbfs < self.silero_energy_floor_dbfs:
                prob = min(prob, 0.20)
        completed_pause: PauseInterval | None = None

        if not self._in_speech:
            if prob >= self.speech_threshold:
                if self._speech_cand_count == 0:
                    self._speech_cand_start_ms = frame.t_ms
                self._speech_cand_count += 1
                if self._speech_cand_count >= self.min_speech_frames:
                    assert self._speech_cand_start_ms is not None
                    if self._has_seen_speech and self._silence_start_ms is not None:
                        dur = self._speech_cand_start_ms - self._silence_start_ms
                        if dur >= self.min_pause_ms:
                            completed_pause = PauseInterval(
                                start_ms=self._silence_start_ms,
                                end_ms=self._speech_cand_start_ms,
                                duration_ms=dur,
                            )
                            self._completed_pauses.append(completed_pause)
                    self._in_speech = True
                    self._has_seen_speech = True
                    self._silence_start_ms = None
                    self._speech_cand_count = 0
                    self._speech_cand_start_ms = None
                    self._silence_cand_count = 0
                    self._silence_cand_start_ms = None
            else:
                self._speech_cand_count = 0
                self._speech_cand_start_ms = None
        else:
            if prob < self.silence_threshold:
                if self._silence_cand_count == 0:
                    self._silence_cand_start_ms = frame.t_ms
                self._silence_cand_count += 1
                if self._silence_cand_count >= self.hangover_frames:
                    assert self._silence_cand_start_ms is not None
                    self._in_speech = False
                    self._silence_start_ms = self._silence_cand_start_ms
                    self._silence_cand_count = 0
                    self._silence_cand_start_ms = None
                    self._speech_cand_count = 0
                    self._speech_cand_start_ms = None
            else:
                self._silence_cand_count = 0
                self._silence_cand_start_ms = None

        if not self._in_speech:
            self._consecutive_non_speech_frames += 1
        else:
            self._consecutive_non_speech_frames = 0

        if not self._in_speech and self._consecutive_non_speech_frames >= 312:
            self._scorer.reset()
            self._consecutive_non_speech_frames = 0
            self._periodic_state_resets += 1

        active_pause_ms = 0
        if self._has_seen_speech and not self._in_speech and self._silence_start_ms is not None:
            active_pause_ms = max(0, (frame.t_ms + frame.duration_ms) - self._silence_start_ms)

        return VadFrameResult(
            t_ms=frame.t_ms,
            is_speech=self._in_speech,
            speech_prob=prob,
            active_pause_ms=active_pause_ms,
            completed_pause=completed_pause,
        )
