"""Stage 1A pure-NumPy acoustic DSP: RMS dBFS, drops, and YIN F0 semitones."""

from __future__ import annotations

import math
import time
from collections import deque
from statistics import median

import numpy as np

from audio.features.vad import PauseInterval, VoiceActivityDetector
from audio.schemas import AcousticFeatures, AudioFrame


def pcm_s16le_to_f32(pcm_s16le: bytes) -> np.ndarray:
    """Convert mono signed 16-bit PCM bytes to normalized float32 in [-1.0, 1.0]."""
    return np.frombuffer(pcm_s16le, dtype=np.int16).astype(np.float32) / 32768.0


def compute_rms_dbfs(samples_f32: np.ndarray) -> float:
    """Compute frame RMS loudness in dBFS clipped to [-120.0, 0.0]."""
    if samples_f32.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(samples_f32.astype(np.float64) ** 2)))
    db = 20.0 * math.log10(max(rms, 1e-6))
    return float(max(-120.0, min(0.0, db)))


def estimate_f0_yin(
    window_1024: np.ndarray,
    sample_rate_hz: int = 16000,
    fmin_hz: float = 75.0,
    fmax_hz: float = 400.0,
    min_periodicity: float = 0.60,
) -> tuple[float | None, float]:
    """Estimate fundamental frequency (Hz) and periodicity using FFT-accelerated YIN."""
    n = int(window_1024.size)
    w = n // 2
    if w < 128:
        return None, 0.0

    x = window_1024.astype(np.float64)
    x = x - float(np.mean(x))
    energy_total = float(np.dot(x, x))
    if energy_total <= 1e-9:
        return None, 0.0

    tau_min = max(1, int(sample_rate_hz / fmax_hz))
    tau_max = min(n - w - 1, int(sample_rate_hz / fmin_hz))
    if tau_max <= tau_min + 2:
        return None, 0.0

    fft_size = 1 << (n * 2 - 1).bit_length()
    fft_x = np.fft.rfft(x, n=fft_size)
    fft_w = np.fft.rfft(x[:w], n=fft_size)
    r = np.fft.irfft(fft_x * np.conj(fft_w), n=fft_size)[: tau_max + 1]

    cs = np.cumsum(x * x)
    taus = np.arange(1, tau_max + 1)
    e0 = cs[w - 1]
    e_tau = cs[w - 1 + taus] - cs[taus - 1]

    d = np.zeros(tau_max + 1, dtype=np.float64)
    d[1:] = np.maximum(0.0, e0 + e_tau - 2.0 * r[1 : tau_max + 1])

    cum_d = np.cumsum(d[1:])
    cmnd = np.ones(tau_max + 1, dtype=np.float64)
    valid = cum_d > 1e-12
    cmnd[1:] = np.where(valid, d[1:] * taus / np.maximum(cum_d, 1e-12), 1.0)

    cmnd_threshold = 1.0 - float(min_periodicity)
    tau_best: int | None = None
    for tau in range(tau_min, tau_max + 1):
        if cmnd[tau] < cmnd_threshold:
            while tau + 1 <= tau_max and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            tau_best = tau
            break

    if tau_best is None:
        rel_idx = int(np.argmin(cmnd[tau_min : tau_max + 1]))
        tau_best = tau_min + rel_idx
        if cmnd[tau_best] >= cmnd_threshold:
            return None, float(max(0.0, min(1.0, 1.0 - cmnd[tau_best])))

    periodicity = float(max(0.0, min(1.0, 1.0 - cmnd[tau_best])))

    tau_refined = float(tau_best)
    if tau_min < tau_best < tau_max:
        y_prev = cmnd[tau_best - 1]
        y_curr = cmnd[tau_best]
        y_next = cmnd[tau_best + 1]
        denom = y_prev - 2.0 * y_curr + y_next
        if abs(denom) > 1e-12:
            shift = 0.5 * (y_prev - y_next) / denom
            tau_refined += float(max(-0.5, min(0.5, shift)))

    f0_hz = float(sample_rate_hz / tau_refined)
    if f0_hz < fmin_hz or f0_hz > fmax_hz:
        return None, periodicity
    return f0_hz, periodicity


class AcousticFeatureExtractor:
    """Real-time Stage 1A DSP extractor emitting `AcousticFeatures` per 32 ms frame."""

    def __init__(
        self,
        window_ms: int = 10000,
        vad: VoiceActivityDetector | None = None,
        fmin_hz: float = 75.0,
        fmax_hz: float = 400.0,
        min_periodicity: float = 0.60,
        drop_min_frames: int = 10,
    ) -> None:
        self.window_ms = int(window_ms)
        self.vad = vad if vad is not None else VoiceActivityDetector(backend="auto")
        self.fmin_hz = float(fmin_hz)
        self.fmax_hz = float(fmax_hz)
        self.min_periodicity = float(min_periodicity)
        self.drop_min_frames = max(2, int(drop_min_frames))
        self._prev_samples: np.ndarray | None = None
        self._f0_median_buf: deque[float] = deque(maxlen=3)
        self._frame_history: deque[tuple[int, bool, float]] = deque()
        self._f0_history: deque[tuple[int, float]] = deque()
        self._compute_times_ms: list[float] = []
        self._last_compute_ms = 0.0
        self._last_f0_hz: float | None = None

    @property
    def pauses(self) -> tuple[PauseInterval, ...]:
        return self.vad.pauses

    @property
    def last_compute_ms(self) -> float:
        return self._last_compute_ms

    @property
    def compute_times_ms(self) -> list[float]:
        return self._compute_times_ms

    @property
    def last_f0_hz(self) -> float | None:
        return self._last_f0_hz

    def reset(self) -> None:
        self.vad.reset()
        self._prev_samples = None
        self._f0_median_buf.clear()
        self._frame_history.clear()
        self._f0_history.clear()
        self._compute_times_ms.clear()
        self._last_compute_ms = 0.0
        self._last_f0_hz = None

    def _compute_rms_drop_db(self) -> tuple[float, float]:
        voiced_vals = [rms for _, is_sp, rms in self._frame_history if is_sp]
        if not voiced_vals:
            return 0.0, 0.0
        voiced_arr = np.asarray(voiced_vals, dtype=np.float64)
        rms_std = float(np.std(voiced_arr))
        if voiced_arr.size < self.drop_min_frames:
            return rms_std, 0.0

        med_rms = float(np.median(voiced_arr))
        min_subspan_mean = med_rms
        run: list[float] = []

        def _flush_run(items: list[float], current_min: float) -> float:
            if len(items) < self.drop_min_frames:
                return current_min
            arr = np.asarray(items, dtype=np.float64)
            csum = np.concatenate(([0.0], np.cumsum(arr)))
            means = (csum[self.drop_min_frames :] - csum[: -self.drop_min_frames]) / float(
                self.drop_min_frames
            )
            return min(current_min, float(np.min(means)))

        for _, is_sp, rms in self._frame_history:
            if is_sp:
                run.append(rms)
            else:
                min_subspan_mean = _flush_run(run, min_subspan_mean)
                run.clear()
        min_subspan_mean = _flush_run(run, min_subspan_mean)

        drop_db = float(max(0.0, min(120.0, med_rms - min_subspan_mean)))
        return rms_std, drop_db

    def process_frame(self, frame: AudioFrame) -> AcousticFeatures:
        t_start = time.perf_counter()

        samples = pcm_s16le_to_f32(frame.pcm_s16le)
        vad_res = self.vad.process_frame(frame)

        if frame.is_gated_tts:
            self._prev_samples = None
            self._f0_median_buf.clear()
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            self._last_compute_ms = elapsed_ms
            self._compute_times_ms.append(elapsed_ms)
            return AcousticFeatures(
                t_ms=frame.t_ms,
                window_ms=self.window_ms,
                is_speech=False,
                speech_prob=0.0,
                rms_dbfs=-120.0,
                rms_std_dbfs=0.0,
                rms_drop_db=0.0,
                pitch_semitones=None,
                pitch_std_semitones=0.0,
                pitch_range_p90_p10_semitones=0.0,
                active_pause_ms=0,
                voiced_ratio=0.0,
                voiced_frame_count=0,
            )

        rms_dbfs = compute_rms_dbfs(samples)

        cutoff_ms = frame.t_ms - self.window_ms
        self._frame_history.append((frame.t_ms, vad_res.is_speech, rms_dbfs))
        while self._frame_history and self._frame_history[0][0] < cutoff_ms:
            self._frame_history.popleft()

        while self._f0_history and self._f0_history[0][0] < cutoff_ms:
            self._f0_history.popleft()

        raw_f0_hz: float | None = None
        if vad_res.is_speech and self._prev_samples is not None:
            win_1024 = np.concatenate((self._prev_samples, samples))
            raw_f0_hz, _ = estimate_f0_yin(
                win_1024,
                sample_rate_hz=frame.sample_rate_hz,
                fmin_hz=self.fmin_hz,
                fmax_hz=self.fmax_hz,
                min_periodicity=self.min_periodicity,
            )
        self._prev_samples = samples

        if raw_f0_hz is not None:
            self._f0_median_buf.append(raw_f0_hz)
            filtered_f0 = float(median(self._f0_median_buf))
            self._last_f0_hz = filtered_f0
            self._f0_history.append((frame.t_ms, filtered_f0))
        else:
            self._last_f0_hz = None

        pitch_semitones: float | None = None
        pitch_std_semitones = 0.0
        pitch_range_semitones = 0.0
        if self._f0_history:
            f0_vals = np.asarray([val for _, val in self._f0_history], dtype=np.float64)
            med_f0 = float(np.median(f0_vals))
            if med_f0 > 0.0:
                semitones_arr = 12.0 * np.log2(f0_vals / med_f0)
                if raw_f0_hz is not None:
                    pitch_semitones = float(
                        np.clip(12.0 * math.log2(self._f0_history[-1][1] / med_f0), -36.0, 36.0)
                    )
                if semitones_arr.size >= 2:
                    pitch_std_semitones = float(np.clip(np.std(semitones_arr), 0.0, 36.0))
                    p90, p10 = np.percentile(semitones_arr, [90, 10])
                    pitch_range_semitones = float(np.clip(p90 - p10, 0.0, 48.0))

        rms_std_dbfs, rms_drop_db = self._compute_rms_drop_db()
        total_frames = len(self._frame_history)
        voiced_frame_count = sum(1 for _, is_sp, _ in self._frame_history if is_sp)
        voiced_ratio = float(voiced_frame_count / total_frames) if total_frames > 0 else 0.0

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self._last_compute_ms = elapsed_ms
        self._compute_times_ms.append(elapsed_ms)

        return AcousticFeatures(
            t_ms=frame.t_ms,
            window_ms=self.window_ms,
            is_speech=vad_res.is_speech,
            speech_prob=vad_res.speech_prob,
            rms_dbfs=rms_dbfs,
            rms_std_dbfs=float(np.clip(rms_std_dbfs, 0.0, 120.0)),
            rms_drop_db=rms_drop_db,
            pitch_semitones=pitch_semitones,
            pitch_std_semitones=pitch_std_semitones,
            pitch_range_p90_p10_semitones=pitch_range_semitones,
            active_pause_ms=vad_res.active_pause_ms,
            voiced_ratio=voiced_ratio,
            voiced_frame_count=voiced_frame_count,
        )
