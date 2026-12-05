"""Deterministic .wav replay source yielding 32 ms 16 kHz mono AudioFrames."""

from __future__ import annotations

import threading
import time
import wave
from pathlib import Path
from typing import Iterator

from audio.schemas import AudioFrame


class WavReplaySource:
    """Streams a 16 kHz mono 16-bit PCM .wav file through the real-time frame interface."""

    SAMPLE_RATE_HZ = 16000
    CHANNELS = 1
    SAMPLE_WIDTH_BYTES = 2

    def __init__(
        self,
        wav_path: str | Path,
        frame_ms: int = 32,
        realtime: bool = False,
        duration_s: float | None = None,
    ) -> None:
        self.wav_path = Path(wav_path)
        self.frame_ms = int(frame_ms)
        self.realtime = bool(realtime)
        self.duration_s = float(duration_s) if duration_s is not None else None
        self._stop_event = threading.Event()
        self._dropped_frames = 0

        if not self.wav_path.exists():
            raise FileNotFoundError(f"WAV file not found: {self.wav_path}")

        with wave.open(str(self.wav_path), "rb") as wf:
            if wf.getframerate() != self.SAMPLE_RATE_HZ:
                raise ValueError(
                    f"{self.wav_path}: sample rate must be {self.SAMPLE_RATE_HZ} Hz, "
                    f"got {wf.getframerate()} Hz"
                )
            if wf.getnchannels() != self.CHANNELS:
                raise ValueError(
                    f"{self.wav_path}: channels must be {self.CHANNELS} (mono), "
                    f"got {wf.getnchannels()}"
                )
            if wf.getsampwidth() != self.SAMPLE_WIDTH_BYTES:
                raise ValueError(
                    f"{self.wav_path}: sample width must be {self.SAMPLE_WIDTH_BYTES} bytes (int16), "
                    f"got {wf.getsampwidth()}"
                )
            self._raw_pcm = wf.readframes(wf.getnframes())
            self.total_duration_ms = int(round(wf.getnframes() * 1000.0 / self.SAMPLE_RATE_HZ))

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def stop(self) -> None:
        self._stop_event.set()

    def frames(self) -> Iterator[AudioFrame]:
        self._stop_event.clear()
        samples_per_chunk = round(self.SAMPLE_RATE_HZ * self.frame_ms / 1000.0)
        bytes_per_chunk = samples_per_chunk * self.CHANNELS * self.SAMPLE_WIDTH_BYTES
        max_ms = int(round(self.duration_s * 1000.0)) if self.duration_s is not None else None

        offset = 0
        idx = 0
        t_wall_start = time.monotonic()

        while offset < len(self._raw_pcm) and not self._stop_event.is_set():
            t_ms = idx * self.frame_ms
            if max_ms is not None and t_ms >= max_ms:
                break

            if self.realtime:
                target_wall = t_wall_start + (t_ms / 1000.0)
                sleep_s = target_wall - time.monotonic()
                if sleep_s > 0.002:
                    time.sleep(sleep_s)

            chunk = self._raw_pcm[offset : offset + bytes_per_chunk]
            if len(chunk) < bytes_per_chunk:
                chunk = chunk + b"\x00" * (bytes_per_chunk - len(chunk))

            yield AudioFrame(
                frame_index=idx,
                t_ms=t_ms,
                duration_ms=self.frame_ms,
                sample_rate_hz=self.SAMPLE_RATE_HZ,
                channels=self.CHANNELS,
                pcm_s16le=chunk,
                is_gated_tts=False,
            )
            idx += 1
            offset += bytes_per_chunk
