"""Thread-safe live microphone capture (`sounddevice.InputStream` -> bounded queue)."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Iterator, Protocol

import numpy as np

from audio.schemas import AudioFrame

logger = logging.getLogger(__name__)


class AudioSource(Protocol):
    """Unified source interface shared by live mic and .wav replay."""

    @property
    def dropped_frames(self) -> int: ...

    def frames(self) -> Iterator[AudioFrame]: ...

    def stop(self) -> None: ...


def list_input_devices() -> list[dict[str, Any]]:
    """Return available audio input devices reported by `sounddevice`."""
    import sounddevice as sd

    devices = sd.query_devices()
    result: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) > 0:
            result.append(
                {
                    "index": idx,
                    "name": str(dev["name"]),
                    "max_input_channels": int(dev["max_input_channels"]),
                    "default_samplerate": float(dev["default_samplerate"]),
                }
            )
    return result


class LiveMicSource:
    """Real-time 16 kHz mono int16 PCM source backed by `sounddevice.InputStream`.

    The audio callback ONLY copies PCM bytes into a bounded queue so DSP, VAD,
    and Whisper inference never execute on the PortAudio callback thread.
    """

    def __init__(
        self,
        device: int | None = None,
        sample_rate_hz: int = 16000,
        frame_ms: int = 32,
        queue_maxsize: int = 256,
        duration_s: float | None = None,
    ) -> None:
        if sample_rate_hz != 16000:
            raise ValueError(f"sample_rate_hz must be 16000, got {sample_rate_hz}")
        self.device = device
        self.sample_rate_hz = int(sample_rate_hz)
        self.frame_ms = int(frame_ms)
        self.blocksize = round(self.sample_rate_hz * self.frame_ms / 1000.0)
        self.expected_bytes = self.blocksize * 2
        self.duration_s = float(duration_s) if duration_s is not None else None

        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=max(16, int(queue_maxsize)))
        self._stop_event = threading.Event()
        self._dropped_frames = 0
        self._last_logged_drop = 0
        self._status_warnings = 0
        self._last_status_msg: str | None = None
        self._starvation_events = 0

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    @property
    def status_warnings(self) -> int:
        return self._status_warnings

    @property
    def starvation_events(self) -> int:
        return self._starvation_events

    def stop(self) -> None:
        self._stop_event.set()

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        # Strict real-time callback: copy bytes and enqueue without blocking or DSP.
        if status:
            self._status_warnings += 1
            self._last_status_msg = str(status)
        raw = bytes(indata[:, 0].astype(np.int16, copy=False).tobytes())
        try:
            self._queue.put_nowait(raw)
        except queue.Full:
            self._dropped_frames += 1

    def frames(self) -> Iterator[AudioFrame]:
        import sounddevice as sd

        self._stop_event.clear()
        self._dropped_frames = 0
        self._last_logged_drop = 0
        self._status_warnings = 0
        self._last_status_msg = None
        self._starvation_events = 0
        logged_status_warnings = 0
        t_start = time.monotonic()
        last_frame_wall = t_start
        last_starvation_log_wall = 0.0
        frame_idx = 0

        stream = sd.InputStream(
            samplerate=self.sample_rate_hz,
            channels=1,
            dtype="int16",
            blocksize=self.blocksize,
            device=self.device,
            callback=self._callback,
        )
        try:
            with stream:
                while not self._stop_event.is_set():
                    if self.duration_s is not None and (time.monotonic() - t_start) >= self.duration_s:
                        self._stop_event.set()
                        break

                    if self._dropped_frames > self._last_logged_drop:
                        logger.warning(
                            "LiveMicSource dropped %d audio frame(s) due to downstream backpressure",
                            self._dropped_frames - self._last_logged_drop,
                        )
                        self._last_logged_drop = self._dropped_frames

                    if self._status_warnings > logged_status_warnings:
                        logger.warning(
                            "LiveMicSource sounddevice stream status warning (#%d): %s",
                            self._status_warnings,
                            self._last_status_msg,
                        )
                        logged_status_warnings = self._status_warnings

                    try:
                        chunk = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        now_wall = time.monotonic()
                        silence_wall = now_wall - last_frame_wall
                        if silence_wall >= 2.0 and (now_wall - last_starvation_log_wall) >= 2.0:
                            self._starvation_events += 1
                            last_starvation_log_wall = now_wall
                            logger.warning(
                                "LiveMicSource input queue starved for %.1fs (event #%d)",
                                silence_wall,
                                self._starvation_events,
                            )
                        continue

                    last_frame_wall = time.monotonic()

                    if len(chunk) < self.expected_bytes:
                        chunk = chunk + b"\x00" * (self.expected_bytes - len(chunk))
                    elif len(chunk) > self.expected_bytes:
                        chunk = chunk[: self.expected_bytes]

                    yield AudioFrame(
                        frame_index=frame_idx,
                        t_ms=frame_idx * self.frame_ms,
                        duration_ms=self.frame_ms,
                        sample_rate_hz=self.sample_rate_hz,
                        channels=1,
                        pcm_s16le=chunk,
                        is_gated_tts=False,
                    )
                    frame_idx += 1
        finally:
            self._stop_event.set()
