"""Half-duplex microphone echo gate with 400 ms acoustic tail guard."""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


class HalfDuplexEchoGate:
    """Thread-safe mic gate active during TTS playback plus a 400 ms tail guard."""

    def __init__(self, tail_guard_ms: int = 400, max_mute_ms: int = 12000) -> None:
        if tail_guard_ms < 0:
            raise ValueError(f"tail_guard_ms must be >= 0, got {tail_guard_ms}")
        if max_mute_ms <= 0:
            raise ValueError(f"max_mute_ms must be > 0, got {max_mute_ms}")
        self._tail_guard_ms = int(tail_guard_ms)
        self._max_mute_ms = int(max_mute_ms)
        self._lock = threading.Lock()
        self._is_speaking = False
        self._mute_until_ms = 0
        self._last_tts_start_ms: int | None = None
        self._last_tts_end_ms: int | None = None
        self._tts_start_wall: float | None = None
        self._watchdog_recoveries = 0

    @property
    def tail_guard_ms(self) -> int:
        return self._tail_guard_ms

    @property
    def max_mute_ms(self) -> int:
        return self._max_mute_ms

    @property
    def watchdog_recoveries(self) -> int:
        with self._lock:
            return self._watchdog_recoveries

    def reset(self) -> None:
        with self._lock:
            self._is_speaking = False
            self._mute_until_ms = 0
            self._last_tts_start_ms = None
            self._last_tts_end_ms = None
            self._tts_start_wall = None
            self._watchdog_recoveries = 0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._is_speaking

    @property
    def mute_until_ms(self) -> int:
        with self._lock:
            return self._mute_until_ms

    def on_tts_start(self, now_ms: int) -> None:
        with self._lock:
            self._is_speaking = True
            self._last_tts_start_ms = int(now_ms)
            self._tts_start_wall = time.monotonic()

    def on_tts_end(self, now_ms: int) -> None:
        with self._lock:
            self._is_speaking = False
            self._tts_start_wall = None
            end_ms = max(self._last_tts_start_ms or 0, int(now_ms))
            self._last_tts_end_ms = end_ms
            self._mute_until_ms = max(self._mute_until_ms, end_ms + self._tail_guard_ms)

    def is_mic_muted(self, now_ms: int) -> bool:
        with self._lock:
            if self._is_speaking:
                stream_elapsed_exceeded = (
                    self._last_tts_start_ms is not None
                    and (int(now_ms) - self._last_tts_start_ms) >= self._max_mute_ms
                )
                wall_elapsed_exceeded = (
                    self._tts_start_wall is not None
                    and ((time.monotonic() - self._tts_start_wall) * 1000.0) >= self._max_mute_ms
                )
                if stream_elapsed_exceeded or wall_elapsed_exceeded:
                    self._is_speaking = False
                    self._tts_start_wall = None
                    self._mute_until_ms = 0
                    self._watchdog_recoveries += 1
                    logger.warning(
                        "HalfDuplexEchoGate watchdog forced unmute after %d ms (recovery #%d)",
                        self._max_mute_ms,
                        self._watchdog_recoveries,
                    )
                    return False
                return True
            return int(now_ms) < self._mute_until_ms
