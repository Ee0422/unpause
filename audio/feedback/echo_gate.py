"""Half-duplex microphone echo gate with 400 ms acoustic tail guard."""

from __future__ import annotations

import threading


class HalfDuplexEchoGate:
    """Thread-safe mic gate active during TTS playback plus a 400 ms tail guard."""

    def __init__(self, tail_guard_ms: int = 400) -> None:
        if tail_guard_ms < 0:
            raise ValueError(f"tail_guard_ms must be >= 0, got {tail_guard_ms}")
        self._tail_guard_ms = int(tail_guard_ms)
        self._lock = threading.Lock()
        self._is_speaking = False
        self._mute_until_ms = 0
        self._last_tts_start_ms: int | None = None
        self._last_tts_end_ms: int | None = None

    @property
    def tail_guard_ms(self) -> int:
        return self._tail_guard_ms

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._is_speaking

    @property
    def mute_until_ms(self) -> int:
        with self._lock:
            return self._mute_until_ms

    def reset(self) -> None:
        with self._lock:
            self._is_speaking = False
            self._mute_until_ms = 0
            self._last_tts_start_ms = None
            self._last_tts_end_ms = None

    def on_tts_start(self, now_ms: int) -> None:
        with self._lock:
            self._is_speaking = True
            self._last_tts_start_ms = int(now_ms)

    def on_tts_end(self, now_ms: int) -> None:
        with self._lock:
            self._is_speaking = False
            end_ms = int(now_ms)
            self._last_tts_end_ms = end_ms
            self._mute_until_ms = max(self._mute_until_ms, end_ms + self._tail_guard_ms)

    def is_mic_muted(self, now_ms: int) -> bool:
        with self._lock:
            if self._is_speaking:
                return True
            return int(now_ms) < self._mute_until_ms
