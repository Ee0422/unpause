"""Swappable offline TTS backends for real-time coaching (`audio/feedback/tts.py`)."""

from __future__ import annotations

import importlib.util
import logging
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Protocol

from audio.feedback.echo_gate import HalfDuplexEchoGate

logger = logging.getLogger(__name__)


class TTSBackend(Protocol):
    """Protocol implemented by all offline/mock TTS backends."""

    @property
    def is_speaking(self) -> bool: ...

    def speak(self, text: str, now_ms: int) -> tuple[int, int]: ...

    def stop(self) -> None: ...


class MockTTSBackend:
    """Deterministic zero-audio TTS backend for unit tests and offline eval."""

    def __init__(
        self,
        echo_gate: HalfDuplexEchoGate | None = None,
        ms_per_word: int = 260,
        min_duration_ms: int = 600,
    ) -> None:
        self.echo_gate = echo_gate
        self.ms_per_word = int(ms_per_word)
        self.min_duration_ms = int(min_duration_ms)
        self.spoken_cues: list[tuple[int, int, str]] = []
        self._is_speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def speak(self, text: str, now_ms: int) -> tuple[int, int]:
        word_count = max(1, len(text.split()))
        dur_ms = max(self.min_duration_ms, word_count * self.ms_per_word)
        start_ms = int(now_ms)
        end_ms = start_ms + dur_ms
        self._is_speaking = True
        if self.echo_gate is not None:
            self.echo_gate.on_tts_start(start_ms)
        self.spoken_cues.append((start_ms, end_ms, text))
        self._is_speaking = False
        if self.echo_gate is not None:
            self.echo_gate.on_tts_end(end_ms)
        return start_ms, end_ms

    def stop(self) -> None:
        self._is_speaking = False


class WindowsSapiTTSBackend:
    """Zero-download offline Windows local TTS using built-in SAPI5 on a worker thread."""

    def __init__(
        self,
        echo_gate: HalfDuplexEchoGate | None = None,
        rate: int = 1,
        voice: str | None = None,
        clock_ms_fn: Callable[[], int] | None = None,
        subprocess_timeout_s: float = 10.0,
    ) -> None:
        self.echo_gate = echo_gate
        self.rate = max(-10, min(10, int(rate)))
        self.voice = voice
        self._clock_ms_fn = clock_ms_fn or (lambda: int(time.monotonic() * 1000.0))
        self.subprocess_timeout_s = max(1.0, float(subprocess_timeout_s))
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[str] | None = None
        self._is_speaking = False
        self._tts_errors = 0
        self._tts_timeouts = 0
        self._worker = threading.Thread(target=self._run_worker, daemon=True, name="unpause-sapi-tts")
        self._worker.start()

    @property
    def tts_errors(self) -> int:
        return self._tts_errors

    @property
    def tts_timeouts(self) -> int:
        return self._tts_timeouts

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def _run_worker(self) -> None:
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = [int]$env:UNPAUSE_TTS_RATE; "
            "if ($env:UNPAUSE_TTS_VOICE) { $s.SelectVoice($env:UNPAUSE_TTS_VOICE) }; "
            "$s.Speak($env:UNPAUSE_TTS_TEXT)"
        )
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                break

            start_ms = self._clock_ms_fn()
            proc: subprocess.Popen[str] | None = None
            try:
                self._is_speaking = True
                if self.echo_gate is not None:
                    self.echo_gate.on_tts_start(start_ms)

                env = dict(os.environ)
                env["UNPAUSE_TTS_TEXT"] = text
                env["UNPAUSE_TTS_RATE"] = str(self.rate)
                if self.voice:
                    env["UNPAUSE_TTS_VOICE"] = self.voice
                else:
                    env.pop("UNPAUSE_TTS_VOICE", None)

                proc = subprocess.Popen(
                    ["powershell", "-NoProfile", "-Command", ps_script],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                with self._proc_lock:
                    self._active_proc = proc
                proc.wait(timeout=self.subprocess_timeout_s)
            except subprocess.TimeoutExpired:
                self._tts_timeouts += 1
                self._tts_errors += 1
                logger.warning("WindowsSapiTTSBackend timed out after %.1fs; killing worker", self.subprocess_timeout_s)
                if proc is not None and proc.poll() is None:
                    proc.kill()
            except Exception as exc:
                self._tts_errors += 1
                logger.warning("WindowsSapiTTSBackend error: %s", exc)
                if proc is not None and proc.poll() is None:
                    proc.kill()
            finally:
                with self._proc_lock:
                    self._active_proc = None
                end_ms = max(start_ms, self._clock_ms_fn())
                self._is_speaking = False
                if self.echo_gate is not None:
                    self.echo_gate.on_tts_end(end_ms)
                self._queue.task_done()

    def speak(self, text: str, now_ms: int) -> tuple[int, int]:
        """Enqueue a coaching cue on the non-blocking SAPI5 worker thread."""
        est_dur = max(700, max(1, len(text.split())) * 280)
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            # Drop stale queued utterance so latest feedback wins without blocking capture.
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(text)
            except queue.Full:
                pass
        return int(now_ms), int(now_ms) + est_dur

    def stop(self) -> None:
        self._stop_event.set()
        with self._proc_lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                self._active_proc.terminate()
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout=2.0)


class PiperTTSBackend:
    """Swappable hook for local `piper-tts` ONNX Runtime synthesis when available."""

    def __init__(
        self,
        model_path: str | Path,
        echo_gate: HalfDuplexEchoGate | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.echo_gate = echo_gate
        self._is_speaking = False
        if importlib.util.find_spec("piper") is None:
            raise RuntimeError(
                "piper-tts is not installed. Install `piper-tts` or use WindowsSapiTTSBackend."
            )
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Piper voice model not found at {self.model_path}. "
                "Download an en_US *.onnx voice model or use WindowsSapiTTSBackend."
            )

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def speak(self, text: str, now_ms: int) -> tuple[int, int]:
        from piper.voice import PiperVoice  # type: ignore[import-not-found]
        import numpy as np
        import sounddevice as sd

        voice = PiperVoice.load(str(self.model_path))
        chunks = [np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16) for chunk in voice.synthesize(text)]
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        sr = int(voice.config.sample_rate)
        dur_ms = int(round(audio.size * 1000.0 / max(sr, 1)))
        start_ms = int(now_ms)
        end_ms = start_ms + max(dur_ms, 200)

        self._is_speaking = True
        if self.echo_gate is not None:
            self.echo_gate.on_tts_start(start_ms)
        try:
            if audio.size > 0:
                sd.play(audio, samplerate=sr, blocking=True)
        finally:
            self._is_speaking = False
            if self.echo_gate is not None:
                self.echo_gate.on_tts_end(end_ms)
        return start_ms, end_ms

    def stop(self) -> None:
        self._is_speaking = False
