"""Swappable offline TTS backends for real-time coaching (`audio/feedback/tts.py`)."""

from __future__ import annotations

import importlib.util
import io
import logging
import os
import queue
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Protocol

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


class KokoroTTSBackend:
    """TTSBackend wrapping `video_bridge.tts_engine.KokoroTTSEngine` with SAPI5 fallback."""

    def __init__(
        self,
        echo_gate: HalfDuplexEchoGate | None = None,
        voice_id: str = "claire",
        speed: float = 1.02,
        clock_ms_fn: Callable[[], int] | None = None,
        fallback_to_sapi: bool = True,
        engine: Any | None = None,
        playback_fn: Callable[[bytes], None] | None = None,
    ) -> None:
        self.echo_gate = echo_gate
        self.voice_id = str(voice_id or "claire")
        self.speed = float(speed)
        self._clock_ms_fn = clock_ms_fn or (lambda: int(time.monotonic() * 1000.0))
        self.fallback_to_sapi = bool(fallback_to_sapi)
        self._engine = engine
        self._playback_fn = playback_fn
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._fallback_lock = threading.Lock()
        self._sapi_fallback: WindowsSapiTTSBackend | None = None
        self._is_speaking = False
        self._tts_errors = 0
        self._last_error: str | None = None
        self._worker = threading.Thread(target=self._run_worker, daemon=True, name="unpause-kokoro-tts")
        self._worker.start()

    @property
    def is_speaking(self) -> bool:
        sapi = self._sapi_fallback
        return self._is_speaking or (sapi is not None and sapi.is_speaking)

    @property
    def tts_errors(self) -> int:
        return self._tts_errors

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _resolve_engine(self) -> Any | None:
        if self._engine is not None:
            return self._engine
        try:
            from video_bridge.tts_engine import get_tts_engine
        except ImportError:
            try:
                from tts_engine import get_tts_engine  # type: ignore[import-not-found]
            except Exception as exc:
                self._last_error = str(exc)
                return None
        try:
            self._engine = get_tts_engine()
            return self._engine
        except Exception as exc:
            self._last_error = str(exc)
            return None

    @staticmethod
    def _play_wav_bytes(wav_bytes: bytes) -> None:
        try:
            import numpy as np
            import sounddevice as sd

            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            if channels > 1:
                pcm = pcm.reshape(-1, channels)
            if pcm.size > 0:
                sd.play(pcm, samplerate=sr, blocking=True)
            return
        except Exception:
            if os.name == "nt":
                import winsound

                winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
                return
            raise

    def _get_sapi_fallback(self) -> WindowsSapiTTSBackend:
        with self._fallback_lock:
            if self._sapi_fallback is None:
                self._sapi_fallback = WindowsSapiTTSBackend(
                    echo_gate=self.echo_gate,
                    clock_ms_fn=self._clock_ms_fn,
                )
            return self._sapi_fallback

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                self._queue.task_done()
                break

            clean_text = " ".join(text.replace("\r", " ").replace("\n", " ").split())
            if not clean_text:
                self._queue.task_done()
                continue

            start_ms = self._clock_ms_fn()
            tts_started = False
            try:
                engine = self._resolve_engine()
                wav_bytes = (
                    engine.synthesize_wav(clean_text, voice_id=self.voice_id, speed=self.speed)
                    if engine is not None
                    else None
                )
                if wav_bytes:
                    start_ms = self._clock_ms_fn()
                    self._is_speaking = True
                    tts_started = True
                    if self.echo_gate is not None:
                        self.echo_gate.on_tts_start(start_ms)
                    if self._playback_fn is not None:
                        self._playback_fn(wav_bytes)
                    else:
                        self._play_wav_bytes(wav_bytes)
                    self._last_error = None
                elif self.fallback_to_sapi and not self._stop_event.is_set():
                    self._get_sapi_fallback().speak(clean_text, start_ms)
            except Exception as exc:
                self._tts_errors += 1
                self._last_error = str(exc)
                logger.warning("KokoroTTSBackend playback error: %s", exc)
            finally:
                self._is_speaking = False
                if tts_started and self.echo_gate is not None:
                    end_ms = max(start_ms, self._clock_ms_fn())
                    self.echo_gate.on_tts_end(end_ms)
                self._queue.task_done()

    def speak(self, text: str, now_ms: int) -> tuple[int, int]:
        """Enqueue a coaching cue on the non-blocking Kokoro worker thread."""
        est_dur = max(700, max(1, len(text.split())) * 280)
        try:
            self._queue.put_nowait(text)
        except queue.Full:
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
            self._worker.join(timeout=3.0)
        with self._fallback_lock:
            sapi = self._sapi_fallback
            self._sapi_fallback = None
        if sapi is not None:
            sapi.stop()


class WindowsSapiTTSBackend:
    """Zero-download offline Windows local TTS using a persistent SAPI5 PowerShell worker."""

    MAX_DISPATCH_HISTORY = 32

    def __init__(
        self,
        echo_gate: HalfDuplexEchoGate | None = None,
        rate: int = 1,
        voice: str | None = None,
        volume: int = 100,
        clock_ms_fn: Callable[[], int] | None = None,
        subprocess_timeout_s: float = 10.0,
    ) -> None:
        self.echo_gate = echo_gate
        self.rate = max(-10, min(10, int(rate)))
        self.voice = voice
        self.volume = max(0, min(100, int(volume)))
        self._clock_ms_fn = clock_ms_fn or (lambda: int(time.monotonic() * 1000.0))
        self.subprocess_timeout_s = max(1.0, float(subprocess_timeout_s))
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stdout_thread: threading.Thread | None = None
        self._is_speaking = False
        self._tts_errors = 0
        self._tts_timeouts = 0
        self._last_error: str | None = None
        self._last_dispatch_ms = 0.0
        self._dispatch_times_ms: list[float] = []
        self._worker = threading.Thread(target=self._run_worker, daemon=True, name="unpause-sapi-tts")
        self._worker.start()

    @property
    def tts_errors(self) -> int:
        return self._tts_errors

    @property
    def tts_timeouts(self) -> int:
        return self._tts_timeouts

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def last_dispatch_ms(self) -> float:
        return self._last_dispatch_ms

    @property
    def dispatch_times_ms(self) -> list[float]:
        return list(self._dispatch_times_ms)

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @staticmethod
    def _build_ps_script() -> str:
        return (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = [int]$env:UNPAUSE_TTS_RATE; "
            "$s.Volume = [int]$env:UNPAUSE_TTS_VOLUME; "
            "if ($env:UNPAUSE_TTS_VOICE) { $s.SelectVoice($env:UNPAUSE_TTS_VOICE) }; "
            "Write-Output 'INIT_OK'; [Console]::Out.Flush(); "
            "while ($null -ne ($line = [Console]::In.ReadLine())) { "
            "if ($line -eq '__QUIT__') { break }; "
            "if ([string]::IsNullOrWhiteSpace($line)) { continue }; "
            "Write-Output 'START'; [Console]::Out.Flush(); "
            "$s.Speak($line); "
            "Write-Output 'DONE'; [Console]::Out.Flush(); "
            "}"
        )

    def _read_stdout_loop(self, proc: subprocess.Popen[str], out_q: queue.Queue[str | None]) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                out_q.put(line.strip())
        except Exception:
            pass
        finally:
            out_q.put(None)

    def _kill_process(self) -> None:
        with self._proc_lock:
            proc = self._active_proc
            stdout_thread = self._stdout_thread
            self._active_proc = None
            self._stdout_thread = None

        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.write("__QUIT__\n")
                        proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

        if (
            stdout_thread is not None
            and stdout_thread.is_alive()
            and threading.current_thread() is not stdout_thread
        ):
            stdout_thread.join(timeout=1.0)

    def _ensure_process(self) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
        with self._proc_lock:
            existing = self._active_proc
            existing_q = self._stdout_queue
        if existing is not None and existing.poll() is None:
            return existing, existing_q

        self._kill_process()

        env = dict(os.environ)
        env["UNPAUSE_TTS_RATE"] = str(self.rate)
        env["UNPAUSE_TTS_VOLUME"] = str(self.volume)
        if self.voice:
            env["UNPAUSE_TTS_VOICE"] = self.voice
        else:
            env.pop("UNPAUSE_TTS_VOICE", None)

        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", self._build_ps_script()],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        out_q: queue.Queue[str | None] = queue.Queue()
        reader = threading.Thread(
            target=self._read_stdout_loop,
            args=(proc, out_q),
            daemon=True,
            name="unpause-sapi-stdout",
        )
        reader.start()
        with self._proc_lock:
            self._active_proc = proc
            self._stdout_queue = out_q
            self._stdout_thread = reader

        ready = out_q.get(timeout=self.subprocess_timeout_s)
        if ready != "INIT_OK":
            raise RuntimeError(f"Unexpected SAPI5 init line: {ready!r}")
        return proc, out_q

    def _run_worker(self) -> None:
        if not self._stop_event.is_set():
            try:
                self._ensure_process()
            except Exception as exc:
                self._tts_errors += 1
                self._last_error = str(exc)
                logger.warning("WindowsSapiTTSBackend warmup failed: %s", exc)
                self._kill_process()

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                self._queue.task_done()
                break

            clean_text = " ".join(text.replace("\r", " ").replace("\n", " ").split())
            if not clean_text:
                self._queue.task_done()
                continue

            start_ms = self._clock_ms_fn()
            tts_started = False
            try:
                proc, out_q = self._ensure_process()
                while not out_q.empty():
                    try:
                        out_q.get_nowait()
                    except queue.Empty:
                        break

                t_dispatch = time.perf_counter()
                assert proc.stdin is not None
                proc.stdin.write(clean_text + "\n")
                proc.stdin.flush()

                ack = out_q.get(timeout=self.subprocess_timeout_s)
                if ack != "START":
                    raise RuntimeError(f"SAPI5 worker exited or returned invalid START ack: {ack!r}")

                dispatch_ms = (time.perf_counter() - t_dispatch) * 1000.0
                self._last_dispatch_ms = dispatch_ms
                self._dispatch_times_ms.append(dispatch_ms)
                if len(self._dispatch_times_ms) > self.MAX_DISPATCH_HISTORY:
                    self._dispatch_times_ms.pop(0)

                start_ms = self._clock_ms_fn()
                self._is_speaking = True
                tts_started = True
                if self.echo_gate is not None:
                    self.echo_gate.on_tts_start(start_ms)

                done = out_q.get(timeout=self.subprocess_timeout_s)
                if done != "DONE":
                    raise RuntimeError(f"SAPI5 worker exited or returned invalid DONE ack: {done!r}")
                self._last_error = None
            except queue.Empty:
                self._tts_timeouts += 1
                self._tts_errors += 1
                self._last_error = f"SAPI5 timed out after {self.subprocess_timeout_s:.1f}s"
                logger.warning("WindowsSapiTTSBackend timed out after %.1fs; restarting worker", self.subprocess_timeout_s)
                self._kill_process()
            except Exception as exc:
                self._tts_errors += 1
                self._last_error = str(exc)
                logger.warning("WindowsSapiTTSBackend error: %s", exc)
                self._kill_process()
            finally:
                self._is_speaking = False
                if tts_started and self.echo_gate is not None:
                    end_ms = max(start_ms, self._clock_ms_fn())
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
        self._kill_process()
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
            self._worker.join(timeout=3.0)
        self._kill_process()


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


class KokoroTTSBackend:
    """TTSBackend wrapping `video_bridge.tts_engine.KokoroTTSEngine` with SAPI5 fallback."""

    def __init__(
        self,
        echo_gate: HalfDuplexEchoGate | None = None,
        voice_id: str = "claire",
        speed: float = 1.02,
        clock_ms_fn: Callable[[], int] | None = None,
        fallback_to_sapi: bool = True,
        engine: Any | None = None,
        playback_fn: Callable[[bytes], None] | None = None,
    ) -> None:
        self.echo_gate = echo_gate
        self.voice_id = str(voice_id or "claire")
        self.speed = float(speed)
        self._clock_ms_fn = clock_ms_fn or (lambda: int(time.monotonic() * 1000.0))
        self.fallback_to_sapi = bool(fallback_to_sapi)
        self._engine = engine
        self._playback_fn = playback_fn
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._fallback_lock = threading.Lock()
        self._sapi_fallback: WindowsSapiTTSBackend | None = None
        self._is_speaking = False
        self._tts_errors = 0
        self._last_error: str | None = None
        self._worker = threading.Thread(target=self._run_worker, daemon=True, name="unpause-kokoro-tts")
        self._worker.start()

    @property
    def is_speaking(self) -> bool:
        sapi = self._sapi_fallback
        return self._is_speaking or (sapi is not None and sapi.is_speaking)

    @property
    def tts_errors(self) -> int:
        return self._tts_errors

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _resolve_engine(self) -> Any | None:
        if self._engine is not None:
            return self._engine
        try:
            from video_bridge.tts_engine import get_tts_engine
        except ImportError:
            try:
                from tts_engine import get_tts_engine  # type: ignore[import-not-found]
            except Exception as exc:
                self._last_error = str(exc)
                return None
        try:
            self._engine = get_tts_engine()
            return self._engine
        except Exception as exc:
            self._last_error = str(exc)
            return None

    @staticmethod
    def _play_wav_bytes(wav_bytes: bytes) -> None:
        try:
            import numpy as np
            import sounddevice as sd

            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            if channels > 1:
                pcm = pcm.reshape(-1, channels)
            if pcm.size > 0:
                sd.play(pcm, samplerate=sr, blocking=True)
            return
        except Exception:
            if os.name == "nt":
                import winsound

                winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
                return
            raise

    def _get_sapi_fallback(self) -> WindowsSapiTTSBackend:
        with self._fallback_lock:
            if self._sapi_fallback is None:
                self._sapi_fallback = WindowsSapiTTSBackend(
                    echo_gate=self.echo_gate,
                    clock_ms_fn=self._clock_ms_fn,
                )
            return self._sapi_fallback

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                self._queue.task_done()
                break

            clean_text = " ".join(text.replace("\r", " ").replace("\n", " ").split())
            if not clean_text:
                self._queue.task_done()
                continue

            start_ms = self._clock_ms_fn()
            tts_started = False
            try:
                engine = self._resolve_engine()
                wav_bytes = (
                    engine.synthesize_wav(clean_text, voice_id=self.voice_id, speed=self.speed)
                    if engine is not None
                    else None
                )
                if wav_bytes:
                    start_ms = self._clock_ms_fn()
                    self._is_speaking = True
                    tts_started = True
                    if self.echo_gate is not None:
                        self.echo_gate.on_tts_start(start_ms)
                    if self._playback_fn is not None:
                        self._playback_fn(wav_bytes)
                    else:
                        self._play_wav_bytes(wav_bytes)
                    self._last_error = None
                elif self.fallback_to_sapi and not self._stop_event.is_set():
                    self._get_sapi_fallback().speak(clean_text, start_ms)
            except Exception as exc:
                self._tts_errors += 1
                self._last_error = str(exc)
                logger.warning("KokoroTTSBackend playback error: %s", exc)
            finally:
                self._is_speaking = False
                if tts_started and self.echo_gate is not None:
                    end_ms = max(start_ms, self._clock_ms_fn())
                    self.echo_gate.on_tts_end(end_ms)
                self._queue.task_done()

    def speak(self, text: str, now_ms: int) -> tuple[int, int]:
        """Enqueue a coaching cue on the non-blocking Kokoro worker thread."""
        est_dur = max(700, max(1, len(text.split())) * 280)
        try:
            self._queue.put_nowait(text)
        except queue.Full:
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
            self._worker.join(timeout=3.0)
        with self._fallback_lock:
            sapi = self._sapi_fallback
            self._sapi_fallback = None
        if sapi is not None:
            sapi.stop()
