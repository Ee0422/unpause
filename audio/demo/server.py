"""Standalone stdlib HTTP + SSE demo server for real-time audio coaching (`python -m audio.demo.server`)."""

from __future__ import annotations

import argparse
import json
import logging
import queue
import signal
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from audio.capture.mic import AudioSource, LiveMicSource, list_input_devices
from audio.capture.replay import WavReplaySource
from audio.feedback.echo_gate import HalfDuplexEchoGate
from audio.feedback.tts import WindowsSapiTTSBackend
from audio.main import AudioCoachPipeline, _build_tts, _fmt_ts

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = DEMO_DIR / "index.html"

CURATED_CLIPS: dict[str, dict[str, str]] = {
    "audio/eval/external_demos/librispeech_speaker_a.wav": {
        "preset": "unseen_clean",
        "label": "Unseen Clean Voice (LibriSpeech)",
    },
    "audio/eval/external_demos/disfluency_speech_fillers.wav": {
        "preset": "unseen_fillers",
        "label": "Unseen Fillers (DisfluencySpeech)",
    },
    "audio/eval/fixtures/rushed_pace.wav": {
        "preset": "fast_pace",
        "label": "Fast Pace Demo",
    },
    "audio/eval/fixtures/long_pauses.wav": {
        "preset": "long_pauses",
        "label": "Long Pauses Demo",
    },
    "audio/eval/fixtures/filler_heavy.wav": {
        "preset": "filler_heavy",
        "label": "Filler Heavy Demo",
    },
    "audio/eval/fixtures/baseline_steady.wav": {
        "preset": "baseline_steady",
        "label": "Baseline Steady Demo",
    },
    "audio/eval/fixtures/unsteady_voice.wav": {
        "preset": "unsteady_voice",
        "label": "Unsteady Voice Demo",
    },
    "audio/eval/fixtures/silence_noise.wav": {
        "preset": "silence_noise",
        "label": "Silence & Noise Gate Demo",
    },
    "audio/eval/external_demos/librispeech_speaker_b.wav": {
        "preset": "librispeech_speaker_b",
        "label": "Unseen Clean Voice B (LibriSpeech)",
    },
}


def _get_input_devices_payload() -> dict[str, Any]:
    """Return available audio input devices and the OS default input index."""
    devices: list[dict[str, Any]] = []
    default_index: int | None = None
    try:
        devices = list_input_devices()
    except Exception:
        devices = []
    try:
        import sounddevice as sd

        default_dev = sd.default.device
        if isinstance(default_dev, (list, tuple)) and len(default_dev) >= 1 and default_dev[0] is not None:
            idx = int(default_dev[0])
            if idx >= 0:
                default_index = idx
    except Exception:
        default_index = None
    return {"devices": devices, "default_index": default_index}


def _read_wav_duration_s(wav_path: Path) -> float | None:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            if sr <= 0:
                return None
            return round(wf.getnframes() / float(sr), 2)
    except Exception:
        return None


def discover_demo_clips(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Return available `.wav` clips from `audio/eval/fixtures/` and `audio/eval/external_demos/`."""
    search_dirs = [
        ("external", repo_root / "audio" / "eval" / "external_demos"),
        ("fixture", repo_root / "audio" / "eval" / "fixtures"),
    ]
    clips: list[dict[str, Any]] = []
    for category, directory in search_dirs:
        if not directory.is_dir():
            continue
        for wav_path in sorted(directory.glob("*.wav")):
            rel_posix = wav_path.relative_to(repo_root).as_posix()
            duration_s = _read_wav_duration_s(wav_path)
            if duration_s is None:
                continue
            meta = CURATED_CLIPS.get(rel_posix, {})
            label = meta.get("label") or wav_path.stem.replace("_", " ").title()
            clip_entry: dict[str, Any] = {
                "id": wav_path.stem,
                "label": label,
                "category": category,
                "path": rel_posix,
                "duration_s": duration_s,
                "available": True,
            }
            if "preset" in meta:
                clip_entry["preset"] = meta["preset"]
            clips.append(clip_entry)
    return clips


class DemoSessionManager:
    """Thread-safe single-session runner and SSE broadcaster for the local demo UI."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        default_output_path: str | Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.audio_root = (self.repo_root / "audio").resolve()
        if default_output_path is None:
            self.default_output_path = self.repo_root / "outputs" / "audio_features.json"
        else:
            out = Path(default_output_path)
            self.default_output_path = out if out.is_absolute() else (self.repo_root / out)

        self._lock = threading.Lock()
        self._sub_lock = threading.Lock()
        self._closed = threading.Event()
        self._subscribers: set[queue.Queue[tuple[str, dict[str, Any]] | None]] = set()

        self._session_counter = 0
        self._active_session_id: int | None = None
        self._active_pipeline: AudioCoachPipeline | None = None
        self._active_thread: threading.Thread | None = None
        self._active_cancel_event: threading.Event | None = None
        self._last_summary: dict[str, Any] | None = None
        self._status: dict[str, Any] = {
            "state": "idle",
            "t_ms": 0,
            "timestamp": "00:00.0",
            "label": "Idle",
            "mode": None,
            "session_id": None,
            "resolved_device": None,
            "resolved_whisper_model": None,
            "tts_errors": 0,
            "last_tts_error": None,
        }

    @property
    def is_closed(self) -> bool:
        return self._closed.is_set()

    def current_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def subscribe(self) -> queue.Queue[tuple[str, dict[str, Any]] | None]:
        q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=256)
        with self._sub_lock:
            if self._closed.is_set():
                q.put_nowait(None)
                return q
            self._subscribers.add(q)
            q.put_nowait(("status", self.current_status()))
        return q

    def unsubscribe(self, q: queue.Queue[tuple[str, dict[str, Any]] | None]) -> None:
        with self._sub_lock:
            self._subscribers.discard(q)

    def broadcast(self, event: str, data: dict[str, Any]) -> None:
        if self._closed.is_set():
            return
        with self._sub_lock:
            subscribers = list(self._subscribers)
        item = (event, data)
        for q in subscribers:
            if event == "level" and q.qsize() >= 128:
                # Never let high-rate meter updates crowd out critical coach/summary events.
                continue
            try:
                q.put_nowait(item)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(item)
                except queue.Full:
                    pass

    def _resolve_replay_path(self, wav_path: str | None) -> Path:
        if not wav_path or not isinstance(wav_path, str):
            raise ValueError("wav_path is required when mode='replay'")
        raw = Path(wav_path)
        candidate = raw.resolve() if raw.is_absolute() else (self.repo_root / raw).resolve()
        try:
            candidate.relative_to(self.audio_root)
        except ValueError as exc:
            raise ValueError(f"wav_path must reside inside audio/: {wav_path}") from exc
        if not candidate.is_file():
            raise FileNotFoundError(f"WAV file not found: {wav_path}")
        return candidate

    def start_session(
        self,
        *,
        mode: str = "live",
        wav_path: str | None = None,
        tts: str | None = None,
        device: str = "cpu",
        realtime: bool = True,
        mic_device: int | None = None,
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        if self._closed.is_set():
            raise RuntimeError("Demo server is shutting down")
        if mode not in ("replay", "live"):
            raise ValueError(f"Unsupported mode: {mode!r} (expected 'replay' or 'live')")
        resolved_tts = ("sapi" if mode == "live" else "mock") if tts is None else str(tts)
        if resolved_tts not in ("sapi", "mock"):
            raise ValueError(f"Unsupported tts backend: {resolved_tts!r} (expected 'sapi' or 'mock')")
        if device not in ("cpu", "auto", "cuda"):
            raise ValueError(f"Unsupported device: {device!r} (expected 'cpu', 'auto', or 'cuda')")
        if mic_device is not None and (isinstance(mic_device, bool) or not isinstance(mic_device, int)):
            raise ValueError(f"mic_device must be an integer or None, got {mic_device!r}")
        if duration_s is not None and (isinstance(duration_s, bool) or float(duration_s) <= 0.0):
            raise ValueError(f"duration_s must be > 0 when specified, got {duration_s!r}")

        prevalidated_source: WavReplaySource | None = None
        resolved_wav_rel: str | None = None
        if mode == "replay":
            resolved_wav = self._resolve_replay_path(wav_path)
            resolved_wav_rel = resolved_wav.relative_to(self.repo_root).as_posix()
            prevalidated_source = WavReplaySource(
                wav_path=resolved_wav,
                realtime=bool(realtime),
                duration_s=duration_s,
            )

        # Ensure only one session runs at any time.
        self.stop_session()

        cancel_event = threading.Event()
        with self._lock:
            self._session_counter += 1
            session_id = self._session_counter
            self._active_session_id = session_id
            self._active_pipeline = None
            self._active_cancel_event = cancel_event
            self._status = {
                "state": "starting",
                "t_ms": 0,
                "timestamp": "00:00.0",
                "label": "Loading model...",
                "mode": mode,
                "wav_path": resolved_wav_rel,
                "tts": resolved_tts,
                "device": device,
                "session_id": session_id,
                "resolved_device": None,
                "resolved_whisper_model": None,
                "tts_errors": 0,
                "last_tts_error": None,
            }
            status_snapshot = dict(self._status)

        self.broadcast("status", status_snapshot)

        thread = threading.Thread(
            target=self._run_session_thread,
            kwargs={
                "session_id": session_id,
                "cancel_event": cancel_event,
                "mode": mode,
                "prevalidated_source": prevalidated_source,
                "resolved_wav_rel": resolved_wav_rel,
                "tts_choice": resolved_tts,
                "device": device,
                "realtime": bool(realtime),
                "mic_device": mic_device,
                "duration_s": duration_s,
            },
            name=f"unpause-demo-session-{session_id}",
            daemon=True,
        )
        with self._lock:
            self._active_thread = thread
        thread.start()

        return {
            "ok": True,
            "session_id": session_id,
            "mode": mode,
            "wav_path": resolved_wav_rel,
            "tts": resolved_tts,
            "device": device,
            "realtime": bool(realtime),
            "status": status_snapshot,
        }

    def _run_session_thread(
        self,
        *,
        session_id: int,
        cancel_event: threading.Event,
        mode: str,
        prevalidated_source: WavReplaySource | None,
        resolved_wav_rel: str | None,
        tts_choice: str,
        device: str,
        realtime: bool,
        mic_device: int | None,
        duration_s: float | None,
    ) -> None:
        pipeline: AudioCoachPipeline | None = None
        async_stt = (mode == "live") or bool(realtime)
        last_reported_tts_errors = 0

        def _is_current() -> bool:
            with self._lock:
                return self._active_session_id == session_id

        def _maybe_surface_tts_error(tts_errors: int, last_err: str | None) -> None:
            nonlocal last_reported_tts_errors
            if tts_errors <= last_reported_tts_errors:
                return
            last_reported_tts_errors = tts_errors
            with self._lock:
                if self._active_session_id != session_id:
                    return
                self._status["tts_errors"] = int(tts_errors)
                self._status["last_tts_error"] = last_err or "SAPI5 TTS error"
                snapshot = dict(self._status)
            self.broadcast("status", snapshot)

        def _on_telemetry(payload: dict[str, Any]) -> None:
            if cancel_event.is_set() or not _is_current():
                return
            _maybe_surface_tts_error(
                int(payload.get("tts_errors", 0)),
                payload.get("last_tts_error"),
            )
            enriched = dict(payload)
            enriched["session_id"] = session_id
            self.broadcast("telemetry", enriched)

        def _on_coach_event(payload: dict[str, Any]) -> None:
            if cancel_event.is_set() or not _is_current():
                return
            enriched = dict(payload)
            enriched["session_id"] = session_id
            self.broadcast("coach_event", enriched)

        def _on_level(payload: dict[str, Any]) -> None:
            if cancel_event.is_set() or not _is_current():
                return
            _maybe_surface_tts_error(
                int(payload.get("tts_errors", 0)),
                payload.get("last_tts_error"),
            )
            enriched = dict(payload)
            enriched["session_id"] = session_id
            self.broadcast("level", enriched)

        def _on_status(payload: dict[str, Any]) -> None:
            if cancel_event.is_set():
                return
            with self._lock:
                if self._active_session_id != session_id:
                    return
                self._status.update(
                    {
                        "state": payload.get("state", "listening"),
                        "t_ms": int(payload.get("t_ms", 0)),
                        "timestamp": payload.get("timestamp", "00:00.0"),
                        "label": payload.get("label", "Listening"),
                    }
                )
                snapshot = dict(self._status)
            self.broadcast("status", snapshot)

        try:
            echo_gate = HalfDuplexEchoGate(tail_guard_ms=400)
            pipeline = AudioCoachPipeline(
                device=device,
                echo_gate=echo_gate,
                async_stt=async_stt,
                quiet=True,
                on_telemetry=_on_telemetry,
                on_coach_event=_on_coach_event,
                on_status=_on_status,
                on_level=_on_level,
            )
            pipeline.tts = _build_tts(
                tts_choice=tts_choice,
                echo_gate=echo_gate,
                clock_ms_fn=pipeline.current_stream_ms,
                piper_model=None,
            )

            with self._lock:
                if self._active_session_id == session_id:
                    self._active_pipeline = pipeline
                    self._status.update(
                        {
                            "state": "listening",
                            "label": "Listening",
                            "resolved_device": pipeline.stt.resolved_device,
                            "resolved_whisper_model": pipeline.stt.resolved_model_size,
                        }
                    )
                    ready_status = dict(self._status)
                else:
                    ready_status = None

            if cancel_event.is_set() or ready_status is None:
                pipeline.request_stop()
                return

            self.broadcast("status", ready_status)

            if mode == "live":
                source: AudioSource = LiveMicSource(device=mic_device, duration_s=duration_s)
            else:
                assert prevalidated_source is not None
                source = prevalidated_source

            summary = pipeline.run(source=source, output_path=self.default_output_path)
            summary_event = {
                "session_id": session_id,
                "mode": mode,
                "wav_path": resolved_wav_rel,
                "duration_ms": summary["duration_ms"],
                "session_score": summary["session_score"],
                "exported_events_count": summary["exported_events_count"],
                "output_path": summary["output_path"],
                "alerts": summary["alerts"],
                "avg_rtf": summary["avg_rtf"],
                "word_count": summary["word_count"],
                "pauses_count": summary["pauses_count"],
                "dropped_frames": summary["dropped_frames"],
                "gated_frames": summary["gated_frames"],
                "resolved_device": summary["resolved_device"],
                "resolved_whisper_model": summary["resolved_whisper_model"],
                "tts_errors": int(summary["diagnostics"].get("tts_errors", 0)),
                "last_tts_error": getattr(pipeline.tts, "last_error", None),
            }

            with self._lock:
                self._last_summary = summary_event
                if self._active_session_id == session_id:
                    self._status.update(
                        {
                            "state": "idle",
                            "t_ms": int(summary["duration_ms"]),
                            "timestamp": _fmt_ts(int(summary["duration_ms"])),
                            "label": "Idle",
                            "resolved_device": summary["resolved_device"],
                            "resolved_whisper_model": summary["resolved_whisper_model"],
                            "tts_errors": int(summary["diagnostics"].get("tts_errors", 0)),
                            "last_tts_error": getattr(pipeline.tts, "last_error", None),
                        }
                    )
                    idle_snapshot = dict(self._status)
                else:
                    idle_snapshot = None

            self.broadcast("summary", summary_event)
            if idle_snapshot is not None:
                self.broadcast("status", idle_snapshot)
        except Exception as exc:
            logger.exception("Demo session #%d failed: %s", session_id, exc)
            with self._lock:
                if self._active_session_id == session_id:
                    self._status.update(
                        {
                            "state": "error",
                            "label": f"Error: {exc}",
                        }
                    )
                    err_snapshot = dict(self._status)
                else:
                    err_snapshot = None
            if err_snapshot is not None:
                self.broadcast("status", err_snapshot)
        finally:
            if pipeline is not None:
                try:
                    pipeline.tts.stop()
                except Exception:
                    pass
            with self._lock:
                if self._active_session_id == session_id:
                    self._active_pipeline = None
                    self._active_cancel_event = None
                    if self._status.get("state") in ("starting", "listening", "tts_muted"):
                        self._status.update({"state": "idle", "label": "Idle"})

    def stop_session(self) -> dict[str, Any]:
        with self._lock:
            thread = self._active_thread
            pipeline = self._active_pipeline
            cancel_event = self._active_cancel_event
            session_id = self._active_session_id
            was_running = thread is not None and thread.is_alive()

        if cancel_event is not None:
            cancel_event.set()
        if pipeline is not None:
            pipeline.request_stop()

        if thread is not None and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=15.0)

        with self._lock:
            if self._active_thread is thread and (thread is None or not thread.is_alive()):
                self._active_thread = None
                self._active_pipeline = None
                self._active_cancel_event = None
                if self._status.get("state") in ("starting", "listening", "tts_muted"):
                    self._status.update({"state": "idle", "label": "Idle"})
                idle_snapshot = dict(self._status)
            else:
                idle_snapshot = None
            last_summary = dict(self._last_summary) if self._last_summary is not None else None

        if idle_snapshot is not None:
            self.broadcast("status", idle_snapshot)

        return {
            "ok": True,
            "session_id": session_id,
            "already_stopped": not was_running,
            "session_score": last_summary["session_score"] if last_summary else None,
            "exported_events_count": last_summary["exported_events_count"] if last_summary else 0,
            "output_path": last_summary["output_path"] if last_summary else None,
            "summary": last_summary,
        }

    def test_speaker_sound(self, text: str = "Audio coach ready.") -> dict[str, Any]:
        """Speak a short phrase via WindowsSapiTTSBackend and verify playback latency/errors."""
        clean_text = " ".join(str(text or "Audio coach ready.").split()) or "Audio coach ready."
        with self._lock:
            active_pipeline = self._active_pipeline

        is_temp = False
        now_ms = 0
        if active_pipeline is not None and isinstance(active_pipeline.tts, WindowsSapiTTSBackend):
            tts = active_pipeline.tts
            now_ms = active_pipeline.current_stream_ms()
        else:
            is_temp = True
            tts = WindowsSapiTTSBackend(rate=1, volume=100)

        baseline_errors = tts.tts_errors
        t0 = time.perf_counter()
        started = False
        finished = False
        try:
            tts.speak(clean_text, now_ms=now_ms)
            deadline = time.perf_counter() + 10.0
            while time.perf_counter() < deadline:
                if tts.is_speaking:
                    started = True
                elif started and not tts.is_speaking:
                    finished = True
                    break
                if tts.tts_errors > baseline_errors:
                    break
                time.sleep(0.02)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            dispatch_ms = round(float(tts.last_dispatch_ms), 2)
            new_errors = tts.tts_errors - baseline_errors
            err_msg = tts.last_error
            ok = bool(started and finished and new_errors == 0)
            if not ok and err_msg is None:
                err_msg = "Speaker test did not complete within 10 s timeout"
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            dispatch_ms = 0.0
            new_errors = 1
            err_msg = str(exc)
            ok = False
        finally:
            if is_temp:
                try:
                    tts.stop()
                except Exception:
                    pass

        if not ok:
            with self._lock:
                self._status["tts_errors"] = int(self._status.get("tts_errors", 0)) + max(1, new_errors)
                self._status["last_tts_error"] = err_msg
                snapshot = dict(self._status)
            self.broadcast("status", snapshot)

        return {
            "ok": ok,
            "dispatch_ms": dispatch_ms,
            "duration_ms": duration_ms,
            "tts_errors": tts.tts_errors if not is_temp else new_errors,
            "error": None if ok else err_msg,
        }

    def close(self) -> None:
        self._closed.set()
        self.stop_session()
        with self._sub_lock:
            subscribers = list(self._subscribers)
        for q in subscribers:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass


class DemoHTTPServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server with clean SSE shutdown and zero thread leaks."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        manager: DemoSessionManager,
        index_html_path: Path = INDEX_HTML_PATH,
    ) -> None:
        self.manager = manager
        self.index_html_path = Path(index_html_path)
        self._sse_threads_lock = threading.Lock()
        self._sse_threads: set[threading.Thread] = set()
        super().__init__(server_address, RequestHandlerClass)

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"

    def register_sse_thread(self) -> threading.Thread:
        t = threading.current_thread()
        with self._sse_threads_lock:
            self._sse_threads.add(t)
        return t

    def unregister_sse_thread(self, t: threading.Thread) -> None:
        with self._sse_threads_lock:
            self._sse_threads.discard(t)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)):
            return
        super().handle_error(request, client_address)

    def close_and_shutdown(self) -> None:
        self.manager.close()
        try:
            self.shutdown()
        except Exception:
            pass
        try:
            self.server_close()
        except Exception:
            pass
        with self._sse_threads_lock:
            sse_threads = list(self._sse_threads)
        current = threading.current_thread()
        for t in sse_threads:
            if t is not current and t.is_alive():
                t.join(timeout=3.0)


class DemoRequestHandler(BaseHTTPRequestHandler):
    """HTTP + SSE request handler for `audio/demo/index.html` and `/api/*`."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("DemoHTTP: " + format, *args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: {raw_len!r}") from exc
        if length <= 0:
            return {}
        if length > 1024 * 1024:
            raise ValueError("Request body too large")
        raw_body = self.rfile.read(length)
        if not raw_body.strip():
            return {}
        parsed = json.loads(raw_body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:
        server: DemoHTTPServer = self.server  # type: ignore[assignment]
        parsed = urlparse(self.path)
        route = parsed.path

        if route in ("/", "/index.html"):
            if not server.index_html_path.is_file():
                self._send_json(404, {"error": "audio/demo/index.html not found"})
                return
            html_bytes = server.index_html_path.read_bytes()
            self._send_bytes(200, "text/html; charset=utf-8", html_bytes)
            return

        if route == "/api/clips":
            clips = discover_demo_clips(server.manager.repo_root)
            dev_payload = _get_input_devices_payload()
            self._send_json(200, {"clips": clips, "mic_devices": dev_payload["devices"]})
            return

        if route == "/api/devices":
            self._send_json(200, _get_input_devices_payload())
            return

        if route == "/api/status":
            self._send_json(200, server.manager.current_status())
            return

        if route == "/api/stream":
            self._handle_sse_stream(server)
            return

        self._send_json(404, {"error": f"Unknown endpoint: {route}"})

    def _handle_sse_stream(self, server: DemoHTTPServer) -> None:
        manager = server.manager
        sse_thread = server.register_sse_thread()
        q = manager.subscribe()
        idle_ticks = 0
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()

            while not manager.is_closed:
                try:
                    item = q.get(timeout=0.5)
                except queue.Empty:
                    idle_ticks += 1
                    if idle_ticks >= 30:
                        idle_ticks = 0
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                    continue

                idle_ticks = 0
                if item is None:
                    break
                event_name, data = item
                msg = f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            manager.unsubscribe(q)
            server.unregister_sse_thread(sse_thread)

    def do_POST(self) -> None:
        server: DemoHTTPServer = self.server  # type: ignore[assignment]
        route = urlparse(self.path).path

        if route == "/api/start":
            try:
                body = self._read_json_body()
                raw_mic = body.get("mic_device")
                mic_device = None if raw_mic in (None, "") else int(raw_mic)
                raw_tts = body.get("tts")
                result = server.manager.start_session(
                    mode=str(body.get("mode", "live")),
                    wav_path=body.get("wav_path"),
                    tts=None if raw_tts is None else str(raw_tts),
                    device=str(body.get("device", "cpu")),
                    realtime=bool(body.get("realtime", True)),
                    mic_device=mic_device,
                    duration_s=body.get("duration_s"),
                )
            except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return
            self._send_json(200, result)
            return

        if route == "/api/test-sound":
            try:
                body = self._read_json_body()
                text = str(body.get("text") or "Audio coach ready.")
                result = server.manager.test_speaker_sound(text=text)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return
            self._send_json(200, result)
            return

        if route == "/api/stop":
            try:
                result = server.manager.stop_session()
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return
            self._send_json(200, result)
            return

        self._send_json(404, {"error": f"Unknown endpoint: {route}"})


def create_demo_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    repo_root: Path = REPO_ROOT,
    output_path: str | Path | None = None,
    index_html_path: Path = INDEX_HTML_PATH,
) -> DemoHTTPServer:
    """Create a configured `DemoHTTPServer` ready for `serve_forever()`."""
    manager = DemoSessionManager(repo_root=repo_root, default_output_path=output_path)
    return DemoHTTPServer(
        (host, int(port)),
        DemoRequestHandler,
        manager=manager,
        index_html_path=index_html_path,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone local SSE web demo for the Unpause English audio coach."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="HTTP port (default: 8765).",
    )
    parser.add_argument(
        "--output",
        default="outputs/audio_features.json",
        help="Destination JSON path exported on session stop/completion.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    server = create_demo_server(host=args.host, port=args.port, output_path=args.output)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_sigint(signum: int, frame: Any) -> None:
        print("\nShutting down Unpause demo server...", flush=True)
        threading.Thread(target=server.close_and_shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _on_sigint)
    print(f"Unpause Audio Side-Chat Demo running at {server.base_url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        server.close_and_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
