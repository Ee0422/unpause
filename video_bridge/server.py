"""FastAPI practice backend exposing audio/, video/, ai/, and Kokoro TTS.

Runs isolated per-user sessions (via X-Session-Id) on top of shared stateless
ML weights (MediaPipe, DeepFashion2/YOLO, and Kokoro-ONNX) without modifying
any file inside audio/, video/, ai/, or stt/.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
import hmac
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from typing import Any

import cv2
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np

logger = logging.getLogger(__name__)

BRIDGE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BRIDGE_DIR)
VIDEO_DIR = os.path.join(REPO_ROOT, "video")
OUT_DIR = os.path.join(REPO_ROOT, "outputs")

for _p in (VIDEO_DIR, BRIDGE_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(REPO_ROOT, ".env"), override=False)
    load_dotenv(os.path.join(BRIDGE_DIR, ".env"), override=False)
except ImportError:
    pass

if __package__:
    from .audio_runner import AudioSessionRunner  # noqa: E402
    from .interviewer import (  # noqa: E402
        build_full_debrief,
        evaluate_answer_fast,
        extract_resume_text,
        generate_interview_plan,
        is_gemini_configured,
        is_gemini_key_configured,
        is_ilmu_configured,
        normalize_llm_provider,
    )
    from .review import build_interviewer_review, summarize_first_impression  # noqa: E402
    from .signals import CalibratedSignalTracker  # noqa: E402
    from .tts_engine import DEFAULT_VOICE_ID, get_tts_engine, split_tts_sentences  # noqa: E402
else:
    from audio_runner import AudioSessionRunner  # noqa: E402
    from interviewer import (  # noqa: E402
        build_full_debrief,
        evaluate_answer_fast,
        extract_resume_text,
        generate_interview_plan,
        is_gemini_configured,
        is_gemini_key_configured,
        is_ilmu_configured,
        normalize_llm_provider,
    )
    from review import build_interviewer_review, summarize_first_impression  # noqa: E402
    from signals import CalibratedSignalTracker  # noqa: E402
    from tts_engine import DEFAULT_VOICE_ID, get_tts_engine, split_tts_sentences  # noqa: E402
from video.coach import FeedbackEngine, RatingAggregator  # noqa: E402
from video.detectors import (  # noqa: E402
    Baseline,
    GazeDetector,
    GroomingAnalyzer,
    MediaPipeFaceDetector,
    OutfitAnalyzer,
    VideoPipeline,
)
from video.voice import VoiceMonitor  # noqa: E402

try:
    from ai.main import run_pipeline as run_ai_fusion_pipeline  # noqa: E402
except Exception:  # pragma: no cover
    run_ai_fusion_pipeline = None


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    raise TypeError("Object of type %s is not JSON serializable" % type(obj).__name__)


def _json_response(payload: Any, status_code: int = 200) -> Response:
    body = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
    return Response(content=body, status_code=status_code, media_type="application/json")


def _largest_face(cascade: Any, gray: np.ndarray) -> tuple[int, int, int, int] | None:
    if cascade is None or cascade.empty():
        return None
    faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return (int(x), int(y), int(w), int(h))


def _decode_jpeg(raw_bytes: bytes, content_type: str = "") -> np.ndarray | None:
    """Accept raw image/jpeg bytes or JSON {image: dataUrl|base64}."""
    if not raw_bytes:
        return None
    if "application/json" in (content_type or "").lower():
        data = json.loads(raw_bytes.decode("utf-8"))
        b64 = data.get("image") or ""
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        if not b64:
            return None
        raw_bytes = base64.b64decode(b64)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _decode_to_jpeg_bytes(raw_json_bytes: bytes) -> bytes:
    data = json.loads(raw_json_bytes.decode("utf-8"))
    b64 = data.get("image") or ""
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    return base64.b64decode(b64) if b64 else b""


class SharedVideoModels:
    """Thread-safe container holding heavy stateless CV models once per process."""

    def __init__(self) -> None:
        self.face_cascade = cv2.CascadeClassifier(
            os.path.join(os.path.dirname(cv2.__file__), "data", "haarcascade_frontalface_alt2.xml")
        )
        self._outfit_lock = threading.Lock()
        self._outfit: OutfitAnalyzer | None = None
        self.mp: MediaPipeFaceDetector | None = None
        self.grooming: GroomingAnalyzer | None = None
        skip_server_mp = (os.getenv("UNPAUSE_SKIP_SERVER_MP") or "").strip().lower() in ("1", "true", "yes")
        if not skip_server_mp:
            try:
                self.mp = MediaPipeFaceDetector()
                self.grooming = GroomingAnalyzer(self.mp)
            except Exception as exc:  # pragma: no cover
                print(f"MediaPipe unavailable ({exc}); falling back to Haar/FER pipeline.")

        self._mp_lock = threading.Lock()
        self._mp_ts_ms = 0
        self.voice_available = bool(VoiceMonitor().available)

    def _get_outfit_unlocked(self) -> OutfitAnalyzer:
        if self._outfit is None:
            self._outfit = OutfitAnalyzer()
        return self._outfit

    @property
    def outfit(self) -> OutfitAnalyzer:
        with self._outfit_lock:
            return self._get_outfit_unlocked()

    def has_outfit_detector(self) -> bool:
        inst = self._outfit
        garments = getattr(inst, "garments", None) if inst is not None else None
        return bool(garments and getattr(garments, "detector", None) is not None)

    def _next_mp_ts(self) -> int:
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._mp_ts_ms:
            now_ms = self._mp_ts_ms + 1
        self._mp_ts_ms = now_ms
        return now_ms

    def detect_face_and_mp(self, frame: np.ndarray) -> tuple[tuple[int, int, int, int] | None, dict[str, Any] | None]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = _largest_face(self.face_cascade, gray)
        mp_result = None
        if self.mp is not None:
            with self._mp_lock:
                try:
                    mp_result = self.mp.detect(frame, self._next_mp_ts())
                except Exception:
                    mp_result = None
        if mp_result is not None:
            pts = mp_result["landmarks"]
            xs, ys = pts[:, 0], pts[:, 1]
            face = (
                int(xs.min()),
                int(ys.min()),
                int(xs.max() - xs.min()),
                int(ys.max() - ys.min()),
            )
        return face, mp_result

    def create_pipeline(self) -> VideoPipeline:
        """Build a fresh per-session VideoPipeline reusing shared model weights."""
        pipeline = VideoPipeline.__new__(VideoPipeline)
        pipeline.gaze = GazeDetector()
        pipeline.outfit = self._outfit
        pipeline.grooming = self.grooming
        pipeline.baseline = Baseline()
        pipeline.blink_times = deque()
        pipeline.away_since = None
        pipeline.events = []
        pipeline.mp = self.mp
        pipeline.rest_samples = {"smile": [], "distress": [], "brow": []}
        pipeline.personal = None
        return pipeline

    def analyze_outfit(self, pipeline: VideoPipeline, frame: np.ndarray, face: Any, mp_result: Any = None) -> Any:
        with self._outfit_lock:
            if pipeline.outfit is None:
                pipeline.outfit = self._get_outfit_unlocked()
            return pipeline.analyze_outfit(frame, face, mp_result=mp_result)


_SHARED_LOCK = threading.Lock()
_SHARED_MODELS: SharedVideoModels | None = None


def get_shared_models() -> SharedVideoModels:
    global _SHARED_MODELS
    with _SHARED_LOCK:
        if _SHARED_MODELS is None:
            _SHARED_MODELS = SharedVideoModels()
        return _SHARED_MODELS


def _sanitize_session_id(raw: str | None) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", (raw or "").strip())[:64]
    return cleaned or "local"


class CoachSession:
    """Thread-safe per-user session manager wrapping audio/, video/, and ai/."""

    OUTFIT_FOCUS_MS = 10000

    def __init__(self, session_id: str = "local", shared: SharedVideoModels | None = None) -> None:
        self.session_id = _sanitize_session_id(session_id)
        self.shared = shared or get_shared_models()
        self._lock = threading.Lock()
        self.pipeline = self.shared.create_pipeline()
        self.coach = FeedbackEngine()
        self.ratings = RatingAggregator()
        self.tracker = CalibratedSignalTracker()
        self.audio = AudioSessionRunner()
        self.tts_engine = get_tts_engine()
        self.voice = None

        self.active = False
        self._suppress_frame_autostart = False
        self.audio_active = False
        self.video_enabled = True
        self.session_mode = "adaptive"
        self.session_context = ""
        self.resume_text = ""
        self.key_terms = ""
        self.turns: list[dict[str, Any]] = []
        self.active_turn: dict[str, Any] | None = None
        self._live_turn_audio_start_ms: int | None = None
        self.interviewer_voice = True
        self.voice_id = DEFAULT_VOICE_ID
        self.llm_provider: str = normalize_llm_provider(None)
        self.calibrating = True
        self.observing = False
        self.t0 = time.time()
        self.last_tips_check = 0
        self.outfit_checked_at_ms = -999999
        self.last_outfit = None
        self.pending_events: list[tuple[dict[str, Any], float]] = []
        self.last_frame = None
        self.last_face = None
        self.last_mp = None
        self.current_segment = "Warm-up"
        self.segment_history: list[tuple[int, str]] = [(0, "Warm-up")]

        self.modes = {
            "expression": True,
            "gaze": True,
            "distress": True,
            "outfit": True,
            "voice": False,
        }

    def _session_out_dir(self) -> tuple[str, str]:
        if self.session_id == "local":
            return OUT_DIR, "outputs"
        rel = f"outputs/sessions/{self.session_id}"
        return os.path.join(OUT_DIR, "sessions", self.session_id), rel

    def _cleanup_session_out_dir(self) -> None:
        if self.session_id == "local":
            return
        if (os.getenv("UNPAUSE_KEEP_SESSION_FILES") or "").strip().lower() in ("1", "true", "yes"):
            return
        session_out_abs, _ = self._session_out_dir()
        if os.path.isdir(session_out_abs):
            shutil.rmtree(session_out_abs, ignore_errors=True)

    def _stop_voice(self) -> None:
        if self.voice is not None:
            try:
                self.voice.stop()
            except Exception:
                pass
            self.voice = None

    def _start_voice(self) -> bool:
        self._stop_voice()
        if not self.modes.get("voice", True):
            return False
        vm = VoiceMonitor()
        if vm.start():
            self.voice = vm
            return True
        return False

    def _reset_pipeline_state(self) -> None:
        p = self.pipeline
        p.baseline = Baseline()
        p.blink_times.clear()
        p.away_since = None
        p.events = []
        p.rest_samples = {"smile": [], "distress": [], "brow": []}
        p.personal = None
        for attr in ("expr_state", "expr_state_name", "_distress_alarm_on"):
            if hasattr(p, attr):
                delattr(p, attr)

    def _latest_events_snapshot(self) -> dict[str, Any]:
        latest: dict[str, Any] = {}
        for e in self.pipeline.events[-40:]:
            latest[e["type"]] = e["value"]
        return latest

    def _outfit_focus_remaining_s(self, t_ms: int) -> int:
        if not self.modes["outfit"] or self.outfit_checked_at_ms < 0:
            return 0
        rem_ms = self.outfit_checked_at_ms + self.OUTFIT_FOCUS_MS - t_ms
        return max(0, int((rem_ms + 999) // 1000))

    def _pick_nudge(self, in_outfit_window: bool) -> dict[str, Any] | None:
        if not self.coach.nudges:
            return None
        if in_outfit_window:
            outfit_nudges = [n for n in self.coach.nudges if n["kind"].startswith("outfit")]
            if outfit_nudges:
                return sorted(outfit_nudges, key=lambda x: (-x["severity"], -x["t_ms"]))[0]
        return self.coach.nudges[-1]

    def health(self, *, active_sessions: int = 1) -> dict[str, Any]:
        tts_status = self.tts_engine.status()
        has_outfit_fn = getattr(self.shared, "has_outfit_detector", None)
        with self._lock:
            if callable(has_outfit_fn):
                garment_ok = bool(has_outfit_fn())
            else:
                garments = getattr(self.pipeline.outfit, "garments", None)
                garment_ok = bool(garments and getattr(garments, "detector", None) is not None)
            return {
                "ok": True,
                "engine": "mediapipe" if self.pipeline.mp is not None else "haar_fallback",
                "garment_detector": garment_ok,
                "voice_available": self.shared.voice_available,
                "audio_available": self.audio.is_available(mode="browser"),
                "audio_running": self.audio.is_running,
                "ai_ready": is_gemini_configured(),
                "llm_providers": {
                    "ilmu": is_ilmu_configured(),
                    "gemini": is_gemini_key_configured(),
                },
                "default_llm_provider": "ilmu" if is_ilmu_configured() else "gemini",
                "tts_ready": tts_status["ready"],
                "tts_loading": tts_status["loading"],
                "default_voice": tts_status["default_voice"],
                "active": self.active,
                "calibrating": self.calibrating,
                "modes": dict(self.modes),
                "active_sessions": active_sessions,
            }

    def audio_devices(self) -> dict[str, Any]:
        return self.audio.list_devices()

    def _live_camera_stats(self) -> dict[str, Any]:
        with self._lock:
            enabled = bool(self.video_enabled)
            calibrating = bool(self.calibrating)
            events = list(self.tracker.events)

        if not enabled:
            return {
                "enabled": False,
                "calibrating": False,
                "eye_contact_pct": None,
                "composed_pct": None,
            }

        post_gaze = [
            e["value"]
            for e in events
            if e.get("type") == "gaze_state"
            and isinstance(e.get("value"), dict)
            and not e["value"].get("calibrating")
        ]
        eye_contact_pct = (
            round((sum(1 for g in post_gaze if not g.get("away")) / len(post_gaze)) * 100)
            if post_gaze
            else None
        )

        reliable_expr = [
            e["value"]
            for e in events
            if e.get("type") == "expression_state"
            and isinstance(e.get("value"), dict)
            and not e["value"].get("calibrating")
            and e["value"].get("pose_reliable") is not False
        ]
        composed_pct = (
            round(
                (sum(1 for e in reliable_expr if e.get("state") in ("smile", "neutral")) / len(reliable_expr))
                * 100
            )
            if reliable_expr
            else None
        )

        return {
            "enabled": True,
            "calibrating": calibrating,
            "eye_contact_pct": eye_contact_pct,
            "composed_pct": composed_pct,
        }

    def audio_state(self) -> dict[str, Any]:
        with self._lock:
            turn_start_ms = self._live_turn_audio_start_ms
        res = self.audio.poll(turn_start_ms=turn_start_ms)
        res["camera"] = self._live_camera_stats()
        return res

    def push_audio_chunk(self, pcm_bytes: bytes, tts_playing: bool = False) -> dict[str, Any]:
        ok = self.audio.push_browser_audio(pcm_bytes, tts_playing=tts_playing)
        return {"ok": True, "accepted": ok}

    def start_session(
        self,
        voice_enabled: bool = False,
        segment: str = "Free practice",
        observing: bool = True,
        audio_enabled: bool = True,
        device: int | None = None,
        tts: str = DEFAULT_VOICE_ID,
        whisper_model: str | None = None,
        audio_mode: str = "browser",
        wav_path: str | None = None,
        video_enabled: bool = True,
        context: str = "",
        resume_text: str = "",
        key_terms: str = "",
        interviewer_voice: bool = True,
        spoken_delivery_cues: bool = True,
        cue_timing: str = "natural",
        auto_calibrate_frames: int = 12,
        mode: str = "adaptive",
        llm_provider: str | None = None,
    ) -> dict[str, Any]:
        self.audio.stop(export_transcript=False)

        _, rel_out_dir = self._session_out_dir()
        audio_features_rel = f"{rel_out_dir}/audio_features.json"

        with self._lock:
            effective_resume = resume_text or self.resume_text

        audio_start_res = None
        if audio_enabled and self.audio.is_available(mode=audio_mode):
            audio_start_res = self.audio.start(
                device=device,
                tts=tts or DEFAULT_VOICE_ID,
                whisper_model=whisper_model,
                mode=audio_mode,
                wav_path=wav_path,
                interviewer_voice=bool(interviewer_voice),
                spoken_delivery_cues=bool(spoken_delivery_cues),
                cue_timing=str(cue_timing or "natural"),
                role=str(context or ""),
                resume_text=str(effective_resume or ""),
                key_terms=str(key_terms or ""),
                output_path=audio_features_rel,
            )

        with self._lock:
            self._stop_voice()
            self._reset_pipeline_state()
            self.coach = FeedbackEngine()
            self.ratings = RatingAggregator()
            self.tracker.reset()
            self.tracker.auto_calibrate_frames = (
                int(auto_calibrate_frames) if auto_calibrate_frames is not None else None
            )
            self.t0 = time.time()
            self.calibrating = True
            self.observing = bool(observing)
            self._suppress_frame_autostart = False
            self.active = True
            self.video_enabled = bool(video_enabled)
            self.session_mode = "free" if str(mode or "").strip().lower() == "free" else "adaptive"
            self.audio_active = bool(audio_start_res and audio_start_res.get("ok"))
            self.session_context = str(context or "").strip()
            self.key_terms = str(key_terms or "").strip()
            if resume_text:
                self.resume_text = str(resume_text)[:1800]
            self.interviewer_voice = bool(interviewer_voice)
            self.voice_id = str(tts or DEFAULT_VOICE_ID)
            if llm_provider is not None:
                self.llm_provider = normalize_llm_provider(llm_provider)
            self.turns = []
            self.active_turn = None
            self._live_turn_audio_start_ms = None
            self.last_tips_check = 0
            self.outfit_checked_at_ms = -999999
            self.last_outfit = None
            self.pending_events = []
            self.last_frame = None
            self.last_face = None
            self.last_mp = None
            self.current_segment = str(segment or "Free practice")
            self.segment_history = [(0, self.current_segment)]
            use_legacy_voice = bool(voice_enabled) and not self.audio_active and not audio_enabled
            self.modes["voice"] = use_legacy_voice
            voice_started = self._start_voice() if use_legacy_voice else False
            return {
                "ok": True,
                "active": True,
                "calibrating": True,
                "observing": self.observing,
                "segment": self.current_segment,
                "mode": self.session_mode,
                "video_enabled": self.video_enabled,
                "audio": audio_start_res,
                "audio_active": self.audio_active,
                "voice_active": voice_started,
                "voice_id": self.voice_id,
                "modes": dict(self.modes),
            }

    def set_segment(self, segment: str | None, observing: bool | None = None) -> dict[str, Any]:
        with self._lock:
            name = str(segment or "").strip()
            if not name:
                return {"ok": False, "error": "Missing segment name"}
            t_ms = int((time.time() - self.t0) * 1000) if self.active else 0
            if observing is not None:
                self.observing = bool(observing)
            if name != self.current_segment:
                self.current_segment = name
                if self.active:
                    self.segment_history.append((max(0, t_ms), name))
            return {
                "ok": True,
                "segment": self.current_segment,
                "observing": self.observing,
                "t_ms": max(0, t_ms),
            }

    def end_calibration(self, observing: bool = True) -> dict[str, Any]:
        with self._lock:
            if not self.active:
                return {"ok": False, "error": "No active session"}
            cal_info = self.tracker.end_calibration()
            if self.calibrating:
                self.pipeline.end_calibration()
                self.calibrating = False
            self.observing = bool(observing)
            if self.voice is not None and not self.voice.calibrated and len(self.voice.energy_samples) >= 5:
                self.voice.energy_baseline = float(np.mean(self.voice.energy_samples)) or 1e-4
                self.voice.calibrated = True
            return {
                "ok": True,
                "calibrating": False,
                "observing": self.observing,
                "adapted": cal_info["adapted"],
                "calibration_frames": cal_info["frames"],
                "personal": cal_info["baseline"],
            }

    def set_modes(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for k in ("expression", "gaze", "distress", "outfit", "voice"):
                if k in patch:
                    self.modes[k] = bool(patch[k])
            if "voice" in patch and self.active:
                if self.modes["voice"] and self.voice is None:
                    self._start_voice()
                elif not self.modes["voice"] and self.voice is not None:
                    self._stop_voice()
            return {"ok": True, "modes": dict(self.modes), "voice_active": self.voice is not None}

    def _ensure_video_session_started_locked(
        self,
        segment: str | None,
        observing: bool | None,
    ) -> bool:
        if self.active:
            return True
        if self._suppress_frame_autostart:
            return False
        self._reset_pipeline_state()
        self.coach = FeedbackEngine()
        self.ratings = RatingAggregator()
        self.tracker.reset()
        self.t0 = time.time()
        self.calibrating = True
        self.observing = bool(observing) if observing is not None else False
        self.active = True
        self.last_tips_check = 0
        self.outfit_checked_at_ms = -999999
        self.pending_events = []
        self.current_segment = str(segment or "Practice")
        self.segment_history = [(0, self.current_segment)]
        if self.modes.get("voice", True):
            self._start_voice()
        return True

    def _process_coach_event_locked(self, e: dict[str, Any], now_s: float) -> None:
        # video/coach.py GAZE_TIPS only defines "left" and "right", whereas
        # CalibratedSignalTracker can emit "down", "up", or "off-frame".
        if e.get("type") == "looking_away":
            val = e.get("value") or {}
            direction = str(val.get("direction") or "")
            if direction not in ("left", "right"):
                dur = float(val.get("duration_s") or 0.0)
                msg = (
                    "Center yourself in frame"
                    if direction == "off-frame"
                    else f"Eyes back to the camera - you looked {direction} for {dur:.1f}s"
                )
                self.coach._add_nudge(e.get("t_ms", 0), "gaze", msg, 0.5 if dur < 3 else 0.7)
                return
        self.coach.process(e, now_s)
        self.coach.reinforce(e, now_s)

    def _drain_coach_events_locked(self, events_slice: list[dict[str, Any]], t_ms: int) -> int:
        outfit_focus = (
            self.modes["outfit"]
            and self.outfit_checked_at_ms >= 0
            and (t_ms - self.outfit_checked_at_ms) < self.OUTFIT_FOCUS_MS
        )
        now_s = t_ms / 1000.0
        for e in events_slice:
            if e["type"] in ("looking_away", "gaze_state") and not self.modes["gaze"]:
                continue
            if e["type"] in ("distress_level", "distress_alarm") and not self.modes["distress"]:
                continue
            if e["type"] == "voice_state" and not self.modes["voice"]:
                continue
            self.ratings.update(e["type"], e["value"])
            if self.modes["expression"] and not outfit_focus:
                self._process_coach_event_locked(e, now_s)
            elif self.modes["expression"] and outfit_focus:
                self.pending_events.append((e, now_s))

        if not outfit_focus and self.pending_events and self.outfit_checked_at_ms >= 0:
            for e, e_s in self.pending_events:
                self._process_coach_event_locked(e, e_s)
            self.pending_events = []

        return self._outfit_focus_remaining_s(t_ms)

    def _build_frame_response_locked(
        self,
        t_ms: int,
        cal_snap: dict[str, Any],
        face_detected: bool,
        focus_rem: int,
    ) -> dict[str, Any]:
        latest = self._latest_events_snapshot()
        return {
            "ok": True,
            "t_ms": t_ms,
            "segment": self.current_segment,
            "calibrating": self.calibrating,
            "observing": self.observing,
            "adapted": cal_snap["adapted"],
            "calibration_frames": cal_snap.get("samples", 0),
            "face_detected": face_detected,
            "expression": cal_snap["expression"] if self.modes["expression"] else None,
            "gaze": cal_snap["gaze"] if self.modes["gaze"] else None,
            "distress": latest.get("distress_level") if self.modes["distress"] else None,
            "voice": latest.get("voice_state") if self.modes["voice"] else None,
            "voice_active": self.voice is not None,
            "outfit": self.last_outfit if self.modes["outfit"] else None,
            "outfit_focus_remaining_s": focus_rem,
            "latest_nudge": self._pick_nudge(focus_rem > 0),
            "tips": self.coach.tips[-5:],
            "report": self.ratings.report(),
            "modes": dict(self.modes),
        }

    def process_frame(
        self,
        jpeg_bytes: bytes,
        segment: str | None = None,
        observing: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if not self._ensure_video_session_started_locked(segment, observing):
                return {"ok": True, "active": False, "ignored": True}

            frame = _decode_jpeg(jpeg_bytes)
            if frame is None:
                return {"ok": False, "error": "Invalid JPEG frame"}

            t_ms = int((time.time() - self.t0) * 1000)
            if observing is not None:
                self.observing = bool(observing)
            if segment and segment != self.current_segment:
                self.current_segment = str(segment)
                self.segment_history.append((max(0, t_ms), self.current_segment))
            face, mp_result = self.shared.detect_face_and_mp(frame)
            self.last_frame = frame
            self.last_face = face
            self.last_mp = mp_result

            cal_snap = self.tracker.observe(mp_result, t_ms, observing=self.observing)
            if self.calibrating and not cal_snap["calibrating"]:
                self.calibrating = False
                self.pipeline.end_calibration()
            self.pipeline.process_frame(frame, face, None, t_ms, mp_result=mp_result)

            if self.modes["voice"] and self.voice is not None:
                vs = self.voice.state()
                if vs and not vs.get("calibrating"):
                    self.ratings.update("voice_state", vs)
                    self.pipeline.emit(t_ms, "voice_state", vs)

            focus_rem = self._drain_coach_events_locked(self.pipeline.events[self.last_tips_check:], t_ms)
            self.last_tips_check = len(self.pipeline.events)
            return self._build_frame_response_locked(
                t_ms,
                cal_snap,
                face is not None or cal_snap["face_detected"],
                focus_rem,
            )

    def process_signals(
        self,
        mp_result: dict[str, Any] | None,
        segment: str | None = None,
        observing: bool | None = None,
    ) -> dict[str, Any]:
        """Process pre-extracted browser MediaPipe signals without JPEG decoding."""
        with self._lock:
            if not self._ensure_video_session_started_locked(segment, observing):
                return {"ok": True, "active": False, "ignored": True}

            t_ms = int((time.time() - self.t0) * 1000)
            if observing is not None:
                self.observing = bool(observing)
            if segment and segment != self.current_segment:
                self.current_segment = str(segment)
                self.segment_history.append((max(0, t_ms), self.current_segment))

            self.last_mp = mp_result
            prev_tracker_len = len(self.tracker.events)
            cal_snap = self.tracker.observe(mp_result, t_ms, observing=self.observing)
            if self.calibrating and not cal_snap["calibrating"]:
                self.calibrating = False
                self.pipeline.end_calibration()

            if self.modes["voice"] and self.voice is not None:
                vs = self.voice.state()
                if vs and not vs.get("calibrating"):
                    self.ratings.update("voice_state", vs)

            focus_rem = self._drain_coach_events_locked(self.tracker.events[prev_tracker_len:], t_ms)
            return self._build_frame_response_locked(
                t_ms,
                cal_snap,
                bool(cal_snap["face_detected"]),
                focus_rem,
            )

    def run_outfit_check(self, jpeg_bytes: bytes | None = None, content_type: str = "") -> dict[str, Any]:
        with self._lock:
            t_ms = int((time.time() - self.t0) * 1000) if self.active else 0
            if jpeg_bytes:
                frame = _decode_jpeg(jpeg_bytes, content_type)
                if frame is None:
                    return {"ok": False, "error": "Invalid image for outfit check"}
                face, mp_result = self.shared.detect_face_and_mp(frame)
            else:
                frame, face, mp_result = self.last_frame, self.last_face, self.last_mp

            if frame is None or face is None:
                return {
                    "ok": False,
                    "error": "No face detected — center yourself in frame and try again.",
                }

            outfit = self.shared.analyze_outfit(self.pipeline, frame, face, mp_result=mp_result)
            if not outfit:
                return {
                    "ok": False,
                    "error": "Torso not visible — sit slightly further back and try again.",
                }

            self.modes["outfit"] = True
            self.last_outfit = outfit
            self.outfit_checked_at_ms = t_ms
            self.ratings.update("outfit_rating", outfit)
            new_tips = self.coach.outfit_feedback(outfit, t_ms)
            for tip in new_tips:
                self.coach.tips.append(tip)
                self.coach._add_nudge(
                    t_ms,
                    "outfit_" + tip["trigger"],
                    tip["feedback_payload"]["nudge"],
                    tip.get("severity", 0.5),
                )
            return {
                "ok": True,
                "outfit": outfit,
                "first_impression": summarize_first_impression(outfit),
                "tips": new_tips,
                "latest_nudge": self._pick_nudge(True),
                "outfit_focus_remaining_s": int(self.OUTFIT_FOCUS_MS // 1000),
                "report": self.ratings.report(),
            }

    def parse_resume(self, raw_bytes: bytes | None = None, filename: str = "", pasted_text: str = "") -> dict[str, Any]:
        text = extract_resume_text(raw_bytes=raw_bytes, filename=filename, pasted_text=pasted_text)
        with self._lock:
            self.resume_text = text
        preview = (text[:160] + "...") if len(text) > 160 else text
        return {"ok": True, "text": text, "chars": len(text), "preview": preview}

    def plan_interview(
        self,
        role: str = "",
        resume_text: str = "",
        count: int = 3,
        voice_id: str = DEFAULT_VOICE_ID,
        focus: str = "mixed",
        avoid_questions: list[str] | None = None,
        llm_provider: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            stored_resume = self.resume_text
            effective_voice = voice_id or self.voice_id or DEFAULT_VOICE_ID
            if llm_provider is not None:
                self.llm_provider = normalize_llm_provider(llm_provider)
            effective_provider = self.llm_provider
        res = generate_interview_plan(
            role=role,
            resume_text=resume_text or stored_resume,
            count=count,
            focus=focus,
            avoid_questions=avoid_questions,
            llm_provider=effective_provider,
        )
        if res.get("questions"):
            self.tts_engine.prewarm_texts(list(res["questions"]), voice_id=effective_voice)
        return {"ok": True, **res}

    def speak_question(self, text: str = "") -> dict[str, Any]:
        with self._lock:
            voice_on = self.interviewer_voice
        if not voice_on:
            return {"ok": True, "spoken": False}
        spoken = self.audio.speak_interviewer(text)
        return {"ok": True, "spoken": spoken}

    def turn_start(
        self,
        question: str = "",
        is_followup: bool = False,
        turn_index: int = 0,
        followup_index: int = 0,
        segment: str = "",
    ) -> dict[str, Any]:
        audio_ms = self.audio.current_t_ms()
        with self._lock:
            role_ctx = self.session_context
            resume_ctx = self.resume_text
            terms_ctx = self.key_terms
            fu_idx = max(0, int(followup_index or 0)) if is_followup else 0
            video_ms = int((time.time() - self.t0) * 1000) if self.active else 0
            if segment:
                seg_name = str(segment)
            elif self.session_mode == "free":
                seg_name = f"Free practice · Follow-up {fu_idx + 1}" if is_followup else "Free practice · Opening pitch"
            else:
                seg_name = f"Follow-up {int(turn_index) + 1}" if is_followup else f"Question {int(turn_index) + 1}"
            if seg_name != self.current_segment:
                self.current_segment = seg_name
                if self.active:
                    self.segment_history.append((max(0, video_ms), seg_name))
            self.active_turn = {
                "question": str(question or ""),
                "is_followup": bool(is_followup),
                "turn_index": int(turn_index),
                "followup_index": fu_idx,
                "audio_start_ms": audio_ms,
                "video_start_ms": max(0, video_ms),
            }
            self._live_turn_audio_start_ms = audio_ms
        self.audio.begin_turn_capture(audio_ms)
        self.audio.update_stt_context(
            role=role_ctx,
            resume_text=resume_ctx,
            question=str(question or ""),
            key_terms=terms_ctx,
        )
        return {"ok": True, "audio_start_ms": audio_ms, "segment": seg_name}

    def _video_turn_slice(self, start_ms: int, end_ms: int) -> int | None:
        with self._lock:
            if not self.video_enabled:
                return None
            gaze_frames = [
                e["value"]
                for e in self.tracker.events
                if e.get("type") == "gaze_state"
                and start_ms <= int(e.get("t_ms", 0)) <= end_ms
                and not e.get("value", {}).get("calibrating")
            ]
        if not gaze_frames:
            return None
        ok_cnt = sum(1 for g in gaze_frames if not g.get("away"))
        return round((ok_cnt / len(gaze_frames)) * 100)

    def _build_thread_history(
        self,
        t_idx: int,
        *,
        before_followup_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Build ordered thread history (opening + prior answered follow-ups). Caller must hold self._lock."""
        turn = next((r for r in self.turns if r.get("turn_index") == t_idx), None)
        if not turn:
            return []
        history: list[dict[str, Any]] = []
        root_ans = str(turn.get("answer_text") or "").strip()
        if turn.get("question") or root_ans:
            history.append(
                {
                    "question": str(turn.get("question") or ""),
                    "answer_text": root_ans,
                }
            )
        raw_fus = turn.get("followups") or []
        ordered_fus = sorted(
            (fu for fu in raw_fus if isinstance(fu, dict)),
            key=lambda fu: int(fu.get("followup_index", 0)),
        )
        for fu in ordered_fus:
            idx = int(fu.get("followup_index", 0))
            if before_followup_index is not None and idx >= before_followup_index:
                continue
            ans = str(fu.get("answer_text") or "").strip()
            if not ans:
                continue
            history.append(
                {
                    "question": str(fu.get("question") or ""),
                    "answer_text": ans,
                }
            )
        return history

    def _evaluate_and_record_turn(
        self,
        *,
        q_text: str,
        followup_flag: bool,
        t_idx: int,
        followup_index: int = 0,
        audio_start: int,
        audio_end: int | None = None,
        video_start: int,
        video_end: int,
        role: str,
        clean_words: list[Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        audio_slice = self.audio.get_turn_slice(
            audio_start,
            end_ms=audio_end,
            clean_words=clean_words,
        )
        eye_pct = self._video_turn_slice(video_start, video_end)
        delivery = {
            "wpm": audio_slice["wpm"],
            "fillers_count": audio_slice["fillers_count"],
            "longest_pause_ms": audio_slice["longest_pause_ms"],
            "eye_contact_pct": eye_pct,
            # Quotable evidence so feedback can point at the exact moment, not just a count.
            "filler_breakdown": audio_slice.get("filler_breakdown") or {},
            "filler_example": audio_slice.get("filler_example") or "",
            "pause_before": audio_slice.get("pause_before") or "",
            "pause_after": audio_slice.get("pause_after") or "",
        }
        fu_idx = max(0, int(followup_index or 0)) if followup_flag else 0
        with self._lock:
            session_mode = self.session_mode
            llm_provider = self.llm_provider
            thread_history = (
                self._build_thread_history(t_idx, before_followup_index=fu_idx)
                if followup_flag
                else []
            )

        fb = evaluate_answer_fast(
            question=q_text,
            answer_text=audio_slice["answer_text"],
            delivery=delivery,
            role=role,
            is_followup=followup_flag,
            session_mode=session_mode,
            followup_index=fu_idx,
            thread_history=thread_history,
            llm_provider=llm_provider,
        )

        with self._lock:
            match_idx = next(
                (i for i, r in enumerate(self.turns) if r.get("turn_index") == t_idx),
                None,
            )
            if followup_flag and match_idx is not None:
                turn_rec = self.turns[match_idx]
                followups = turn_rec.setdefault("followups", [])
                ans_clean = str(audio_slice.get("answer_text") or "").strip()
                if ans_clean:
                    fu_entry = {
                        "followup_index": fu_idx,
                        "question": q_text,
                        "answer_text": audio_slice["answer_text"],
                        "delivery": delivery,
                        "feedback": fb,
                    }
                    existing_slot = next(
                        (i for i, item in enumerate(followups) if int(item.get("followup_index", -1)) == fu_idx),
                        None,
                    )
                    if existing_slot is not None:
                        followups[existing_slot] = fu_entry
                    else:
                        followups.append(fu_entry)
                        followups.sort(key=lambda item: int(item.get("followup_index", 0)))
                    turn_rec["followup_answer"] = followups[0]["answer_text"]
                    turn_rec["followup_feedback"] = followups[0]["feedback"]
                turn_rec["followup_question"] = fb.get("followup_question") or q_text
            else:
                record = {
                    "turn_index": t_idx,
                    "question": q_text,
                    "answer_text": audio_slice["answer_text"],
                    "delivery": delivery,
                    "feedback": fb,
                    "followups": [],
                    "followup_question": fb.get("followup_question", ""),
                    "followup_answer": "",
                }
                if match_idx is not None:
                    self.turns[match_idx] = record
                else:
                    self.turns.append(record)

        return audio_slice, delivery, fb

    def turn_finish(
        self,
        question: str = "",
        is_followup: bool = False,
        turn_index: int = 0,
        followup_index: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            active = self.active_turn or {}
            q_text = str(question or active.get("question") or "")
            followup_flag = bool(is_followup or active.get("is_followup"))
            t_idx = int(active.get("turn_index", turn_index))
            raw_fu_idx = active.get("followup_index", 0) if followup_index is None else followup_index
            fu_idx = max(0, int(raw_fu_idx or 0)) if followup_flag else 0
            audio_start = int(active.get("audio_start_ms", 0))
            video_start = int(active.get("video_start_ms", 0))
            video_end = int((time.time() - self.t0) * 1000) if self.active else video_start
            role = self.session_context
            self.active_turn = None

        running = bool(self.audio_active or self.audio.is_running)
        audio_end = None
        clean_words: list[Any] | None = None
        if running:
            if self.audio._mode == "browser":
                audio_end = self.audio.drain_browser_audio(0.4)
                clean_words, _, clean_end = self.audio.transcribe_turn_buffer()
                if clean_words is not None:
                    pipeline = self.audio._pipeline
                    if pipeline is not None and hasattr(pipeline.stt, "replace_turn_words"):
                        pipeline.stt.replace_turn_words(audio_start, clean_end, clean_words)
                    if audio_end > clean_end + 1000:
                        # Turn exceeded buffered PCM cap: keep streaming words past clean_end too.
                        clean_words = None
                    else:
                        audio_end = max(audio_end, clean_end)
                else:
                    audio_end = self.audio.wait_for_stt_flush(4.5)
            else:
                audio_end = self.audio.wait_for_stt_flush(6.5)

        audio_slice, delivery, fb = self._evaluate_and_record_turn(
            q_text=q_text,
            followup_flag=followup_flag,
            t_idx=t_idx,
            followup_index=fu_idx,
            audio_start=audio_start,
            audio_end=audio_end,
            video_start=video_start,
            video_end=video_end,
            role=role,
            clean_words=clean_words,
        )
        with self._lock:
            voice_on = self.interviewer_voice
            vid = self.voice_id
        if voice_on:
            warm_lines = [
                line
                for line in (
                    str(fb.get("spoken_response") or "").strip(),
                    str(fb.get("followup_question") or "").strip(),
                )
                if line
            ]
            if warm_lines:
                self.tts_engine.prewarm_texts(warm_lines, voice_id=vid)
        return {
            "ok": True,
            "answer_text": audio_slice["answer_text"],
            "word_count": audio_slice["word_count"],
            "delivery": delivery,
            "feedback": fb,
            "is_followup": followup_flag,
            "followup_index": fu_idx,
        }

    def end_session(self) -> dict[str, Any]:
        # Auto-finalize an open answer turn before stopping audio so clicking End mid-answer keeps the turn.
        with self._lock:
            pending_turn = dict(self.active_turn) if self.active_turn else None
            self.active_turn = None
            role_snapshot = self.session_context
            session_mode_snapshot = self.session_mode
            audio_running = bool(self.audio_active or self.audio.is_running)
            session_active = self.active
            video_end_now = int((time.time() - self.t0) * 1000) if session_active else 0

        if pending_turn and audio_running:
            audio_end_now = self.audio.wait_for_stt_flush(2.5)
            preview_slice = self.audio.get_turn_slice(int(pending_turn.get("audio_start_ms", 0)), end_ms=audio_end_now)
            if preview_slice["word_count"] > 0 or (not pending_turn.get("is_followup") and not self.turns):
                self._evaluate_and_record_turn(
                    q_text=str(pending_turn.get("question") or ""),
                    followup_flag=bool(pending_turn.get("is_followup")),
                    t_idx=int(pending_turn.get("turn_index", 0)),
                    followup_index=int(pending_turn.get("followup_index", 0)),
                    audio_start=int(pending_turn.get("audio_start_ms", 0)),
                    audio_end=audio_end_now,
                    video_start=int(pending_turn.get("video_start_ms", 0)),
                    video_end=video_end_now,
                    role=role_snapshot,
                )

        session_out_abs, rel_dir = self._session_out_dir()
        audio_res = None
        if audio_running:
            audio_res = self.audio.stop(
                export_transcript=True,
                transcript_output_path=os.path.join(session_out_abs, "transcript.json"),
            )

        with self._lock:
            if self.tracker.calibrating:
                self.tracker.end_calibration()
            if self.calibrating and len(self.pipeline.events) > 0:
                self.pipeline.end_calibration()
            self.calibrating = False
            self.observing = False
            self._stop_voice()
            duration_ms = int((time.time() - self.t0) * 1000) if self.active else 0
            self.tracker.finalize(duration_ms)
            report = self.ratings.report()
            video_enabled = self.video_enabled
            session_context = self.session_context
            has_video = video_enabled and (
                len(self.tracker.events) > 0 or self.last_outfit is not None
            )
            tracker_events = list(self.tracker.events)
            segment_history = list(self.segment_history)
            last_outfit = self.last_outfit
            voice_states = list(self.ratings.voice_states)
            pipeline_events = list(self.pipeline.events)
            coach_tips = list(self.coach.tips)
            coach_nudges = list(self.coach.nudges)
            turns_snapshot = list(self.turns)
            resume_snapshot = self.resume_text
            llm_provider_snapshot = self.llm_provider
            self.active = False
            self.audio_active = False
            self._suppress_frame_autostart = True

        review = None
        anomalies: list[dict[str, Any]] = []
        saved_files: list[str] = []
        os.makedirs(session_out_abs, exist_ok=True)
        if has_video:
            review, anomalies = build_interviewer_review(
                events=tracker_events,
                segments=segment_history,
                outfit=last_outfit,
                voice_states=voice_states,
                duration_ms=duration_ms,
                use_llm=True,
                llm_provider=llm_provider_snapshot,
            )
            with open(os.path.join(session_out_abs, "video_features.json"), "w", encoding="utf-8") as f:
                json.dump(pipeline_events or tracker_events, f, indent=2, ensure_ascii=False, default=_json_default)
            with open(os.path.join(session_out_abs, "video_feedback.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "tips": coach_tips,
                        "instant_nudges": coach_nudges,
                        "rating_report": report,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                    default=_json_default,
                )
            with open(os.path.join(session_out_abs, "video_anomalies.json"), "w", encoding="utf-8") as f:
                json.dump(anomalies, f, indent=2, ensure_ascii=False, default=_json_default)
            with open(os.path.join(session_out_abs, "video_review.json"), "w", encoding="utf-8") as f:
                json.dump(review, f, indent=2, ensure_ascii=False, default=_json_default)
            saved_files.extend(
                [
                    f"{rel_dir}/video_features.json",
                    f"{rel_dir}/video_feedback.json",
                    f"{rel_dir}/video_anomalies.json",
                    f"{rel_dir}/video_review.json",
                ]
            )

        diagnosis = None
        audio_json = os.path.join(session_out_abs, "audio_features.json")
        transcript_json = os.path.join(session_out_abs, "transcript.json")
        video_anom_json = os.path.join(session_out_abs, "video_anomalies.json") if has_video else None
        diag_json = os.path.join(session_out_abs, "diagnosis.json")
        if run_ai_fusion_pipeline is not None and audio_res is not None and os.path.exists(transcript_json):
            try:
                diagnosis = run_ai_fusion_pipeline(
                    audio_path=audio_json,
                    transcript_path=transcript_json,
                    video_path=video_anom_json,
                    output_path=diag_json,
                    context_text=session_context,
                    warmup_ms=0,
                    offline=False,
                )
                saved_files.extend(
                    [f"{rel_dir}/audio_features.json", f"{rel_dir}/transcript.json", f"{rel_dir}/diagnosis.json"]
                )
            except Exception:
                try:
                    diagnosis = run_ai_fusion_pipeline(
                        audio_path=audio_json,
                        transcript_path=transcript_json,
                        video_path=video_anom_json,
                        output_path=diag_json,
                        context_text=session_context,
                        warmup_ms=0,
                        offline=True,
                    )
                    saved_files.extend(
                        [f"{rel_dir}/audio_features.json", f"{rel_dir}/transcript.json", f"{rel_dir}/diagnosis.json"]
                    )
                except Exception:
                    diagnosis = None

        debrief = None
        if turns_snapshot:
            try:
                debrief = build_full_debrief(
                    turns=turns_snapshot,
                    role=role_snapshot,
                    resume_text=resume_snapshot,
                    audio_summary=audio_res,
                    video_review=review,
                    session_mode=session_mode_snapshot,
                    llm_provider=llm_provider_snapshot,
                )
                with open(os.path.join(session_out_abs, "interview_debrief.json"), "w", encoding="utf-8") as f:
                    json.dump(debrief, f, indent=2, ensure_ascii=False, default=_json_default)
                saved_files.append(f"{rel_dir}/interview_debrief.json")
            except Exception:
                debrief = None

        self._cleanup_session_out_dir()

        return {
            "ok": True,
            "debrief": debrief,
            "audio": audio_res,
            "diagnosis": diagnosis,
            "review": review,
            "anomalies": anomalies,
            "report": report,
            "saved_files": sorted(set(saved_files)),
        }

    def discard_session(self) -> dict[str, Any]:
        """Stop audio, video, and voice immediately without running LLM debrief."""
        try:
            self.audio.stop(export_transcript=False)
        except Exception:
            pass
        with self._lock:
            self._stop_voice()
            self.active = False
            self.audio_active = False
            self.calibrating = False
            self.observing = False
            self._suppress_frame_autostart = True
            self.active_turn = None
            self.turns = []
            self.pending_events = []
        try:
            self._cleanup_session_out_dir()
        except Exception:
            pass
        return {"ok": True, "discarded": True}

    def shutdown(self) -> None:
        try:
            self.audio.stop(export_transcript=False)
        except Exception:
            pass
        with self._lock:
            self._stop_voice()
        try:
            self._cleanup_session_out_dir()
        except Exception:
            pass


class SessionManager:
    """Isolated per-user CoachSession registry with idle TTL cleanup."""

    IDLE_TTL_S = 1800.0
    MAX_SESSIONS = 24

    def __init__(self, shared: SharedVideoModels | None = None) -> None:
        self._shared = shared
        self._lock = threading.Lock()
        self._sessions: dict[str, CoachSession] = {}
        self._last_seen: dict[str, float] = {}

    @property
    def shared(self) -> SharedVideoModels:
        if self._shared is None:
            self._shared = get_shared_models()
        return self._shared

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def active_audio_count(self, exclude_session_id: str | None = None) -> int:
        excluded = _sanitize_session_id(exclude_session_id) if exclude_session_id else None
        with self._lock:
            return sum(
                1
                for key, sess in self._sessions.items()
                if key != excluded and (sess.audio_active or sess.audio.is_running)
            )

    def health_probe(self) -> dict[str, Any]:
        tts_status = get_tts_engine().status()
        shared = self.shared
        has_outfit_fn = getattr(shared, "has_outfit_detector", None)
        if callable(has_outfit_fn):
            garment_ok = bool(has_outfit_fn())
        else:
            garments = getattr(shared.outfit, "garments", None)
            garment_ok = bool(garments and getattr(garments, "detector", None) is not None)
        return {
            "ok": True,
            "engine": "mediapipe" if shared.mp is not None else "haar_fallback",
            "garment_detector": garment_ok,
            "voice_available": shared.voice_available,
            "audio_available": AudioSessionRunner().is_available(mode="browser"),
            "audio_running": False,
            "ai_ready": is_gemini_configured(),
            "llm_providers": {
                "ilmu": is_ilmu_configured(),
                "gemini": is_gemini_key_configured(),
            },
            "default_llm_provider": "ilmu" if is_ilmu_configured() else "gemini",
            "tts_ready": tts_status["ready"],
            "tts_loading": tts_status["loading"],
            "default_voice": tts_status["default_voice"],
            "active": False,
            "calibrating": False,
            "modes": {
                "expression": True,
                "gaze": True,
                "distress": True,
                "outfit": True,
                "voice": False,
            },
            "active_sessions": self.count(),
        }

    def get(self, raw_session_id: str | None) -> CoachSession:
        sid = _sanitize_session_id(raw_session_id)
        now = time.monotonic()
        expired: list[CoachSession] = []
        with self._lock:
            for key, seen in list(self._last_seen.items()):
                if key != sid and (now - seen) > self.IDLE_TTL_S:
                    sess = self._sessions.pop(key, None)
                    self._last_seen.pop(key, None)
                    if sess is not None:
                        expired.append(sess)

            if sid not in self._sessions:
                while len(self._sessions) >= self.MAX_SESSIONS:
                    oldest_key = min(self._last_seen, key=lambda k: self._last_seen[k])
                    sess = self._sessions.pop(oldest_key, None)
                    self._last_seen.pop(oldest_key, None)
                    if sess is not None:
                        expired.append(sess)
                self._sessions[sid] = CoachSession(session_id=sid, shared=self.shared)

            self._last_seen[sid] = now
            target = self._sessions[sid]

        for s in expired:
            s.shutdown()
        return target

    def shutdown_all(self) -> None:
        with self._lock:
            items = list(self._sessions.values())
            self._sessions.clear()
            self._last_seen.clear()
        for s in items:
            s.shutdown()


class _PayloadTooLargeError(Exception):
    pass


class _SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter with bounded key memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic()
        cutoff = now - window_s
        with self._lock:
            if len(self._buckets) > 512:
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for k in stale:
                    self._buckets.pop(k, None)
            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                return False
            dq.append(now)
            return True


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def create_app(
    *,
    warmup_models: bool = True,
    shared_models: SharedVideoModels | None = None,
) -> FastAPI:
    manager = SessionManager(shared=shared_models)
    rate_limiter = _SlidingWindowRateLimiter()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if warmup_models:
            get_shared_models()
            get_tts_engine().start_background_warmup()
        try:
            yield
        finally:
            manager.shutdown_all()

    app = FastAPI(title="Unpause Practice Backend", lifespan=lifespan)

    @app.middleware("http")
    async def _security_and_rate_limit(request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)

        max_bytes = _env_int("UNPAUSE_MAX_BODY_BYTES", 10 * 1024 * 1024)
        content_len_hdr = request.headers.get("content-length")
        if max_bytes > 0 and content_len_hdr:
            try:
                if int(content_len_hdr) > max_bytes:
                    return _json_response({"ok": False, "error": "Request payload too large."}, status_code=413)
            except ValueError:
                pass

        expected_token = (os.getenv("UNPAUSE_INTERNAL_TOKEN") or "").strip()
        if expected_token and request.url.path != "/health":
            provided = (request.headers.get("x-internal-token") or "").strip()
            if not hmac.compare_digest(provided, expected_token):
                return _json_response({"ok": False, "error": "Unauthorized"}, status_code=401)

        forwarded_for = (request.headers.get("x-forwarded-for") or "").strip()
        if forwarded_for:
            client_ip = forwarded_for.split(",", 1)[0].strip() or "unknown"
        elif request.client and request.client.host:
            client_ip = request.client.host
        else:
            client_ip = "unknown"

        # Attribute usage to the signed-in user when the Next.js proxy forwards identity.
        user_id = (request.headers.get("x-user-id") or "").strip() or None

        path = request.url.path
        if path in ("/frame", "/audio/chunk"):
            # Separate per-session buckets so live camera (~240/min) and 192ms mic PCM
            # (~313/min) never starve each other, plus an IP-wide cap to block session-id rotation.
            sess_key = _sanitize_session_id(request.headers.get("x-session-id") or "anon")
            stream_override = (os.getenv("UNPAUSE_MAX_STREAM_REQ_PER_MIN") or "").strip()
            if path == "/frame":
                default_limit = int(stream_override) if stream_override.isdigit() else 600
                limit = _env_int("UNPAUSE_MAX_FRAME_REQ_PER_MIN", default_limit)
                bucket_key = f"frame:{client_ip}:{sess_key}"
            else:
                default_limit = max(900, int(stream_override)) if stream_override.isdigit() else 900
                limit = _env_int("UNPAUSE_MAX_AUDIO_REQ_PER_MIN", default_limit)
                bucket_key = f"audio:{client_ip}:{sess_key}"
            ip_stream_limit = _env_int("UNPAUSE_MAX_IP_STREAM_REQ_PER_MIN", 1800)
            if not rate_limiter.allow(bucket_key, limit, 60.0) or not rate_limiter.allow(
                f"stream_ip:{client_ip}", ip_stream_limit, 60.0
            ):
                return Response(
                    content=json.dumps(
                        {"ok": False, "error": "Rate limit exceeded. Please wait a moment and try again."}
                    ).encode("utf-8"),
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": "10"},
                )
        elif path == "/session/start":
            limit = _env_int("UNPAUSE_MAX_SESSION_START_PER_MIN", 12)
            if not rate_limiter.allow(f"start:{client_ip}", limit, 60.0):
                return Response(
                    content=json.dumps(
                        {"ok": False, "error": "Too many sessions started. Please wait a moment and try again."}
                    ).encode("utf-8"),
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": "30"},
                )
        elif path == "/session/end":
            limit = _env_int("UNPAUSE_MAX_SESSION_END_PER_MIN", 12)
            if not rate_limiter.allow(f"end:{client_ip}", limit, 60.0):
                return Response(
                    content=json.dumps(
                        {"ok": False, "error": "Rate limit exceeded. Please wait a moment and try again."}
                    ).encode("utf-8"),
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": "30"},
                )
        elif path == "/outfit-check":
            limit = _env_int("UNPAUSE_MAX_OUTFIT_REQ_PER_MIN", 20)
            if not rate_limiter.allow(f"outfit:{client_ip}", limit, 60.0):
                return Response(
                    content=json.dumps(
                        {"ok": False, "error": "Rate limit exceeded. Please wait a moment and try again."}
                    ).encode("utf-8"),
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": "20"},
                )
        elif path in ("/interview/plan", "/interview/turn-finish", "/interview/parse-resume"):
            limit = _env_int("UNPAUSE_MAX_LLM_REQ_PER_MIN", 40)
            if not rate_limiter.allow(f"llm:{client_ip}", limit, 60.0):
                return Response(
                    content=json.dumps(
                        {"ok": False, "error": "Rate limit exceeded. Please wait a moment and try again."}
                    ).encode("utf-8"),
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": "30"},
                )
        elif path == "/tts":
            limit = _env_int("UNPAUSE_MAX_TTS_REQ_PER_MIN", 90)
            if not rate_limiter.allow(f"tts:{client_ip}", limit, 60.0):
                return Response(
                    content=json.dumps(
                        {"ok": False, "error": "Rate limit exceeded. Please wait a moment and try again."}
                    ).encode("utf-8"),
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": "30"},
                )

        return await call_next(request)

    cors_raw = (os.getenv("UNPAUSE_CORS_ORIGINS") or "*").strip()
    origins = [o.strip() for o in cors_raw.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.state.sessions = manager

    def _session_for(request: Request) -> CoachSession:
        return manager.get(request.headers.get("x-session-id"))

    async def _read_raw_body(request: Request) -> bytes:
        raw = await request.body()
        max_bytes = _env_int("UNPAUSE_MAX_BODY_BYTES", 10 * 1024 * 1024)
        if max_bytes > 0 and len(raw) > max_bytes:
            raise _PayloadTooLargeError()
        return raw

    async def _read_json_body(request: Request) -> dict[str, Any]:
        raw = await _read_raw_body(request)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    @app.get("/health")
    def health(request: Request) -> Response:
        if request.headers.get("x-session-id"):
            sess = _session_for(request)
            return _json_response(sess.health(active_sessions=manager.count()))
        return _json_response(manager.health_probe())

    @app.get("/voices")
    def voices() -> JSONResponse:
        return JSONResponse(get_tts_engine().status())

    @app.get("/audio/devices")
    def audio_devices(request: Request) -> Response:
        return _json_response(_session_for(request).audio_devices())

    @app.get("/audio/state")
    def audio_state(request: Request) -> Response:
        return _json_response(_session_for(request).audio_state())

    @app.post("/tts")
    async def tts_synthesize(request: Request) -> Response:
        body = await _read_json_body(request)
        text = str(body.get("text") or "")
        voice = str(body.get("voice") or DEFAULT_VOICE_ID)
        speed = float(body.get("speed") or 1.02)
        eng = get_tts_engine()
        if voice != "device":
            eng.prewarm_cues(voice)
        wav_bytes = await asyncio.to_thread(
            eng.synthesize_wav,
            text=text,
            voice_id=voice,
            speed=speed,
        )
        if wav_bytes:
            return Response(
                content=wav_bytes,
                media_type="audio/wav",
                headers={"Cache-Control": "no-store"},
            )
        return _json_response({"ok": True, "fallback": "browser"})

    @app.post("/audio/chunk")
    async def audio_chunk(request: Request) -> Response:
        raw = await _read_raw_body(request)
        hdr = (request.headers.get("x-tts-playing") or "").strip().lower()
        tts_playing = hdr in ("1", "true", "yes")
        res = _session_for(request).push_audio_chunk(raw, tts_playing=tts_playing)
        return _json_response(res)

    @app.post("/session/start")
    async def session_start(request: Request) -> Response:
        body = await _read_json_body(request)
        if body.get("audio_enabled", True):
            max_audio = _env_int("UNPAUSE_MAX_CONCURRENT_AUDIO_SESSIONS", 8)
            sid = _sanitize_session_id(request.headers.get("x-session-id"))
            if max_audio > 0 and manager.active_audio_count(exclude_session_id=sid) >= max_audio:
                return _json_response(
                    {
                        "ok": False,
                        "error": "The practice server is busy right now. Please try again in a moment.",
                    },
                    status_code=429,
                )
        user_id = (request.headers.get("x-user-id") or "").strip()
        if user_id:
            logger.info("session started for user %s", user_id)
        res = _session_for(request).start_session(
            voice_enabled=body.get("voice", False),
            segment=body.get("segment", "Free practice"),
            observing=body.get("observing", True),
            audio_enabled=body.get("audio_enabled", True),
            device=body.get("device"),
            tts=body.get("tts", DEFAULT_VOICE_ID),
            whisper_model=body.get("whisper_model"),
            audio_mode=body.get("audio_mode", "browser"),
            wav_path=body.get("wav_path"),
            video_enabled=body.get("video_enabled", True),
            context=body.get("context", ""),
            resume_text=body.get("resume_text", ""),
            key_terms=body.get("key_terms", ""),
            interviewer_voice=body.get("interviewer_voice", True),
            spoken_delivery_cues=body.get("spoken_delivery_cues", True),
            cue_timing=body.get("cue_timing", "natural"),
            auto_calibrate_frames=body.get("auto_calibrate_frames", 12),
            mode=body.get("mode", "adaptive"),
            llm_provider=body.get("llm_provider"),
        )
        return _json_response(res)

    @app.post("/interview/parse-resume")
    async def interview_parse_resume(request: Request) -> Response:
        body = await _read_json_body(request)
        b64 = body.get("content_b64") or ""
        raw_bytes = base64.b64decode(b64) if b64 else None
        res = _session_for(request).parse_resume(
            raw_bytes=raw_bytes,
            filename=body.get("filename", ""),
            pasted_text=body.get("text", ""),
        )
        return _json_response(res)

    @app.post("/interview/plan")
    async def interview_plan(request: Request) -> Response:
        body = await _read_json_body(request)
        raw_avoid = body.get("avoid_questions")
        avoid = [str(x) for x in raw_avoid] if isinstance(raw_avoid, list) else None
        res = _session_for(request).plan_interview(
            role=body.get("role", ""),
            resume_text=body.get("resume_text", ""),
            count=body.get("count", 3),
            voice_id=body.get("voice_id", DEFAULT_VOICE_ID),
            focus=body.get("focus", "mixed"),
            avoid_questions=avoid,
            llm_provider=body.get("llm_provider"),
        )
        return _json_response(res)

    @app.post("/interview/speak")
    async def interview_speak(request: Request) -> Response:
        body = await _read_json_body(request)
        return _json_response(_session_for(request).speak_question(body.get("text", "")))

    @app.post("/interview/turn-start")
    async def interview_turn_start(request: Request) -> Response:
        body = await _read_json_body(request)
        res = _session_for(request).turn_start(
            question=body.get("question", ""),
            is_followup=body.get("is_followup", False),
            turn_index=body.get("turn_index", 0),
            followup_index=body.get("followup_index", 0),
            segment=body.get("segment", ""),
        )
        return _json_response(res)

    @app.post("/interview/turn-finish")
    async def interview_turn_finish(request: Request) -> Response:
        body = await _read_json_body(request)
        res = _session_for(request).turn_finish(
            question=body.get("question", ""),
            is_followup=body.get("is_followup", False),
            turn_index=body.get("turn_index", 0),
            followup_index=body.get("followup_index"),
        )
        return _json_response(res)

    @app.post("/session/segment")
    async def session_segment(request: Request) -> Response:
        body = await _read_json_body(request)
        res = _session_for(request).set_segment(body.get("segment"), observing=body.get("observing"))
        return _json_response(res)

    @app.post("/session/calibrate-end")
    async def session_calibrate_end(request: Request) -> Response:
        body = await _read_json_body(request)
        res = _session_for(request).end_calibration(observing=body.get("observing", True))
        return _json_response(res)

    @app.post("/frame")
    async def process_frame_route(request: Request) -> Response:
        raw = await _read_raw_body(request)
        ctype = request.headers.get("content-type", "")
        seg = request.headers.get("x-coach-segment")
        obs_hdr = request.headers.get("x-coach-observing")
        obs = None if obs_hdr is None else obs_hdr.strip().lower() in ("1", "true", "yes")
        sess = _session_for(request)
        if "application/json" in ctype.lower():
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            if isinstance(payload, dict) and (payload.get("browser_mp") or "mp_result" in payload):
                frame_res = sess.process_signals(payload.get("mp_result"), segment=seg, observing=obs)
            else:
                frame_res = sess.process_frame(_decode_to_jpeg_bytes(raw), segment=seg, observing=obs)
        else:
            frame_res = sess.process_frame(raw, segment=seg, observing=obs)
        return _json_response(frame_res)

    @app.post("/outfit-check")
    async def outfit_check(request: Request) -> Response:
        raw = await _read_raw_body(request)
        ctype = request.headers.get("content-type", "")
        return _json_response(_session_for(request).run_outfit_check(raw or None, ctype))

    @app.post("/modes")
    async def set_modes(request: Request) -> Response:
        body = await _read_json_body(request)
        return _json_response(_session_for(request).set_modes(body))

    @app.post("/session/end")
    async def session_end(request: Request) -> Response:
        discard = False
        raw = await _read_raw_body(request)
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, dict) and parsed.get("discard"):
                    discard = True
            except Exception:
                pass
        sess = _session_for(request)
        if discard:
            return _json_response(sess.discard_session())
        return _json_response(await asyncio.to_thread(sess.end_session))

    @app.exception_handler(_PayloadTooLargeError)
    async def _payload_too_large(_request: Request, _exc: _PayloadTooLargeError) -> Response:
        return _json_response({"ok": False, "error": "Request payload too large."}, status_code=413)

    @app.exception_handler(Exception)
    async def _unhandled_exception(_request: Request, exc: Exception) -> Response:
        return _json_response({"ok": False, "error": str(exc)}, status_code=500)

    return app


app = create_app(warmup_models=True)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Unpause practice backend")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8765")))
    args = parser.parse_args()

    print("Starting Unpause backend on http://%s:%d ..." % (args.host, args.port))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
