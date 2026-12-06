"""Unified local Kokoro-ONNX TTS engine shared across all interview sessions.

Provides curated voice presets (with ``claire`` / ``af_heart`` as default),
downloads/caches the quantized INT8 Kokoro model outside Git, and streams
16-bit PCM WAV bytes for browser playback with clean fallback when offline.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
import urllib.request
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_VOICE_ID = "claire"
TEST_VOICE_LINE = "Hi, thanks for making time today. Let's jump right in."


def _load_static_premade_lines() -> tuple[str, ...]:
    lines: list[str] = []
    try:
        from audio.feedback.policy import CUE_TEMPLATES

        lines.extend(str(tpl[2]) for tpl in CUE_TEMPLATES.values())
    except Exception:
        lines.extend(
            [
                "Keep going. What happened next?",
                "Drop the fillers. Pause silently instead.",
                "Say it once, then move on.",
                "Slow down. Let each point land.",
                "Pick up the pace a little.",
                "Keep your voice up to the end.",
                "Steady your voice.",
                "Say each key word clearly.",
            ]
        )
    lines.append(TEST_VOICE_LINE)
    return tuple(dict.fromkeys(" ".join(x.split()).strip() for x in lines if x.strip()))


STATIC_PREMADE_LINES: tuple[str, ...] = _load_static_premade_lines()
_STATIC_PREMADE_SET: frozenset[str] = frozenset(STATIC_PREMADE_LINES)

VOICE_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "claire",
        "label": "Claire · Warm",
        "accent": "US",
        "lang": "en-us",
        "kokoro_voice": "af_heart",
        "engine": "kokoro",
    },
    {
        "id": "michael",
        "label": "Michael · Calm",
        "accent": "US",
        "lang": "en-us",
        "kokoro_voice": "am_michael",
        "engine": "kokoro",
    },
    {
        "id": "emma",
        "label": "Emma · Clear",
        "accent": "UK",
        "lang": "en-gb",
        "kokoro_voice": "bf_emma",
        "engine": "kokoro",
    },
    {
        "id": "george",
        "label": "George · Crisp",
        "accent": "UK",
        "lang": "en-gb",
        "kokoro_voice": "bm_george",
        "engine": "kokoro",
    },
    {
        "id": "device",
        "label": "Device voice",
        "accent": "System",
        "kokoro_voice": None,
        "engine": "browser",
    },
)

_PRESETS_BY_ID: dict[str, dict[str, Any]] = {v["id"]: v for v in VOICE_PRESETS}

_KOKORO_VARIANT = (os.getenv("UNPAUSE_KOKORO_VARIANT") or "fp16").strip().lower()
if _KOKORO_VARIANT == "int8":
    MODEL_FILENAME = "kokoro-v1.0.int8.onnx"
    VOICES_FILENAME = "voices-v1.0.bin"
    MODEL_URL = (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/kokoro-v1.0.int8.onnx"
    )
    VOICES_URL = (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/voices-v1.0.bin"
    )
else:
    MODEL_FILENAME = "kokoro-v1.0.fp16.onnx"
    VOICES_FILENAME = "voices-v1.0.bin"
    MODEL_URL = (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.1/kokoro-v1.0.fp16.onnx"
    )
    VOICES_URL = (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.1/voices-v1.0.bin"
    )


def _default_cache_dir() -> Path:
    env_dir = (os.getenv("UNPAUSE_MODEL_CACHE_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(os.path.dirname(os.path.abspath(__file__))) / ".cache" / "kokoro"


def _download_atomic(url: str, dest: Path, timeout_s: float = 120.0) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "Unpause/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _samples_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return b""
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


_ABBREV_ENDINGS = (
    "e.g.",
    "i.e.",
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "vs.",
    "etc.",
    "fig.",
    "no.",
    "approx.",
)


def split_tts_sentences(text: str, min_split_chars: int = 110) -> list[str]:
    """Split longer TTS text into clean sentence chunks for fast pipelined synthesis."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= min_split_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        if ch in ".!?":
            # Skip decimals like 2.5 or acronyms with immediate letter/digit after dot.
            if ch == "." and i > 0 and i + 1 < n and cleaned[i - 1].isdigit() and cleaned[i + 1].isdigit():
                i += 1
                continue
            j = i + 1
            while j < n and cleaned[j] in "\"'”’)":
                j += 1
            if j < n and cleaned[j].isspace():
                candidate = cleaned[start:j].strip()
                lower_tail = candidate.lower().rstrip("\"'”’)")
                if ch == "." and any(lower_tail.endswith(abbr) for abbr in _ABBREV_ENDINGS):
                    i = j + 1
                    continue
                if candidate:
                    chunks.append(candidate)
                while j < n and cleaned[j].isspace():
                    j += 1
                start = j
                i = j
                continue
        i += 1

    tail = cleaned[start:].strip()
    if tail:
        if chunks and len(tail) < 12:
            chunks[-1] = f"{chunks[-1]} {tail}".strip()
        else:
            chunks.append(tail)
    return chunks or [cleaned]


class KokoroTTSEngine:
    """Thread-safe singleton wrapping Kokoro-ONNX with background warm-up."""

    MAX_CACHE_ITEMS = 64
    MAX_CACHE_CHARS = 900

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or _default_cache_dir()
        self.model_path = self.cache_dir / MODEL_FILENAME
        self.voices_path = self.cache_dir / VOICES_FILENAME
        self.premade_dir = self.cache_dir / "premade"
        self._init_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._prewarm_lock = threading.Lock()
        self._kokoro: Any = None
        self._loading = False
        self._error: str | None = None
        self._warmup_started = False
        self._prewarmed_voices: set[str] = set()
        self._wav_cache: OrderedDict[tuple[str, float, str], bytes] = OrderedDict()
        self._inflight: dict[tuple[str, float, str], threading.Event] = {}

    def _disk_cache_path(self, voice_id: str, speed: float, cleaned_text: str) -> Path:
        digest = hashlib.sha256(f"{voice_id}|{speed:.2f}|{cleaned_text}".encode("utf-8")).hexdigest()[:16]
        return self.premade_dir / voice_id / f"{digest}.wav"

    def _write_disk_cache(self, path: Path, wav_bytes: bytes) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".wav.tmp")
            tmp.write_bytes(wav_bytes)
            os.replace(tmp, path)
        except OSError:
            pass

    @property
    def is_ready(self) -> bool:
        return self._kokoro is not None

    def public_voices(self) -> list[dict[str, str]]:
        return [
            {
                "id": str(v["id"]),
                "label": str(v["label"]),
                "accent": str(v["accent"]),
                "engine": str(v["engine"]),
            }
            for v in VOICE_PRESETS
        ]

    def status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "ready": self.is_ready,
            "loading": self._loading,
            "error": self._error,
            "default_voice": DEFAULT_VOICE_ID,
            "voices": self.public_voices(),
        }

    def ensure_loaded(self, *, download_if_missing: bool = True) -> bool:
        with self._init_lock:
            if self._kokoro is not None:
                return True
            self._loading = True
            self._error = None

        try:
            from kokoro_onnx import Kokoro

            if download_if_missing:
                _download_atomic(MODEL_URL, self.model_path)
                _download_atomic(VOICES_URL, self.voices_path)

            if not (self.model_path.exists() and self.voices_path.exists()):
                with self._init_lock:
                    self._loading = False
                return False

            kokoro = None
            if hasattr(Kokoro, "from_session"):
                try:
                    import onnxruntime as ort

                    sess_opts = ort.SessionOptions()
                    sess_opts.enable_cpu_mem_arena = False
                    sess_opts.enable_mem_pattern = True
                    sess_opts.inter_op_num_threads = 1
                    session = ort.InferenceSession(
                        str(self.model_path),
                        sess_options=sess_opts,
                        providers=["CPUExecutionProvider"],
                    )
                    kokoro = Kokoro.from_session(session, str(self.voices_path))
                except Exception:
                    kokoro = None
            if kokoro is None:
                kokoro = Kokoro(str(self.model_path), str(self.voices_path))
            with self._init_lock:
                self._kokoro = kokoro
                self._loading = False
                self._error = None
            return True
        except Exception as exc:
            with self._init_lock:
                self._loading = False
                self._error = str(exc)
            return False

    def start_background_warmup(self) -> None:
        auto_dl = (os.getenv("UNPAUSE_AUTO_DOWNLOAD_KOKORO", "1") or "1").strip().lower()
        download_missing = auto_dl not in ("0", "false", "no")
        with self._init_lock:
            if self._kokoro is not None or self._warmup_started:
                return
            self._warmup_started = True
            self._loading = True

        def _worker() -> None:
            if self.ensure_loaded(download_if_missing=download_missing):
                self.prewarm_cues(DEFAULT_VOICE_ID)

        threading.Thread(target=_worker, name="unpause-kokoro-warmup", daemon=True).start()

    def prewarm_cues(self, voice_id: str = DEFAULT_VOICE_ID) -> None:
        """Pre-generate static coaching cues & test line to disk in background."""
        preset = _PRESETS_BY_ID.get((voice_id or DEFAULT_VOICE_ID).strip().lower())
        if preset is None or preset["engine"] != "kokoro":
            return
        vid = str(preset["id"])
        with self._prewarm_lock:
            if vid in self._prewarmed_voices:
                return
            self._prewarmed_voices.add(vid)

        def _worker() -> None:
            if self._kokoro is None:
                self.ensure_loaded(download_if_missing=False)
            for line in STATIC_PREMADE_LINES:
                self.synthesize_wav(line, voice_id=vid)

        threading.Thread(target=_worker, name=f"unpause-prewarm-{vid}", daemon=True).start()

    def prewarm_texts(self, texts: list[str], voice_id: str = DEFAULT_VOICE_ID) -> None:
        """Background-cache dynamic lines (planned questions or feedback) before requested."""
        preset = _PRESETS_BY_ID.get((voice_id or DEFAULT_VOICE_ID).strip().lower())
        if preset is None or preset["engine"] != "kokoro":
            return
        vid = str(preset["id"])
        clean_list = [" ".join((t or "").split()).strip() for t in texts if (t or "").strip()][:5]
        if not clean_list:
            return

        def _worker() -> None:
            if self._kokoro is None and self.model_path.exists() and self.voices_path.exists():
                self.ensure_loaded(download_if_missing=False)
            if self._kokoro is None:
                return
            for line in clean_list:
                self.synthesize_wav(line, voice_id=vid)

        threading.Thread(target=_worker, name="unpause-prewarm-texts", daemon=True).start()

    def synthesize_wav(
        self,
        text: str,
        voice_id: str = DEFAULT_VOICE_ID,
        speed: float = 1.02,
    ) -> bytes | None:
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return None

        preset = _PRESETS_BY_ID.get((voice_id or DEFAULT_VOICE_ID).strip().lower())
        if preset is None:
            preset = _PRESETS_BY_ID[DEFAULT_VOICE_ID]
        if preset["engine"] != "kokoro" or not preset["kokoro_voice"]:
            return None

        clamped_speed = round(max(0.8, min(1.3, float(speed))), 2)
        vid = str(preset["id"])
        cache_key = (vid, clamped_speed, cleaned)
        disk_path = self._disk_cache_path(vid, clamped_speed, cleaned)

        with self._cache_lock:
            cached = self._wav_cache.get(cache_key)
            if cached is not None:
                self._wav_cache.move_to_end(cache_key)
                return cached

        if disk_path.exists() and disk_path.stat().st_size > 44:
            try:
                disk_bytes = disk_path.read_bytes()
                if disk_bytes:
                    with self._cache_lock:
                        self._wav_cache[cache_key] = disk_bytes
                        self._wav_cache.move_to_end(cache_key)
                        while len(self._wav_cache) > self.MAX_CACHE_ITEMS:
                            self._wav_cache.popitem(last=False)
                    return disk_bytes
            except OSError:
                pass

        wait_ev: threading.Event | None = None
        ev: threading.Event | None = None
        with self._cache_lock:
            cached = self._wav_cache.get(cache_key)
            if cached is not None:
                self._wav_cache.move_to_end(cache_key)
                return cached
            wait_ev = self._inflight.get(cache_key)
            if wait_ev is None:
                ev = threading.Event()
                self._inflight[cache_key] = ev

        if wait_ev is not None:
            wait_ev.wait(timeout=30.0)
            with self._cache_lock:
                cached = self._wav_cache.get(cache_key)
                if cached is not None:
                    self._wav_cache.move_to_end(cache_key)
                    return cached
            return None

        assert ev is not None
        try:
            with self._synth_lock:
                with self._cache_lock:
                    cached = self._wav_cache.get(cache_key)
                    if cached is not None:
                        self._wav_cache.move_to_end(cache_key)
                        return cached

                if self._kokoro is None:
                    if self.model_path.exists() and self.voices_path.exists():
                        self.ensure_loaded(download_if_missing=False)
                    if self._kokoro is None:
                        return None

                try:
                    samples, sample_rate = self._kokoro.create(
                        cleaned[:900],
                        voice=str(preset["kokoro_voice"]),
                        speed=clamped_speed,
                        lang=str(preset["lang"]),
                    )
                    wav_bytes = _samples_to_wav_bytes(samples, sample_rate)
                except Exception as exc:
                    with self._init_lock:
                        self._error = str(exc)
                    return None

            if wav_bytes:
                if cleaned in _STATIC_PREMADE_SET:
                    self._write_disk_cache(disk_path, wav_bytes)
                if len(cleaned) <= self.MAX_CACHE_CHARS:
                    with self._cache_lock:
                        self._wav_cache[cache_key] = wav_bytes
                        self._wav_cache.move_to_end(cache_key)
                        while len(self._wav_cache) > self.MAX_CACHE_ITEMS:
                            self._wav_cache.popitem(last=False)
            return wav_bytes or None
        finally:
            with self._cache_lock:
                self._inflight.pop(cache_key, None)
                ev.set()


_ENGINE_LOCK = threading.Lock()
_ENGINE_SINGLETON: KokoroTTSEngine | None = None


def get_tts_engine() -> KokoroTTSEngine:
    global _ENGINE_SINGLETON
    with _ENGINE_LOCK:
        if _ENGINE_SINGLETON is None:
            _ENGINE_SINGLETON = KokoroTTSEngine()
        return _ENGINE_SINGLETON
