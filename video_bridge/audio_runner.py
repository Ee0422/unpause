"""Clean bridge wrapper around the teammate's audio/ 3-stage coaching pipeline.

Preserves 100% of audio/ functionality (Stage 1 VAD/DSP/STT/disfluency,
Stage 2 10s rolling 4-dimension evaluation, Stage 3 anti-nag policy +
HalfDuplexEchoGate + TTS) without modifying any file inside audio/.
"""

from __future__ import annotations

from collections import deque
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DEFAULT_WEB_WHISPER_MODEL = (os.getenv("UNPAUSE_WHISPER_MODEL") or "base.en").strip() or "base.en"

try:
    from audio.analyzer.scorer import compute_session_score
    from audio.capture.mic import LiveMicSource, list_input_devices
    from audio.capture.replay import WavReplaySource
    from audio.features.disfluency import detect_disfluencies, is_vocal_filler, normalize_token
    from audio.features.stt import (
        ChunkedEnglishSTT,
        DEFAULT_WHISPER_MODEL,
        VERBATIM_INITIAL_PROMPT,
        _temporal_overlap,
        _tokens_match_at_seam,
        default_cpu_threads,
        merge_repetition_sightings,
        normalize_stt_gain,
    )
    from audio.feedback.echo_gate import HalfDuplexEchoGate
    from audio.feedback.policy import CoachingPolicy
    from audio.feedback.tts import WindowsSapiTTSBackend
    from audio.main import AudioCoachPipeline, _build_tts
    from audio.schemas import AudioFrame, WordToken
    AUDIO_IMPORTS_OK = True
except Exception as exc:  # pragma: no cover - surfaced via is_available()
    AUDIO_IMPORTS_OK = False
    _AUDIO_IMPORT_ERR = str(exc)
    VERBATIM_INITIAL_PROMPT = "Um, uh, er, ah, hmm."
    merge_repetition_sightings = None  # type: ignore[assignment]
    CoachingPolicy = object  # type: ignore[assignment,misc]
    ChunkedEnglishSTT = object  # type: ignore[assignment,misc]
    WordToken = None  # type: ignore[assignment,misc]

    def default_cpu_threads() -> int:
        return 4

    def normalize_token(word: str) -> str:
        return re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", word.strip().lower())

    def is_vocal_filler(_tok: str) -> bool:
        return False

    def _tokens_match_at_seam(prev_word: str, curr_word: str) -> bool:
        return normalize_token(prev_word) == normalize_token(curr_word) and bool(normalize_token(prev_word))

    def _temporal_overlap(prev: Any, curr: Any) -> bool:
        return int(curr.start_ms) < int(prev.end_ms) - 40

    def normalize_stt_gain(audio_f32: Any, **_kw: Any) -> Any:
        return audio_f32

from tts_engine import DEFAULT_VOICE_ID, get_tts_engine  # noqa: E402


class _ConfigurableCoachingPolicy(CoachingPolicy):
    """CoachingPolicy supporting either natural-pause or immediate mid-answer interruption."""

    def __init__(self, *args: Any, interrupt_immediately: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.interrupt_immediately = bool(interrupt_immediately)
        self._turn_active = True

    def set_turn_active(self, active: bool) -> None:
        """Enable or pause coaching triggers across turn-end STT flushes and between turns."""
        self._turn_active = bool(active)
        if not self._turn_active and self._pending is not None and self._pending.reason_code == "fluency_long_pause":
            self._pending = None

    def on_dsp_tick(self, *args: Any, **kwargs: Any) -> Any:
        if not self._turn_active:
            return None
        return super().on_dsp_tick(*args, **kwargs)

    def on_hop(self, *args: Any, **kwargs: Any) -> Any:
        if not self._turn_active:
            return None
        return super().on_hop(*args, **kwargs)

    def on_vad_frame(
        self,
        t_ms: int,
        is_speech: bool,
        frame_duration_ms: int = 32,
        tts: Any = None,
    ) -> Any:
        if not self.interrupt_immediately:
            if not self._turn_active:
                return None
            return super().on_vad_frame(
                t_ms=t_ms,
                is_speech=is_speech,
                frame_duration_ms=frame_duration_ms,
                tts=tts,
            )

        if is_speech:
            self._has_seen_speech = True
            self._continuous_silence_ms = 0
        else:
            self._continuous_silence_ms += int(frame_duration_ms)

        if not self._turn_active or self._pending is None:
            return None

        if (t_ms - self._pending.t_ms) > self.cue_ttl_ms:
            self._expired_events.append(self._pending)
            self._pending = None
            return None

        if self._pending.reason_code == "fluency_long_pause":
            if is_speech or self._continuous_silence_ms < max(self.natural_gap_ms, 800):
                return None

        return self._deliver_pending(t_ms=t_ms, tts=tts)

    def on_turn_start(self, existing_pauses: Any = ()) -> None:
        """Clear prior question's pace & pause state so a new answer starts fresh."""
        self._turn_active = True
        self._consecutive["pace"] = 0
        self._fail_history["pace"].clear()
        self._severe_pauses.clear()
        for p in existing_pauses or ():
            self._seen_pause_starts.add(int(getattr(p, "start_ms", 0)))
        self._active_stall_triggered = False
        self._active_second_pause_triggered = False
        self._has_seen_speech = False
        self._continuous_silence_ms = 0
        if self._pending is not None and (
            self._pending.dimension == "pace" or self._pending.reason_code == "fluency_long_pause"
        ):
            self._pending = None


_COMMON_STOPWORDS = frozenset(
    {
        "about", "after", "again", "already", "also", "always", "another", "answer",
        "because", "before", "being", "between", "built", "changed", "could",
        "describe", "didn", "doing", "during", "every", "experience", "first",
        "from", "going", "have", "having", "help", "here", "into", "just",
        "lead", "led", "like", "made", "make", "more", "most", "much", "need",
        "only", "other", "over", "part", "planned", "project", "really", "same",
        "share", "some", "something", "team", "tell", "than", "that", "their",
        "them", "then", "there", "these", "they", "this", "those", "though",
        "time", "tough", "through", "used", "using", "very", "walk", "want",
        "wanted", "were", "what", "when", "where", "which", "while", "with",
        "without", "work", "worked", "would", "your",
    }
)


def build_domain_initial_prompt(
    role: str = "",
    resume_text: str = "",
    question: str = "",
    key_terms: str = "",
    max_chars: int = 280,
) -> str:
    """Keep verbatim hesitation prompt while priming Whisper with domain terms."""
    base = VERBATIM_INITIAL_PROMPT if AUDIO_IMPORTS_OK else "Um, uh, er, ah, hmm."
    sources = [role or "", question or "", (resume_text or "")[:1400]]
    seen: set[str] = set()
    collected: list[str] = []

    def _add(term: str) -> None:
        cleaned = term.strip(".,:;!?()[]{}\"'`")
        if len(cleaned) < 2 or cleaned.lower() in seen:
            return
        if cleaned.lower() in _COMMON_STOPWORDS:
            return
        seen.add(cleaned.lower())
        collected.append(cleaned)

    # Pass 0: User-supplied key technical terms / jargon take highest priority.
    if key_terms:
        for raw_term in re.split(r"[,;\n]+", key_terms):
            cleaned_term = " ".join(raw_term.split()).strip()
            if cleaned_term:
                _add(cleaned_term)

    # Pass 1: Hyphenated/slashed terms, acronyms, mixed-case & alphanumeric technical tokens.
    tech_re = re.compile(
        r"\b(?:[A-Za-z0-9]{1,12}[-/][A-Za-z0-9-]{2,20}"
        r"|[A-Z][A-Z0-9]{1,10}"
        r"|[A-Za-z]+[0-9]+[A-Za-z0-9]*"
        r"|[a-z]+[A-Z][A-Za-z0-9]*)\b"
    )
    for src in sources:
        for match in tech_re.findall(src):
            _add(match)

    # Pass 2: Key role/question nouns & technical vocabulary.
    word_re = re.compile(r"\b[A-Za-z][A-Za-z0-9+#.-]{3,24}\b")
    for src in (role or "", question or ""):
        for match in word_re.findall(src):
            _add(match)

    if not collected:
        return base

    prompt = f"{base} Context terms: "
    added: list[str] = []
    for term in collected[:22]:
        candidate = prompt + ", ".join(added + [term]) + "."
        if len(candidate) > max_chars:
            break
        added.append(term)
    if not added:
        return base
    return prompt + ", ".join(added) + "."


def _dedupe_overlapping_words(words: list[Any]) -> list[Any]:
    """Collapse chunk-seam duplicate tokens that overlap in time while preserving genuine stutters."""
    if len(words) < 2:
        return list(words)
    ordered = sorted(words, key=lambda w: (int(w.start_ms), int(w.end_ms)))
    out: list[Any] = []
    for curr in ordered:
        if out:
            prev = out[-1]
            same_word = _tokens_match_at_seam(prev.word, curr.word)
            overlaps = int(curr.start_ms) < int(prev.end_ms) - 40 or _temporal_overlap(prev, curr)
            if same_word and overlaps:
                if float(getattr(curr, "probability", 0.0)) > float(getattr(prev, "probability", 0.0)):
                    out[-1] = curr
                continue
        out.append(curr)
    return out


class _BridgeChunkedSTT(ChunkedEnglishSTT):
    """Streaming STT subclass eliminating overlapping seam repeats and unstable edge sightings."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._words_lock = threading.Lock()
        self._last_safe_end_ms = 0
        self._tentative_words: list[Any] = []
        self._pending_tentative: list[Any] = []
        self._decoding_final = False
        self._defer_decode = False
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        with self._words_lock:
            self._tentative_words = []
            self._pending_tentative = []

    def clear_tentative(self) -> None:
        with self._words_lock:
            self._tentative_words = []
            self._pending_tentative = []

    @property
    def all_words(self) -> tuple[Any, ...]:
        with self._words_lock:
            return tuple(self._all_words)

    @property
    def tentative_words(self) -> tuple[Any, ...]:
        with self._words_lock:
            return tuple(self._tentative_words)

    def _record_repetition_sightings(self, segments: list[list[Any]]) -> None:
        """Record committed repetitions and capture display-only right-edge preview words."""
        earlier = list(self._repetition_sightings)
        safe_end = int(self._last_safe_end_ms)
        for seg_words in segments:
            if not self._decoding_final:
                for w in seg_words:
                    if (
                        ((int(w.start_ms) + int(w.end_ms)) / 2.0) > safe_end
                        and float(getattr(w, "probability", 0.0)) >= 0.45
                    ):
                        self._pending_tentative.append(w)
            committed_seg = [w for w in seg_words if int(w.end_ms) <= safe_end]
            if len(committed_seg) < 2:
                continue
            for hit in detect_disfluencies(committed_seg):
                if hit.kind != "repetition" or float(hit.confidence) < 0.65:
                    continue
                if any(h.text == hit.text and abs(int(h.t_ms) - int(hit.t_ms)) <= 700 for h in earlier):
                    continue
                self._repetition_sightings.append(hit)
                earlier.append(hit)

    def push_frame(self, frame: Any, is_speech: bool) -> Any:
        if not self._defer_decode:
            return super().push_frame(frame, is_speech=is_speech)
        saved_hop = self.hop_ms
        self.hop_ms = 10**9
        try:
            return super().push_frame(frame, is_speech=is_speech)
        finally:
            self.hop_ms = saved_hop

    def _decode_and_stitch(self, t_now_ms: int, final: bool = False) -> None:
        self._last_safe_end_ms = int(t_now_ms) if final else max(0, int(t_now_ms) - int(self.right_lookahead_ms))
        self._decoding_final = bool(final)
        self._pending_tentative = []
        super()._decode_and_stitch(t_now_ms=t_now_ms, final=final)
        with self._words_lock:
            self._all_words = _dedupe_overlapping_words(self._all_words)
            if final:
                self._tentative_words = []
            else:
                cand = _dedupe_overlapping_words(self._pending_tentative)
                if self._all_words and cand:
                    tail = self._all_words[-3:]
                    last_end = int(self._all_words[-1].end_ms)
                    filtered: list[Any] = []
                    for w in cand:
                        if int(w.end_ms) <= last_end:
                            continue
                        if any(
                            _temporal_overlap(prev, w)
                            or (
                                (int(w.start_ms) - int(prev.end_ms)) <= 350
                                and _tokens_match_at_seam(prev.word, w.word)
                            )
                            for prev in tail
                        ):
                            continue
                        filtered.append(w)
                    self._tentative_words = filtered
                else:
                    self._tentative_words = cand

    def replace_turn_words(self, start_ms: int, end_ms: int, clean_words: list[Any]) -> None:
        """Replace streaming words in [start_ms, end_ms] with a clean full-utterance decode."""
        lo = int(start_ms)
        hi = int(end_ms) + 350
        with self._words_lock:
            kept = [
                w for w in self._all_words
                if int(w.end_ms) < lo or int(w.start_ms) > hi
            ]
            merged = sorted(kept + list(clean_words), key=lambda w: (int(w.start_ms), int(w.end_ms)))
            self._all_words = _dedupe_overlapping_words(merged)
            self._rolling_words = list(self._all_words[-60:])
            self._tentative_words = []
            self._pending_tentative = []

        clean_reps = {
            (d.text, int(d.t_ms))
            for d in detect_disfluencies(clean_words, utterance_start_ms=lo)
            if d.kind == "repetition"
        }
        pruned_sightings = []
        for s in self._repetition_sightings:
            if lo <= int(s.t_ms) <= hi:
                matched = any(txt == s.text and abs(t - int(s.t_ms)) <= 700 for txt, t in clean_reps)
                if not matched:
                    continue
            pruned_sightings.append(s)
        self._repetition_sightings = pruned_sightings


class _LockedWhisperModel:
    """Thread-safe wrapper around one shared faster-whisper WhisperModel instance."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._lock = threading.Lock()

    def transcribe(self, *args: Any, **kwargs: Any) -> tuple[list[Any], Any]:
        with self._lock:
            segments, info = self._model.transcribe(*args, **kwargs)
            return list(segments), info


_WHISPER_CACHE_LOCK = threading.Lock()
_SHARED_WHISPER_MODELS: dict[str, _LockedWhisperModel] = {}


def _get_shared_whisper_model(model_size: str) -> _LockedWhisperModel | None:
    if not AUDIO_IMPORTS_OK:
        return None
    key = (model_size or DEFAULT_WEB_WHISPER_MODEL).strip() or DEFAULT_WEB_WHISPER_MODEL
    with _WHISPER_CACHE_LOCK:
        cached = _SHARED_WHISPER_MODELS.get(key)
        if cached is not None:
            return cached
        try:
            from faster_whisper import WhisperModel

            raw = WhisperModel(key, device="cpu", compute_type="int8", cpu_threads=default_cpu_threads())
            wrapped = _LockedWhisperModel(raw)
            _SHARED_WHISPER_MODELS[key] = wrapped
            return wrapped
        except Exception:
            return None


class BrowserAudioSource:
    """Thread-safe 16 kHz mono int16 PCM AudioSource fed by browser mic chunks."""

    SAMPLE_RATE_HZ = 16000
    FRAME_MS = 32
    FRAME_BYTES = 1024  # 16000 * 0.032 * 2 bytes

    def __init__(self, queue_maxsize: int = 512) -> None:
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=max(16, int(queue_maxsize)))
        self._stop_event = threading.Event()
        self._dropped_frames = 0
        self._buf = bytearray()

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def push_pcm(self, pcm_bytes: bytes) -> None:
        if self._stop_event.is_set() or not pcm_bytes:
            return
        data = bytes(pcm_bytes)
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._dropped_frames += 1
            try:
                self._queue.put_nowait(data)
            except queue.Full:
                self._dropped_frames += 1

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def frames(self) -> Iterator[AudioFrame]:
        idx = 0
        while not self._stop_event.is_set():
            try:
                chunk = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if chunk is None:
                break
            self._buf.extend(chunk)
            while len(self._buf) >= self.FRAME_BYTES:
                if self._stop_event.is_set():
                    break
                raw = bytes(self._buf[: self.FRAME_BYTES])
                del self._buf[: self.FRAME_BYTES]
                yield AudioFrame(
                    frame_index=idx,
                    t_ms=idx * self.FRAME_MS,
                    duration_ms=self.FRAME_MS,
                    sample_rate_hz=self.SAMPLE_RATE_HZ,
                    channels=1,
                    pcm_s16le=raw,
                    is_gated_tts=False,
                )
                idx += 1


class BrowserQueueTTSBackend:
    """TTSBackend that queues spoken cues for unified playback in the browser."""

    def __init__(self, echo_gate: HalfDuplexEchoGate | None = None) -> None:
        self.echo_gate = echo_gate
        self._lock = threading.Lock()
        self._items: deque[dict[str, Any]] = deque(maxlen=24)
        self._seq = 0
        self._is_speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def speak(self, text: str, now_ms: int) -> tuple[int, int]:
        cleaned = " ".join((text or "").split()).strip()
        start_ms = int(now_ms)
        word_count = max(1, len(cleaned.split())) if cleaned else 1
        end_ms = start_ms + max(700, word_count * 280)
        if cleaned:
            with self._lock:
                self._seq += 1
                self._items.append(
                    {
                        "id": self._seq,
                        "text": cleaned,
                        "kind": "cue",
                        "t_ms": start_ms,
                    }
                )
        return start_ms, end_ms

    def list_recent(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def stop(self) -> None:
        self._is_speaking = False


class _ObservableAudioPipeline(AudioCoachPipeline):
    """AudioCoachPipeline subclass exposing thread-safe live UI telemetry."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ui_lock = threading.Lock()
        self._stt_busy = False
        self._latest_metrics_dict: dict[str, Any] | None = None
        self._latest_score_dict: dict[str, Any] | None = None
        self._latest_disfluency_spans: list[tuple[int, int, str]] = []
        self._delivered_dicts: list[dict[str, Any]] = []
        self._telemetry_history: list[dict[str, Any]] = []

    def _process_stt_item(self, frame: Any, feats: Any, mean_rms: float) -> None:
        self._stt_busy = True
        if hasattr(self.stt, "_defer_decode"):
            self.stt._defer_decode = bool(self.async_stt and self._stt_queue.qsize() >= 48)
        try:
            super()._process_stt_item(frame, feats, mean_rms)
        finally:
            self._stt_busy = False

    def _handle_hop(self, t_ms: int, feats: Any, tw: Any, mean_rms: float) -> None:
        super()._handle_hop(t_ms=t_ms, feats=feats, tw=tw, mean_rms=mean_rms)
        with self._lock:
            dm = self._metrics_history[-1] if self._metrics_history else None
            alerts = list(self.policy.delivered_events)
            score = (
                compute_session_score(
                    t_ms=dm.t_ms,
                    duration_ms=max(dm.t_ms, 1),
                    metrics_history=self._metrics_history,
                    alerts=alerts,
                )
                if dm is not None
                else None
            )
        spans = [(d.t_ms, d.end_ms, d.kind) for d in getattr(tw, "disfluencies", ())]
        with self._ui_lock:
            if dm is not None:
                self._latest_metrics_dict = dm.to_dict()
                self._telemetry_history.append(
                    {
                        "t_ms": int(dm.t_ms),
                        "wpm": round(float(dm.wpm), 1),
                        "articulation_wpm": round(float(dm.articulation_wpm), 1),
                        "fillers_per_min": round(float(dm.fillers_per_min), 1),
                        "longest_pause_ms": int(dm.longest_pause_ms),
                        "pitch_std_semitones": round(float(dm.pitch_std_semitones), 2),
                        "rms_drop_db": round(float(dm.rms_drop_db), 1),
                        "clarity_score_0_100": round(float(dm.clarity_score_0_100), 1),
                        "has_sufficient_speech": bool(dm.has_sufficient_speech),
                    }
                )
            if score is not None:
                self._latest_score_dict = score.to_dict()
            self._latest_disfluency_spans = spans

    def _deliver_if_ready(self, delivered: Any) -> None:
        super()._deliver_if_ready(delivered)
        if delivered is not None:
            with self._ui_lock:
                self._delivered_dicts.append(delivered.to_dict())

    @staticmethod
    def _serialize_words(
        word_list: list[Any],
        spans: list[tuple[int, int, str]],
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for w in word_list:
            hit_kind = None
            for fs, fe, kind in spans:
                if w.end_ms >= fs and w.start_ms <= fe:
                    hit_kind = kind
                    break
            out.append(
                {
                    "word": w.word,
                    "start_ms": int(w.start_ms),
                    "end_ms": int(w.end_ms),
                    "probability": round(float(w.probability), 3),
                    "disfluency": hit_kind,
                }
            )
        return out

    def _collect_delivery_details(
        self,
        words: list[Any],
        metrics: dict[str, Any] | None,
        t_ms: int,
    ) -> dict[str, Any]:
        with self._ui_lock:
            raw_tel = list(self._telemetry_history)

        if len(raw_tel) > 180:
            step = (len(raw_tel) - 1) / 179.0
            telemetry = [raw_tel[round(i * step)] for i in range(179)] + [raw_tel[-1]]
        else:
            telemetry = raw_tel

        pauses = [
            {
                "start_ms": int(p.start_ms),
                "end_ms": int(p.end_ms),
                "duration_ms": int(p.duration_ms),
            }
            for p in getattr(self.extractor, "pauses", ())
            if int(p.duration_ms) >= 1000
        ][-80:]
        longest_pause_ms = max((p["duration_ms"] for p in pauses), default=0)
        total_pauses = len(pauses)

        disfluencies = detect_disfluencies(words, utterance_start_ms=words[0].start_ms if words else 0)
        counts: dict[str, int] = {}
        for d in disfluencies:
            if d.kind in ("filler", "contextual_so"):
                key = str(d.text).lower()
                counts[key] = counts.get(key, 0) + 1
        filler_breakdown = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        total_fillers = sum(filler_breakdown.values())

        active_wpms = [
            float(pt["wpm"])
            for pt in telemetry
            if pt.get("has_sufficient_speech") and float(pt.get("wpm") or 0) > 0
        ]
        avg_wpm = round(sum(active_wpms) / len(active_wpms), 1) if active_wpms else None

        fluency_m = (metrics or {}).get("fluency") or {}
        if "fillers_per_min" in fluency_m and fluency_m["fillers_per_min"] is not None:
            fillers_per_min = float(fluency_m["fillers_per_min"])
        elif t_ms >= 3000:
            fillers_per_min = total_fillers / max(1.0, t_ms / 60000.0)
        else:
            fillers_per_min = 0.0

        return {
            "telemetry": telemetry,
            "pauses": pauses,
            "longest_pause_ms": longest_pause_ms,
            "total_pauses": total_pauses,
            "filler_breakdown": filler_breakdown,
            "total_fillers": total_fillers,
            "avg_wpm": avg_wpm,
            "fillers_per_min": round(float(fillers_per_min), 1),
        }

    def snapshot(self, turn_start_ms: int | None = None) -> dict[str, Any]:
        words = list(getattr(self.stt, "all_words", ()))
        t_ms = int(self.current_stream_ms())
        feats = self._last_feats
        try:
            gated_tts = bool(self.echo_gate.is_mic_muted(t_ms))
        except Exception:
            gated_tts = False

        with self._ui_lock:
            metrics = dict(self._latest_metrics_dict) if self._latest_metrics_dict else None
            score = dict(self._latest_score_dict) if self._latest_score_dict else None
            spans = list(self._latest_disfluency_spans)
            alerts = [a.to_dict() for a in self.policy.delivered_events]
            if len(self._delivered_dicts) > len(alerts):
                alerts = list(self._delivered_dicts)

        recent = words[-45:]
        recent_words = self._serialize_words(recent, spans)

        if turn_start_ms is not None:
            turn_slice = [w for w in words if int(w.end_ms) >= int(turn_start_ms)][-2000:]
            turn_dis = detect_disfluencies(
                turn_slice,
                utterance_start_ms=turn_slice[0].start_ms if turn_slice else int(turn_start_ms),
            )
            turn_spans = [(int(d.t_ms), int(d.end_ms), str(d.kind)) for d in turn_dis]
            turn_words = self._serialize_words(turn_slice, turn_spans)
            committed_ref = turn_slice
        else:
            turn_words = recent_words
            committed_ref = recent

        raw_tentative = list(getattr(self.stt, "tentative_words", ()))
        if turn_start_ms is not None:
            raw_tentative = [w for w in raw_tentative if int(w.end_ms) >= int(turn_start_ms)]
        if committed_ref and raw_tentative:
            last_end = int(committed_ref[-1].end_ms)
            tail = committed_ref[-3:]
            raw_tentative = [
                w
                for w in raw_tentative
                if int(w.end_ms) > last_end
                and not any(
                    _temporal_overlap(prev, w)
                    or (
                        (int(w.start_ms) - int(prev.end_ms)) <= 350
                        and _tokens_match_at_seam(prev.word, w.word)
                    )
                    for prev in tail
                )
            ]
        tentative_words = self._serialize_words(raw_tentative, [])

        spoken_cues_queue = (
            self.tts.list_recent() if hasattr(self.tts, "list_recent") else []
        )

        full_text = " ".join(w.word for w in words).strip()
        return {
            "t_ms": t_ms,
            "mic": {
                "is_speech": bool(feats.is_speech) if feats is not None else False,
                "rms_dbfs": round(float(feats.rms_dbfs), 1) if feats is not None else -60.0,
                "active_pause_ms": int(feats.active_pause_ms) if feats is not None else 0,
                "gated_tts": gated_tts,
            },
            "metrics": metrics,
            "session_score": score,
            "details": self._collect_delivery_details(words, metrics, t_ms),
            "transcript": {
                "text": full_text,
                "recent_words": recent_words,
                "turn_words": turn_words,
                "tentative_words": tentative_words,
                "word_count": len(words),
            },
            "alerts": alerts,
            "latest_alert": alerts[-1] if alerts else None,
            "spoken_cues_queue": spoken_cues_queue,
        }


def export_transcript_json(
    words: list[Any],
    output_path: str | Path,
    duration_ms: int,
) -> Path:
    """Export all_words + disfluencies into outputs/transcript.json for ai/fusion.py."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    segments: list[dict[str, Any]] = []
    if words:
        cur: list[Any] = [words[0]]
        for w in words[1:]:
            gap_ms = int(w.start_ms) - int(cur[-1].end_ms)
            if gap_ms >= 900 or len(cur) >= 18:
                segments.append(
                    {
                        "id": len(segments),
                        "start_ms": int(cur[0].start_ms),
                        "end_ms": int(cur[-1].end_ms),
                        "text": " ".join(x.word for x in cur).strip(),
                        "words": [x.to_dict() for x in cur],
                    }
                )
                cur = [w]
            else:
                cur.append(w)
        if cur:
            segments.append(
                {
                    "id": len(segments),
                    "start_ms": int(cur[0].start_ms),
                    "end_ms": int(cur[-1].end_ms),
                    "text": " ".join(x.word for x in cur).strip(),
                    "words": [x.to_dict() for x in cur],
                }
            )

    disfluencies = detect_disfluencies(words, utterance_start_ms=words[0].start_ms if words else 0)
    events = []
    for d in disfluencies:
        etype = "word_repetition" if d.kind == "repetition" else "filler_word"
        events.append({"t_ms": int(d.t_ms), "type": etype, "value": d.text, "source": "stt"})

    payload = {
        "meta": {
            "source": "audio_pipeline_stt",
            "duration_ms": int(max(0, duration_ms)),
            "language": "en",
            "word_count": len(words),
        },
        "segments": segments,
        "events": events,
    }
    with dest.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return dest


class AudioSessionRunner:
    """Lifecycle manager running AudioCoachPipeline in a background thread."""

    MAX_TURN_PCM_BYTES = 16000 * 2 * 600

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipeline: _ObservableAudioPipeline | None = None
        self._browser_source: BrowserAudioSource | None = None
        self._browser_tts_active = False
        self._interviewer_tts: Any = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._error: str | None = None
        self._summary: dict[str, Any] | None = None
        self._mode = "browser"
        self._tts_choice = "claire"
        self._whisper_model = DEFAULT_WEB_WHISPER_MODEL if AUDIO_IMPORTS_OK else "base.en"
        self._shared_model: _LockedWhisperModel | None = None
        self._turn_pcm_lock = threading.Lock()
        self._turn_pcm = bytearray()
        self._turn_pcm_start_ms = 0
        self._turn_recording = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def is_available(self, mode: str = "browser") -> bool:
        if not AUDIO_IMPORTS_OK:
            return False
        try:
            import faster_whisper  # noqa: F401
            if mode == "live":
                import sounddevice  # noqa: F401
            return True
        except Exception:
            return False

    def list_devices(self) -> dict[str, Any]:
        devices: list[dict[str, Any]] = []
        if AUDIO_IMPORTS_OK:
            try:
                devices = list_input_devices()
            except Exception:
                devices = []
        fixtures_dir = Path(REPO_ROOT) / "audio" / "eval" / "fixtures"
        fixtures = (
            sorted(str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in fixtures_dir.glob("*.wav"))
            if fixtures_dir.exists()
            else []
        )
        return {
            "ok": True,
            "available": self.is_available(),
            "devices": devices,
            "fixtures": fixtures,
        }

    def start(
        self,
        *,
        device: int | None = None,
        tts: str = DEFAULT_VOICE_ID,
        whisper_model: str | None = None,
        mode: str = "browser",
        wav_path: str | None = None,
        interviewer_voice: bool = True,
        spoken_delivery_cues: bool = True,
        cue_timing: str = "natural",
        role: str = "",
        resume_text: str = "",
        question: str = "",
        key_terms: str = "",
        output_path: str | Path = "outputs/audio_features.json",
    ) -> dict[str, Any]:
        if not self.is_available(mode=mode):
            return {"ok": False, "error": "Speech recognition dependencies unavailable."}

        self.stop(export_transcript=False)

        resolved_model = (whisper_model or DEFAULT_WEB_WHISPER_MODEL).strip() or DEFAULT_WEB_WHISPER_MODEL
        initial_prompt = build_domain_initial_prompt(
            role=role,
            resume_text=resume_text,
            question=question,
            key_terms=key_terms,
        )
        shared_model = _get_shared_whisper_model(resolved_model)
        self._shared_model = shared_model
        stt_kwargs: dict[str, Any] = {
            "model_size": resolved_model,
            "initial_prompt": initial_prompt,
            "model": shared_model,
        }
        if mode == "browser":
            # Keep full 5.5 s context (4.0 s + 1.5 s overlap); tiny.en runs faster hops than base.en/small.en.
            stt_kwargs["hop_ms"] = 1200 if "tiny" in resolved_model.lower() else 1600
            stt_kwargs["chunk_ms"] = 4000
            stt_kwargs["overlap_ms"] = 1500
            stt_kwargs["right_lookahead_ms"] = 500
            stt = _BridgeChunkedSTT(**stt_kwargs)
        else:
            stt = ChunkedEnglishSTT(**stt_kwargs)

        echo_gate = HalfDuplexEchoGate(tail_guard_ms=400)
        pipeline = _ObservableAudioPipeline(
            vad_backend="auto",
            whisper_model=resolved_model,
            stt=stt,
            echo_gate=echo_gate,
            async_stt=True,
            quiet=True,
        )
        pipeline.policy = _ConfigurableCoachingPolicy(
            interrupt_immediately=(str(cue_timing).strip().lower() == "immediate")
        )
        if mode == "browser" and hasattr(pipeline.analyzer, "trailing_lookahead_ms"):
            pipeline.analyzer.trailing_lookahead_ms = 500

        browser_source: BrowserAudioSource | None = None
        interviewer_tts = None
        if mode == "browser":
            delivery_tts = str(tts or DEFAULT_VOICE_ID)
            if delivery_tts != "device":
                get_tts_engine().prewarm_cues(delivery_tts)
            pipeline.tts = (
                BrowserQueueTTSBackend(echo_gate=echo_gate)
                if spoken_delivery_cues
                else _build_tts(
                    tts_choice="mock",
                    echo_gate=echo_gate,
                    clock_ms_fn=pipeline.current_stream_ms,
                    piper_model=None,
                )
            )
            browser_source = BrowserAudioSource()
            source: Any = browser_source
        else:
            delivery_tts = tts if spoken_delivery_cues and tts in ("sapi", "mock", "piper") else "mock"
            try:
                pipeline.tts = _build_tts(
                    tts_choice=delivery_tts,
                    echo_gate=echo_gate,
                    clock_ms_fn=pipeline.current_stream_ms,
                    piper_model=None,
                )
            except Exception:
                delivery_tts = "mock"
                pipeline.tts = _build_tts(
                    tts_choice="mock",
                    echo_gate=echo_gate,
                    clock_ms_fn=pipeline.current_stream_ms,
                    piper_model=None,
                )

            if interviewer_voice and tts != "mock":
                try:
                    interviewer_tts = WindowsSapiTTSBackend(
                        echo_gate=echo_gate,
                        rate=1,
                        clock_ms_fn=pipeline.current_stream_ms,
                        subprocess_timeout_s=18.0,
                    )
                except Exception:
                    interviewer_tts = None

            try:
                if mode == "replay":
                    if not wav_path:
                        return {"ok": False, "error": "wav_path is required for replay mode."}
                    source = WavReplaySource(wav_path=wav_path, realtime=True)
                else:
                    source = LiveMicSource(device=device)
            except Exception as exc:
                return {"ok": False, "error": f"Could not open audio source: {exc}"}

        out_abs = Path(REPO_ROOT) / output_path if not os.path.isabs(str(output_path)) else Path(output_path)

        with self._lock:
            self._pipeline = pipeline
            self._browser_source = browser_source
            self._browser_tts_active = False
            self._interviewer_tts = interviewer_tts
            self._running = True
            self._error = None
            self._summary = None
            self._mode = mode
            self._tts_choice = delivery_tts
            self._whisper_model = resolved_model

        def _worker() -> None:
            try:
                res = pipeline.run(source=source, output_path=out_abs)
                with self._lock:
                    self._summary = res
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
            finally:
                with self._lock:
                    self._running = False

        thread = threading.Thread(target=_worker, name="unpause-audio-coach", daemon=True)
        with self._lock:
            self._thread = thread
        thread.start()

        # Brief wait to catch immediate mic-open errors cleanly.
        time.sleep(0.15)
        with self._lock:
            err = self._error
            running = self._running
        if err and not running:
            return {"ok": False, "error": err}

        return {
            "ok": True,
            "running": True,
            "mode": mode,
            "tts": delivery_tts,
            "interviewer_tts": interviewer_tts is not None,
            "whisper_model": resolved_model,
            "device": device,
        }

    def update_stt_context(
        self,
        *,
        role: str = "",
        resume_text: str = "",
        question: str = "",
        key_terms: str = "",
    ) -> None:
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return
        pipeline.stt.initial_prompt = build_domain_initial_prompt(
            role=role,
            resume_text=resume_text,
            question=question,
            key_terms=key_terms,
        )

    def begin_turn_capture(self, start_ms: int) -> None:
        turn_ms = max(0, int(start_ms))
        with self._turn_pcm_lock:
            self._turn_pcm.clear()
            self._turn_pcm_start_ms = turn_ms
            self._turn_recording = True
        with self._lock:
            pipeline = self._pipeline
        if pipeline is not None:
            if hasattr(pipeline.stt, "clear_tentative"):
                pipeline.stt.clear_tentative()
            if hasattr(pipeline.tts, "clear"):
                pipeline.tts.clear()
            if hasattr(pipeline.vad, "reset_turn_pause_state"):
                pipeline.vad.reset_turn_pause_state()
            if hasattr(pipeline.analyzer, "set_turn_start"):
                pipeline.analyzer.set_turn_start(turn_ms)
            if hasattr(pipeline.policy, "on_turn_start"):
                try:
                    pipeline.policy.on_turn_start(existing_pauses=getattr(pipeline.extractor, "pauses", ()))
                except TypeError:
                    pipeline.policy.on_turn_start()

    def speak_interviewer(self, text: str) -> bool:
        """Speak an interviewer question/follow-up aloud through HalfDuplexEchoGate."""
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        with self._lock:
            tts_backend = self._interviewer_tts
            pipeline = self._pipeline
        if tts_backend is None or pipeline is None:
            return False
        try:
            tts_backend.speak(cleaned, pipeline.current_stream_ms())
            return True
        except Exception:
            return False

    def push_browser_audio(self, pcm_bytes: bytes, *, tts_playing: bool = False) -> bool:
        with self._lock:
            src = self._browser_source
            pipeline = self._pipeline
            prev_tts = self._browser_tts_active
            self._browser_tts_active = bool(tts_playing)
        if src is None or pipeline is None:
            return False

        now_ms = int(pipeline.current_stream_ms())
        if tts_playing and not prev_tts:
            try:
                pipeline.echo_gate.on_tts_start(now_ms)
            except Exception:
                pass
        elif not tts_playing and prev_tts:
            try:
                pipeline.echo_gate.on_tts_end(now_ms)
            except Exception:
                pass

        if pcm_bytes:
            with self._turn_pcm_lock:
                if self._turn_recording and len(self._turn_pcm) < self.MAX_TURN_PCM_BYTES:
                    if tts_playing:
                        self._turn_pcm.extend(b"\x00" * len(pcm_bytes))
                    else:
                        self._turn_pcm.extend(pcm_bytes)
            src.push_pcm(pcm_bytes)
        return True

    def drain_browser_audio(self, max_wait_s: float = 0.4) -> int:
        """Briefly drain queued browser PCM frames and return true audio end_ms."""
        with self._lock:
            pipeline = self._pipeline
            src = self._browser_source
        if pipeline is None:
            return 0
        if src is not None:
            drain_deadline = time.monotonic() + max(0.05, float(max_wait_s))
            while time.monotonic() < drain_deadline and not src._queue.empty():
                time.sleep(0.025)
            time.sleep(0.04)
        return int(pipeline.current_stream_ms())

    def transcribe_turn_buffer(self) -> tuple[list[Any] | None, int, int]:
        """Run one clean full-utterance Whisper pass over the active turn's buffered PCM."""
        with self._turn_pcm_lock:
            self._turn_recording = False
            raw_pcm = bytes(self._turn_pcm)
            turn_start_ms = int(self._turn_pcm_start_ms)
            self._turn_pcm.clear()

        with self._lock:
            pipeline = self._pipeline
            model_name = self._whisper_model
            shared = self._shared_model

        if not AUDIO_IMPORTS_OK or WordToken is None or pipeline is None:
            return None, turn_start_ms, turn_start_ms

        n_samples = len(raw_pcm) // 2
        if n_samples < int(0.35 * 16000):
            return None, turn_start_ms, turn_start_ms

        import numpy as np

        audio_i16 = np.frombuffer(raw_pcm[: n_samples * 2], dtype="<i2")
        audio_f32 = audio_i16.astype(np.float32) / 32768.0
        nz = np.flatnonzero(np.abs(audio_f32) > 0.003)
        if nz.size == 0:
            return None, turn_start_ms, turn_start_ms

        # Trim trailing silence past 0.35 s so Whisper never hallucinates on long silent tails.
        trim_end = min(audio_f32.size, int(nz[-1]) + int(0.35 * 16000))
        audio_f32 = audio_f32[:trim_end]
        if audio_f32.size < int(0.35 * 16000):
            return None, turn_start_ms, turn_start_ms

        turn_end_ms = turn_start_ms + int(round((audio_f32.size / 16000.0) * 1000.0))
        model = shared or _get_shared_whisper_model(model_name)
        if model is None:
            return None, turn_start_ms, turn_end_ms

        audio_for_whisper = normalize_stt_gain(audio_f32)
        initial_prompt = getattr(pipeline.stt, "initial_prompt", VERBATIM_INITIAL_PROMPT)
        decode_kwargs: dict[str, Any] = {
            "language": "en",
            "beam_size": 2,
            "word_timestamps": True,
            "initial_prompt": initial_prompt,
            "condition_on_previous_text": False,
            "temperature": 0.0,
            "repetition_penalty": 1.02,
            "no_repeat_ngram_size": 3,
            "no_speech_threshold": 0.72,
            "log_prob_threshold": -1.35,
            "compression_ratio_threshold": 2.2,
        }
        try:
            segments, _ = model.transcribe(audio_for_whisper, vad_filter=True, **decode_kwargs)
        except Exception:
            try:
                segments, _ = model.transcribe(audio_for_whisper, vad_filter=False, **decode_kwargs)
            except Exception:
                return None, turn_start_ms, turn_end_ms

        tokens: list[Any] = []
        last_norm: str | None = None
        identical_run = 0
        slice_dur_s = audio_f32.size / 16000.0
        for seg in segments:
            avg_lp = getattr(seg, "avg_logprob", None)
            if avg_lp is not None and float(avg_lp) < -1.25:
                continue
            if float(getattr(seg, "compression_ratio", 0.0) or 0.0) > 2.2:
                continue
            seg_lower = str(getattr(seg, "text", "") or "").strip().lower()
            if (
                "thank you for watching" in seg_lower
                or "thanks for watching" in seg_lower
                or "so much for watching" in seg_lower
            ):
                continue
            no_sp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            if seg_lower in ("thank you.", "thank you", "thanks.") and (
                no_sp > 0.45 or (avg_lp is not None and float(avg_lp) < -0.9)
            ):
                continue

            for w in getattr(seg, "words", None) or []:
                raw_text = str(getattr(w, "word", "") or "").strip()
                cleaned = raw_text.lstrip("-").strip()
                norm = normalize_token(cleaned)
                if not norm:
                    continue
                if norm == last_norm:
                    identical_run += 1
                    if identical_run >= 3:
                        continue
                else:
                    last_norm = norm
                    identical_run = 1
                prob = float(max(0.0, min(1.0, float(getattr(w, "probability", 1.0)))))
                if prob < 0.15 and not is_vocal_filler(norm):
                    continue
                raw_start = float(getattr(w, "start", 0.0))
                raw_end = float(getattr(w, "end", raw_start))
                if raw_start > slice_dur_s + 0.5:
                    continue
                s_ms = turn_start_ms + max(0, int(round(raw_start * 1000.0)))
                e_ms = max(s_ms, min(turn_end_ms, turn_start_ms + max(0, int(round(raw_end * 1000.0)))))
                tokens.append(WordToken(word=cleaned, start_ms=s_ms, end_ms=e_ms, probability=prob))

        clean_tokens = _dedupe_overlapping_words(tokens)
        return clean_tokens, turn_start_ms, turn_end_ms

    def wait_for_stt_flush(self, max_wait_s: float = 6.5) -> int:
        """Drain queued PCM, capture true audio end_ms, and flush STT tail."""
        with self._lock:
            pipeline = self._pipeline
            src = self._browser_source
        if pipeline is None:
            return 0
        if src is not None:
            drain_deadline = time.monotonic() + 0.8
            while time.monotonic() < drain_deadline and not src._queue.empty():
                time.sleep(0.03)
            time.sleep(0.06)
        turn_audio_end_ms = int(pipeline.current_stream_ms())
        if hasattr(pipeline.policy, "set_turn_active"):
            pipeline.policy.set_turn_active(False)
        # Push ~2.2s of trailing silence in browser mode so ChunkedEnglishSTT crosses its
        # hop_ms (2000ms) + lookahead (500ms) cleanly without clipping the end of an answer.
        if src is not None:
            src.push_pcm(b"\x00" * int(16000 * 2 * 2.2))
        deadline = time.monotonic() + max(0.5, float(max_wait_s))
        time.sleep(0.2)
        last_count = len(getattr(pipeline.stt, "all_words", ()))
        stable_since = time.monotonic()
        while time.monotonic() < deadline:
            src_empty = True if src is None else src._queue.empty()
            stt_q = getattr(pipeline, "_stt_queue", None)
            q_size = stt_q.qsize() if stt_q is not None else 0
            busy = bool(getattr(pipeline, "_stt_busy", False))
            cur_count = len(getattr(pipeline.stt, "all_words", ()))
            if cur_count != last_count or busy or q_size > 0 or not src_empty:
                if cur_count != last_count:
                    last_count = cur_count
                stable_since = time.monotonic()
            elif (time.monotonic() - stable_since) >= 0.25:
                break
            time.sleep(0.08)
        return turn_audio_end_ms

    def current_t_ms(self) -> int:
        with self._lock:
            pipeline = self._pipeline
        return int(pipeline.current_stream_ms()) if pipeline is not None else 0

    def get_turn_slice(
        self,
        start_ms: int,
        end_ms: int | None = None,
        *,
        clean_words: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Slice spoken words, fillers, WPM, and pauses for a single answer turn."""
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return {
                "answer_text": "",
                "word_count": 0,
                "fillers_count": 0,
                "wpm": None,
                "longest_pause_ms": 0,
                "start_ms": int(start_ms),
                "end_ms": int(end_ms or start_ms),
            }

        now_ms = int(end_ms if end_ms is not None else pipeline.current_stream_ms())
        word_end_bound = now_ms + (350 if end_ms is not None else 0)
        if clean_words is not None:
            words = _dedupe_overlapping_words(list(clean_words))
        else:
            words = _dedupe_overlapping_words(
                [
                    w for w in getattr(pipeline.stt, "all_words", ())
                    if int(w.end_ms) >= int(start_ms) and int(w.start_ms) <= word_end_bound
                ]
            )
        answer_text = " ".join(w.word for w in words).strip()
        wc = len(words)
        disfluencies = detect_disfluencies(words, utterance_start_ms=words[0].start_ms if words else start_ms)
        if clean_words is None:
            # Repetitions Whisper heard in one pass but "tidied away" in the stitched transcript.
            sightings = [
                h for h in getattr(pipeline.stt, "repetition_sightings", ())
                if float(getattr(h, "confidence", 0.0)) >= 0.65
                and int(h.t_ms) >= int(start_ms)
                and int(h.t_ms) <= word_end_bound
            ]
            if sightings and merge_repetition_sightings is not None:
                disfluencies = merge_repetition_sightings(disfluencies, sightings)
        fillers_count = len(disfluencies)

        pace_words = [
            w
            for w in words
            if (tok := normalize_token(w.word)) and not is_vocal_filler(tok)
        ]
        if len(pace_words) >= 10 and wc >= 2:
            raw_span_ms = max(0, int(words[-1].end_ms) - int(words[0].start_ms))
            avg_step_ms = (int(words[-1].start_ms) - int(words[0].start_ms)) / (wc - 1)
            last_dur_ms = max(0, int(words[-1].end_ms) - int(words[-1].start_ms))
            cadence_tail_ms = int(round(max(0.0, min(500.0, avg_step_ms - last_dur_ms))))
            spoken_span_ms = raw_span_ms + cadence_tail_ms
            wpm = round((len(pace_words) / (spoken_span_ms / 1000.0)) * 60.0, 1) if spoken_span_ms >= 4000 else None
        else:
            wpm = None

        speech_lo = int(words[0].start_ms) if words else int(start_ms)
        speech_hi = int(words[-1].end_ms) if words else now_ms
        pauses = [
            int(p.duration_ms)
            for p in getattr(pipeline.extractor, "pauses", ())
            if int(p.start_ms) >= speech_lo and int(p.end_ms) <= speech_hi
        ]
        longest_pause_ms = max(pauses, default=0)

        details = _turn_evidence(words, disfluencies, getattr(pipeline.extractor, "pauses", ()), speech_lo, speech_hi)

        return {
            "answer_text": answer_text,
            "word_count": wc,
            "fillers_count": fillers_count,
            "wpm": wpm,
            "longest_pause_ms": longest_pause_ms,
            "start_ms": int(start_ms),
            "end_ms": now_ms,
            **details,
        }

    def poll(self, turn_start_ms: int | None = None) -> dict[str, Any]:
        with self._lock:
            pipeline = self._pipeline
            running = self._running
            err = self._error
            tts_choice = self._tts_choice
            whisper_model = self._whisper_model
            mode = self._mode

        if pipeline is None:
            return {
                "ok": True,
                "running": False,
                "error": err,
                "mode": mode,
                "tts": tts_choice,
                "whisper_model": whisper_model,
                "t_ms": 0,
                "mic": {"is_speech": False, "rms_dbfs": -60.0, "active_pause_ms": 0, "gated_tts": False},
                "metrics": None,
                "session_score": None,
                "details": None,
                "transcript": {"text": "", "recent_words": [], "turn_words": [], "tentative_words": [], "word_count": 0},
                "alerts": [],
                "latest_alert": None,
                "spoken_cues_queue": [],
            }

        snap = pipeline.snapshot(turn_start_ms=turn_start_ms)
        return {
            "ok": True,
            "running": running,
            "error": err,
            "mode": mode,
            "tts": tts_choice,
            "whisper_model": whisper_model,
            **snap,
        }

    def stop(
        self,
        *,
        export_transcript: bool = True,
        transcript_output_path: str | Path = "outputs/transcript.json",
    ) -> dict[str, Any] | None:
        with self._turn_pcm_lock:
            self._turn_recording = False
            self._turn_pcm.clear()

        with self._lock:
            pipeline = self._pipeline
            browser_source = self._browser_source
            thread = self._thread
            interviewer_tts = self._interviewer_tts
            self._browser_source = None
            self._browser_tts_active = False
            self._interviewer_tts = None
        if browser_source is not None:
            try:
                browser_source.stop()
            except Exception:
                pass
        if interviewer_tts is not None:
            try:
                interviewer_tts.stop()
            except Exception:
                pass
        if pipeline is None:
            return None

        pipeline.request_stop()
        if thread is not None and thread.is_alive():
            thread.join(timeout=18.0)

        snap = pipeline.snapshot()
        words = list(getattr(pipeline.stt, "all_words", ()))
        transcript_path_str: str | None = None
        if export_transcript:
            dest = (
                Path(REPO_ROOT) / transcript_output_path
                if not os.path.isabs(str(transcript_output_path))
                else Path(transcript_output_path)
            )
            export_transcript_json(words=words, output_path=dest, duration_ms=snap["t_ms"])
            transcript_path_str = str(dest)

        with self._lock:
            summary = self._summary
            err = self._error
            self._running = False

        return {
            "ok": err is None,
            "error": err,
            "summary": summary,
            "session_score": (summary or {}).get("session_score") or snap.get("session_score"),
            "latest_metrics": snap.get("metrics"),
            "details": snap.get("details"),
            "alerts": (summary or {}).get("alerts") or snap.get("alerts", []),
            "transcript_text": snap["transcript"]["text"],
            "word_count": snap["transcript"]["word_count"],
            "transcript_path": transcript_path_str,
        }


def _turn_evidence(
    words: list[Any],
    disfluencies: Any,
    all_pauses: Any,
    start_ms: int,
    end_ms: int,
) -> dict[str, Any]:
    """Concrete evidence for feedback: which fillers, where they fell, and what surrounded the longest pause.

    Feedback that quotes the candidate ("…we ehm built the ehm…") is actionable; a count alone is not.
    """
    counts: dict[str, int] = {}
    for d in disfluencies:
        if d.kind in ("filler", "contextual_so"):
            key = str(d.text).lower()
            counts[key] = counts.get(key, 0) + 1
    filler_breakdown = dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    # The 6-word window around the densest cluster of fillers, with fillers wrapped in [brackets].
    filler_idx = {
        i
        for i, w in enumerate(words)
        for d in disfluencies
        if d.kind in ("filler", "contextual_so") and int(w.start_ms) >= int(d.t_ms) and int(w.end_ms) <= int(d.end_ms)
    }
    filler_example = ""
    if filler_idx:
        best_i, best_n = 0, -1
        for i in range(len(words)):
            n = sum(1 for j in range(i, min(len(words), i + 8)) if j in filler_idx)
            if n > best_n:
                best_i, best_n = i, n
        lo, hi = best_i, min(len(words), best_i + 8)
        parts = [f"[{words[j].word.strip()}]" if j in filler_idx else words[j].word.strip() for j in range(lo, hi)]
        filler_example = ("…" if lo > 0 else "") + " ".join(parts) + ("…" if hi < len(words) else "")

    # Words right before and after the longest silence inside this answer.
    pause_before, pause_after = "", ""
    in_turn = [p for p in all_pauses if int(p.start_ms) >= start_ms and int(p.end_ms) <= end_ms]
    if in_turn and words:
        longest = max(in_turn, key=lambda p: int(p.duration_ms))
        if int(longest.duration_ms) >= 1500:
            before = [w.word.strip() for w in words if int(w.end_ms) <= int(longest.start_ms)][-5:]
            after = [w.word.strip() for w in words if int(w.start_ms) >= int(longest.end_ms)][:4]
            pause_before, pause_after = " ".join(before), " ".join(after)

    return {
        "filler_breakdown": filler_breakdown,
        "filler_example": filler_example,
        "pause_before": pause_before,
        "pause_after": pause_after,
    }
