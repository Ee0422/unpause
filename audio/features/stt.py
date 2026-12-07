"""Chunked English-only `faster-whisper` wrapper (`audio/features/stt.py`).

Uses a minimal hesitation-only `initial_prompt`, `condition_on_previous_text=False`,
STT-only gain normalization, boundary-seam deduplication, and upstream VAD gating
so pure silence never invokes Whisper decoding.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
import zlib
from typing import Any, Literal

import numpy as np

from audio.features.disfluency import count_hedges, detect_disfluencies, is_vocal_filler, normalize_token
from audio.schemas import AudioFrame, DisfluencyHit, TranscriptWindow, WordToken

logger = logging.getLogger(__name__)

DEFAULT_WHISPER_MODEL = "tiny.en"
DEFAULT_CUDA_WHISPER_MODEL = "small.en"
# Omit uncommon spellings like "ehm" from tiny.en's initial_prompt: disfluency.py still catches them,
# whereas putting "ehm" in tiny.en's prompt reduced rushed-speech word recall on CPU.
VERBATIM_INITIAL_PROMPT = "Um, uh, er, ah, hmm."
MAX_CONSECUTIVE_IDENTICAL_TOKENS = 3

DevicePreference = Literal["auto", "cpu", "cuda"]


def default_cpu_threads() -> int:
    """Return balanced CPU thread count capped at 8 (~physical core or container vCPU quota)."""
    env_override = (os.getenv("UNPAUSE_WHISPER_THREADS") or "").strip()
    if env_override.isdigit() and int(env_override) > 0:
        return max(1, min(8, int(env_override)))

    logical = os.cpu_count() or 4
    est_physical = max(1, logical // 2) if logical >= 4 else logical

    if os.name == "posix":
        quota_vcpus: int | None = None
        try:
            with open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8") as f:
                parts = f.read().strip().split()
            if len(parts) >= 2 and parts[0] != "max":
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    quota_vcpus = max(1, math.ceil(q / p))
        except OSError:
            pass
        if quota_vcpus is None:
            try:
                with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="utf-8") as fq:
                    q = int(fq.read().strip())
                with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="utf-8") as fp:
                    p = int(fp.read().strip())
                if q > 0 and p > 0:
                    quota_vcpus = max(1, math.ceil(q / p))
            except OSError:
                pass
        if quota_vcpus is not None:
            est_physical = min(est_physical, quota_vcpus)

    return max(1, min(8, est_physical))


def _register_cuda_dll_dirs() -> None:
    """Register any already-installed NVIDIA cuBLAS/cuDNN DLL directories on Windows."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    for root_str in sys.path:
        if not root_str:
            continue
        root = os.path.abspath(root_str)
        for rel in (os.path.join("nvidia", "cublas", "bin"), os.path.join("nvidia", "cudnn", "bin")):
            candidate = os.path.join(root, rel)
            if os.path.isdir(candidate):
                try:
                    os.add_dll_directory(candidate)
                except OSError:
                    pass


def resolve_stt_runtime(
    device: DevicePreference | str = "auto",
    model_size: str | None = None,
    compute_type: str | None = None,
    cpu_threads: int | None = None,
) -> tuple[str, str, str, int, int, Any | None]:
    """Resolve STT device/model/compute_type/threads/hop_ms with CPU-first universal fallback."""
    pref = str(device or "auto").lower()
    if pref not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported device preference: {device!r}")

    threads = int(cpu_threads) if cpu_threads is not None else default_cpu_threads()
    cpu_model = model_size or DEFAULT_WHISPER_MODEL
    cpu_ct = compute_type if (pref == "cpu" and compute_type) else "int8"

    if pref == "cpu":
        return "cpu", cpu_model, cpu_ct, threads, 2000, None

    cuda_model = model_size or DEFAULT_CUDA_WHISPER_MODEL
    cuda_ct = compute_type or "float16"
    try:
        import ctranslate2
        from faster_whisper import WhisperModel

        if ctranslate2.get_cuda_device_count() <= 0:
            raise RuntimeError("No CUDA devices reported by ctranslate2")

        _register_cuda_dll_dirs()
        cuda_whisper = WhisperModel(cuda_model, device="cuda", compute_type=cuda_ct)
        smoke_segs, _ = cuda_whisper.transcribe(
            np.zeros(16000, dtype=np.float32),
            language="en",
            beam_size=1,
            word_timestamps=False,
            vad_filter=False,
        )
        list(smoke_segs)
        return "cuda", cuda_model, cuda_ct, threads, 1000, cuda_whisper
    except Exception as exc:
        logger.warning(
            "CUDA Whisper (%s/%s) unavailable or failed smoke check (%s); falling back to CPU (%s/int8, threads=%d).",
            cuda_model,
            cuda_ct,
            exc,
            cpu_model,
            threads,
        )
        return "cpu", cpu_model, "int8", threads, 2000, None


def merge_repetition_sightings(
    disfluencies: tuple[DisfluencyHit, ...] | list[DisfluencyHit],
    sightings: list[DisfluencyHit] | tuple[DisfluencyHit, ...],
) -> tuple[DisfluencyHit, ...]:
    """Add repetitions seen in earlier decode passes that the stitched transcript no longer contains."""
    merged = list(disfluencies)
    # Each repetition already in the transcript absorbs at most one matching sighting, so a stutter
    # like "we we we" (two hits ~200 ms apart) is never collapsed into one.
    unmatched = [d for d in merged if d.kind == "repetition"]
    for s in sightings:
        match = next((d for d in unmatched if d.text == s.text and abs(d.t_ms - s.t_ms) <= 700), None)
        if match is not None:
            unmatched.remove(match)
            continue
        merged.append(s)
    merged.sort(key=lambda h: (h.t_ms, h.kind))
    return tuple(merged)


def normalize_stt_gain(
    audio_f32: np.ndarray,
    target_dbfs: float = -20.0,
    max_gain_db: float = 18.0,
) -> np.ndarray:
    """Boost quiet voiced audio slices toward target_dbfs (capped at +max_gain_db) for Whisper only."""
    if audio_f32.size == 0:
        return audio_f32.copy()
    rms = float(np.sqrt(np.mean(audio_f32.astype(np.float64) ** 2)))
    if rms <= 1e-5:
        return audio_f32.copy()
    target_rms = 10.0 ** (target_dbfs / 20.0)
    max_linear_gain = 10.0 ** (max_gain_db / 20.0)
    gain = max(1.0, min(target_rms / rms, max_linear_gain))
    if gain <= 1.0001:
        return audio_f32.copy()
    return np.clip(audio_f32 * gain, -0.99, 0.99).astype(np.float32)


def _tokens_match_at_seam(prev_word: str, curr_word: str) -> bool:
    prev_norm = normalize_token(prev_word)
    curr_norm = normalize_token(curr_word)
    if not prev_norm or not curr_norm:
        return False
    if prev_norm == curr_norm:
        return True
    if len(prev_norm) >= 3 and len(curr_norm) >= 3:
        if prev_norm.startswith(curr_norm) or curr_norm.startswith(prev_norm):
            return abs(len(prev_norm) - len(curr_norm)) <= 2
    return False


def _temporal_overlap(prev: WordToken, curr: WordToken) -> bool:
    """Return True if two tokens actually overlap in time across a chunk seam."""
    # Ignore tokens strictly before `prev` in the left-overlap context window.
    if curr.end_ms <= prev.start_ms + 50:
        return False
    if curr.start_ms < prev.end_ms - 50:
        return True
    overlap_ms = min(prev.end_ms, curr.end_ms) - max(prev.start_ms, curr.start_ms)
    if overlap_ms <= 0:
        return False
    prev_dur = prev.end_ms - prev.start_ms
    curr_dur = curr.end_ms - curr.start_ms
    min_dur = min(prev_dur, curr_dur)
    if min_dur <= 0:
        return overlap_ms > 0
    return overlap_ms > 0.35 * min_dur


def stitch_chunk_words(
    committed: list[WordToken],
    decoded: list[WordToken],
    seam_ms: int,
    seam_window_ms: int = 350,
) -> list[WordToken]:
    """Commit decoded words past prior end_ms and resolve temporal/stem overlaps at seams."""
    if not committed:
        return list(decoded)
    if not decoded:
        return list(committed)

    result = list(committed)
    accepted: list[WordToken] = []
    seam_anchor_ms = max(seam_ms, result[-1].end_ms)

    for w in decoded:
        prev = result[-1]
        prev_end_ms = prev.end_ms
        mid_ms = (w.start_ms + w.end_ms) / 2.0

        # Resolve temporal overlap across chunk seam by keeping the higher-probability token.
        if len(accepted) == 0 and _temporal_overlap(prev, w):
            if w.probability > prev.probability:
                result[-1] = w
                seam_anchor_ms = max(seam_ms, w.end_ms)
            continue

        if w.end_ms <= prev_end_ms or mid_ms <= prev_end_ms - 80:
            continue

        # Suppress duplicate/split tokens ONLY at the chunk-overlap seam window,
        # never suppressing genuine mid-chunk repetitions inside `decoded`.
        in_seam_zone = (len(accepted) == 0) and (w.start_ms <= seam_anchor_ms + seam_window_ms)
        if in_seam_zone:
            recent_committed = result[-2:]
            is_seam_dup = any(
                (w.start_ms - p.end_ms) <= seam_window_ms
                and _tokens_match_at_seam(p.word, w.word)
                for p in recent_committed
            )
            if is_seam_dup:
                continue

        accepted.append(w)

    return result + accepted


class ChunkedEnglishSTT:
    """Streaming chunked English STT with overlap stitching and silence skip."""

    SAMPLE_RATE_HZ = 16000

    def __init__(
        self,
        model_size: str | None = None,
        device: DevicePreference | str = "auto",
        compute_type: str | None = None,
        cpu_threads: int | None = None,
        window_ms: int = 8000,
        chunk_ms: int = 4000,
        overlap_ms: int = 1500,
        hop_ms: int | None = None,
        right_lookahead_ms: int = 500,
        initial_prompt: str = VERBATIM_INITIAL_PROMPT,
        model: Any | None = None,
    ) -> None:
        if model is not None:
            resolved_device = device if device in ("cpu", "cuda") else "cpu"
            resolved_model = model_size or DEFAULT_WHISPER_MODEL
            resolved_ct = compute_type or "int8"
            resolved_threads = int(cpu_threads) if cpu_threads is not None else default_cpu_threads()
            recommended_hop = 2000
            preloaded = model
        else:
            (
                resolved_device,
                resolved_model,
                resolved_ct,
                resolved_threads,
                recommended_hop,
                preloaded,
            ) = resolve_stt_runtime(
                device=device,
                model_size=model_size,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
            )

        self.requested_device = str(device)
        self.model_size = resolved_model
        self.device = resolved_device
        self.compute_type = resolved_ct
        self.cpu_threads = int(resolved_threads)
        self.window_ms = int(window_ms)
        self.chunk_ms = int(chunk_ms)
        self.overlap_ms = int(overlap_ms)
        self.hop_ms = int(recommended_hop if hop_ms is None else hop_ms)
        self.right_lookahead_ms = max(0, int(right_lookahead_ms))
        self.initial_prompt = initial_prompt
        self._model = preloaded

        self._max_slice_samples = int((self.chunk_ms + self.overlap_ms) * self.SAMPLE_RATE_HZ / 1000)
        self.reset()

    def reset(self) -> None:
        self._audio_chunks: list[np.ndarray] = []
        self._buffered_samples = 0
        self._buffer_start_ms = 0
        self._buffer_end_ms: int | None = None
        self._last_hop_ms = 0
        self._last_commit_ms = 0
        self._first_speech_ms: int | None = None
        self._last_voiced_ms: int | None = None
        self._voiced_frames_in_hop = 0
        self._all_words: list[WordToken] = []
        self._rolling_words: list[WordToken] = []
        # Repetitions heard in ANY decode pass. Whisper often transcribes "we we we" correctly at the
        # unstable right edge of one chunk, then "tidies" it to "we" when the next chunk re-decodes the
        # same audio, so the stitched transcript alone loses most stutters.
        self._repetition_sightings: list[DisfluencyHit] = []
        self._decode_calls = 0
        self._total_stt_compute_s = 0.0
        self._buffer_resets = 0
        self._clamped_word_timestamps = 0
        self._skipped_silent_hops = 0
        self._skipped_short_slices = 0
        self._decode_errors = 0
        self._loop_tokens_dropped = 0
        self._hallucinated_segments = 0

    @property
    def resolved_device(self) -> str:
        return self.device

    @property
    def resolved_model_size(self) -> str:
        return self.model_size

    @property
    def loop_tokens_dropped(self) -> int:
        return self._loop_tokens_dropped

    @property
    def repetition_sightings(self) -> tuple[DisfluencyHit, ...]:
        return tuple(self._repetition_sightings)

    def _record_repetition_sightings(self, segments: list[list[WordToken]]) -> None:
        """Keep repetitions from one decode pass, de-duplicated only against EARLIER passes.

        Detection runs per Whisper segment: a word duplicated across a segment boundary
        ("…shipped the critical. | critical.") is a decoding artifact, not a stutter.
        """
        earlier = list(self._repetition_sightings)
        for seg_words in segments:
            for hit in detect_disfluencies(seg_words):
                if hit.kind != "repetition" or hit.confidence < 0.3:
                    continue
                if any(h.text == hit.text and abs(h.t_ms - hit.t_ms) <= 700 for h in earlier):
                    continue
                self._repetition_sightings.append(hit)

    @property
    def all_words(self) -> tuple[WordToken, ...]:
        return tuple(self._all_words)

    @property
    def decode_calls(self) -> int:
        return self._decode_calls

    @property
    def total_stt_compute_s(self) -> float:
        return self._total_stt_compute_s

    @property
    def buffer_resets(self) -> int:
        return self._buffer_resets

    @property
    def clamped_word_timestamps(self) -> int:
        return self._clamped_word_timestamps

    @property
    def skipped_silent_hops(self) -> int:
        return self._skipped_silent_hops

    @property
    def skipped_short_slices(self) -> int:
        return self._skipped_short_slices

    @property
    def decode_errors(self) -> int:
        return self._decode_errors

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def _get_slice_audio(self) -> tuple[np.ndarray, int]:
        if not self._audio_chunks:
            return np.zeros(0, dtype=np.float32), self._buffer_start_ms
        joined = np.concatenate(self._audio_chunks)
        if joined.size > self._max_slice_samples:
            trim = joined.size - self._max_slice_samples
            joined = joined[trim:]
            self._audio_chunks = [joined]
            self._buffered_samples = int(joined.size)
        if self._buffer_end_ms is not None:
            self._buffer_start_ms = max(
                0,
                self._buffer_end_ms - int(round(joined.size * 1000.0 / self.SAMPLE_RATE_HZ)),
            )
        return joined, self._buffer_start_ms

    def _decode_and_stitch(self, t_now_ms: int, final: bool = False) -> None:
        audio_slice, slice_start_ms = self._get_slice_audio()
        trim_end_ms = t_now_ms
        if self._last_voiced_ms is not None:
            trim_end_ms = min(t_now_ms, self._last_voiced_ms + 160)
            keep_samples = int(round((trim_end_ms - slice_start_ms) * self.SAMPLE_RATE_HZ / 1000.0))
            if keep_samples > 0 and keep_samples < audio_slice.size:
                audio_slice = audio_slice[:keep_samples]

        if audio_slice.size < int(0.4 * self.SAMPLE_RATE_HZ):
            self._skipped_short_slices += 1
            return

        slice_dur_s = audio_slice.size / float(self.SAMPLE_RATE_HZ)
        slice_end_ms = slice_start_ms + int(round(slice_dur_s * 1000.0))

        audio_for_whisper = normalize_stt_gain(audio_slice)
        model = self._ensure_model()
        no_repeat_ngram = 0 if "tiny" in self.model_size else 3
        t0 = time.perf_counter()
        try:
            raw_segments, _ = model.transcribe(
                audio_for_whisper,
                language="en",
                beam_size=1,
                word_timestamps=True,
                initial_prompt=self.initial_prompt,
                condition_on_previous_text=False,
                vad_filter=False,
                temperature=0.0,
                repetition_penalty=1.02,
                no_repeat_ngram_size=no_repeat_ngram,
                no_speech_threshold=0.75,
                log_prob_threshold=-1.5,
                compression_ratio_threshold=2.4,
            )
        except Exception as exc:
            self._decode_errors += 1
            logger.warning("ChunkedEnglishSTT decode failed at %d ms: %s", t_now_ms, exc)
            return

        segments = list(raw_segments)
        if len(segments) >= 2:
            joined_text = " ".join(str(getattr(s, "text", "")).strip() for s in segments).strip()
            if len(joined_text) >= 60:
                encoded = joined_text.encode("utf-8")
                comp_ratio = len(encoded) / float(max(1, len(zlib.compress(encoded))))
                if comp_ratio > 2.4:
                    dropped = sum(len(getattr(s, "words", None) or []) for s in segments)
                    self._loop_tokens_dropped += dropped
                    self._decode_calls += 1
                    self._total_stt_compute_s += time.perf_counter() - t0
                    logger.warning(
                        "ChunkedEnglishSTT discarded multi-segment repetition loop at %d ms (comp_ratio=%.2f)",
                        t_now_ms,
                        comp_ratio,
                    )
                    return

        safe_end_ms = t_now_ms if final else max(slice_start_ms, t_now_ms - self.right_lookahead_ms)
        decoded_words: list[WordToken] = []
        last_norm: str | None = None
        identical_run = 0
        heard_segments: list[list[WordToken]] = []  # includes the not-yet-committed right edge
        for seg in segments:
            avg_lp = getattr(seg, "avg_logprob", None)
            if avg_lp is not None and float(avg_lp) < -1.25:
                continue
            seg_lower = str(getattr(seg, "text", "")).strip().lower()
            if (
                "thank you for watching" in seg_lower
                or "thanks for watching" in seg_lower
                or "so much for watching" in seg_lower
            ):
                continue
            # With a single decoding temperature, faster-whisper still returns segments that FAILED the
            # compression-ratio check: looping hallucinations ("the first time the first time …"),
            # typically over audio muted while a cue plays. Drop them.
            if float(getattr(seg, "compression_ratio", 0.0) or 0.0) > 2.4:
                self._hallucinated_segments += 1
                continue
            heard_words: list[WordToken] = []
            heard_segments.append(heard_words)
            for w in getattr(seg, "words", None) or []:
                raw_text = str(getattr(w, "word", "")).strip()
                cleaned = raw_text.lstrip("-").strip()
                norm = normalize_token(cleaned)
                if not norm:
                    continue
                if norm == last_norm:
                    identical_run += 1
                    if identical_run >= MAX_CONSECUTIVE_IDENTICAL_TOKENS:
                        self._loop_tokens_dropped += 1
                        continue
                else:
                    last_norm = norm
                    identical_run = 1
                prob = float(max(0.0, min(1.0, float(getattr(w, "probability", 1.0)))))
                if prob < 0.15 and not is_vocal_filler(norm):
                    continue
                raw_start = float(getattr(w, "start", 0.0))
                raw_end = float(getattr(w, "end", raw_start))
                if not (math.isfinite(raw_start) and math.isfinite(raw_end)):
                    continue
                if raw_start > slice_dur_s + 0.5:
                    continue
                unclamped_start_ms = slice_start_ms + max(0, int(round(raw_start * 1000.0)))
                unclamped_end_ms = slice_start_ms + max(0, int(round(raw_end * 1000.0)))
                start_ms = min(max(unclamped_start_ms, slice_start_ms), slice_end_ms)
                end_ms = min(max(unclamped_end_ms, start_ms), slice_end_ms)
                if start_ms != unclamped_start_ms or end_ms != unclamped_end_ms:
                    self._clamped_word_timestamps += 1
                heard_words.append(WordToken(word=cleaned, start_ms=start_ms, end_ms=end_ms, probability=prob))
                if not final and ((start_ms + end_ms) / 2.0) > safe_end_ms:
                    continue
                if (
                    decoded_words
                    and start_ms == end_ms == decoded_words[-1].start_ms
                    and norm == normalize_token(decoded_words[-1].word)
                ):
                    continue
                decoded_words.append(
                    WordToken(word=cleaned, start_ms=start_ms, end_ms=end_ms, probability=prob)
                )

        self._decode_calls += 1
        self._total_stt_compute_s += time.perf_counter() - t0
        self._record_repetition_sightings(heard_segments)

        self._all_words = stitch_chunk_words(
            committed=self._all_words,
            decoded=decoded_words,
            seam_ms=self._last_commit_ms,
            seam_window_ms=350,
        )
        self._all_words.sort(key=lambda w: (w.start_ms, w.end_ms))
        self._last_commit_ms = max(self._last_commit_ms, min(trim_end_ms, safe_end_ms))

    def _build_window(self, t_now_ms: int) -> TranscriptWindow:
        win_start = max(0, t_now_ms - self.window_ms)
        self._rolling_words = [w for w in self._all_words if w.end_ms >= win_start]

        if self._first_speech_ms is None:
            effective_window_ms = 0
        else:
            origin_ms = self._first_speech_ms
            if self._rolling_words:
                origin_ms = min(origin_ms, self._rolling_words[0].start_ms)
            effective_window_ms = min(self.window_ms, max(0, t_now_ms - origin_ms))

        utterance_start = self._first_speech_ms if self._first_speech_ms is not None else win_start
        disfluencies = merge_repetition_sightings(
            detect_disfluencies(self._rolling_words, utterance_start_ms=utterance_start),
            [h for h in self._repetition_sightings if h.end_ms >= win_start and h.t_ms <= t_now_ms],
        )
        filler_hits = [d for d in disfluencies if d.kind in ("filler", "contextual_so")]
        rep_hits = [d for d in disfluencies if d.kind == "repetition"]

        filler_spans = [(d.t_ms, d.end_ms) for d in filler_hits]
        non_filler_probs = [
            w.probability
            for w in self._rolling_words
            if not any(w.start_ms >= fs and w.end_ms <= fe for fs, fe in filler_spans)
        ]
        if non_filler_probs:
            mean_conf = float(sum(non_filler_probs) / len(non_filler_probs))
        elif self._rolling_words:
            mean_conf = float(sum(w.probability for w in self._rolling_words) / len(self._rolling_words))
        else:
            mean_conf = 1.0

        return TranscriptWindow(
            window_start_ms=win_start,
            window_end_ms=t_now_ms,
            effective_window_ms=effective_window_ms,
            text=" ".join(w.word for w in self._rolling_words),
            words=tuple(self._rolling_words),
            disfluencies=disfluencies,
            word_count=len(self._rolling_words),
            filler_count=len(filler_hits),
            repetition_count=len(rep_hits),
            hedge_count=count_hedges(self._rolling_words),
            mean_word_confidence=float(max(0.0, min(1.0, mean_conf))),
            language="en",
        )

    def push_frame(self, frame: AudioFrame, is_speech: bool) -> TranscriptWindow | None:
        """Buffer one 32 ms frame and emit a `TranscriptWindow` on every `hop_ms`."""
        t_now_ms = frame.t_ms + frame.duration_ms
        if self._buffer_end_ms is not None and frame.t_ms > self._buffer_end_ms:
            gap_ms = frame.t_ms - self._buffer_end_ms
            if gap_ms >= 500:
                if self._voiced_frames_in_hop > 0 or (
                    self._last_voiced_ms is not None and self._last_commit_ms < self._last_voiced_ms
                ):
                    self._decode_and_stitch(t_now_ms=self._buffer_end_ms, final=True)
                self._audio_chunks.clear()
                self._buffered_samples = 0
                self._buffer_start_ms = frame.t_ms
                self._buffer_resets += 1
                if gap_ms >= self.hop_ms:
                    self._last_hop_ms = frame.t_ms
                    self._voiced_frames_in_hop = 0
            else:
                pad_samples = int(round(gap_ms * self.SAMPLE_RATE_HZ / 1000.0))
                if pad_samples > 0:
                    self._audio_chunks.append(np.zeros(pad_samples, dtype=np.float32))
                    self._buffered_samples += pad_samples

        if frame.is_gated_tts:
            samples = np.zeros(round(frame.sample_rate_hz * frame.duration_ms / 1000.0), dtype=np.float32)
        else:
            samples = np.frombuffer(frame.pcm_s16le, dtype=np.int16).astype(np.float32) / 32768.0
            if is_speech:
                self._voiced_frames_in_hop += 1
                self._last_voiced_ms = t_now_ms
                if self._first_speech_ms is None:
                    self._first_speech_ms = frame.t_ms

        if not self._audio_chunks:
            self._buffer_start_ms = frame.t_ms
        self._audio_chunks.append(samples)
        self._buffered_samples += int(samples.size)
        self._buffer_end_ms = t_now_ms

        if t_now_ms - self._last_hop_ms < self.hop_ms:
            return None

        if self._voiced_frames_in_hop > 0:
            self._decode_and_stitch(t_now_ms=t_now_ms)
        else:
            self._skipped_silent_hops += 1

        self._last_hop_ms = t_now_ms
        self._voiced_frames_in_hop = 0
        return self._build_window(t_now_ms=t_now_ms)

    def flush(self, t_now_ms: int) -> TranscriptWindow:
        """Flush any trailing voiced hop or lookahead tail at the end of an offline clip."""
        if self._voiced_frames_in_hop > 0 or (
            self._last_voiced_ms is not None and self._last_commit_ms < self._last_voiced_ms
        ):
            self._decode_and_stitch(t_now_ms=t_now_ms, final=True)
            self._voiced_frames_in_hop = 0
            self._last_hop_ms = t_now_ms
        return self._build_window(t_now_ms=t_now_ms)
