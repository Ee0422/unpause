"""Chunked English-only `faster-whisper` wrapper (`audio/features/stt.py`).

Uses a verbatim disfluency `initial_prompt`, `condition_on_previous_text=False`,
and upstream VAD gating so pure silence never invokes Whisper decoding.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from audio.features.disfluency import count_hedges, detect_disfluencies
from audio.schemas import AudioFrame, TranscriptWindow, WordToken

DEFAULT_WHISPER_MODEL = "tiny.en"
VERBATIM_INITIAL_PROMPT = (
    "Umm, uh, let me think, like, er, ah, so, you know, I mean, basically, well..."
)


class ChunkedEnglishSTT:
    """Streaming chunked English STT with overlap stitching and silence skip."""

    SAMPLE_RATE_HZ = 16000

    def __init__(
        self,
        model_size: str = DEFAULT_WHISPER_MODEL,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        window_ms: int = 10000,
        chunk_ms: int = 4000,
        overlap_ms: int = 500,
        hop_ms: int = 2000,
        initial_prompt: str = VERBATIM_INITIAL_PROMPT,
        model: Any | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = int(cpu_threads)
        self.window_ms = int(window_ms)
        self.chunk_ms = int(chunk_ms)
        self.overlap_ms = int(overlap_ms)
        self.hop_ms = int(hop_ms)
        self.initial_prompt = initial_prompt
        self._model = model

        self._max_slice_samples = int((self.chunk_ms + self.overlap_ms) * self.SAMPLE_RATE_HZ / 1000)
        self.reset()

    def reset(self) -> None:
        self._audio_chunks: list[np.ndarray] = []
        self._buffered_samples = 0
        self._buffer_start_ms = 0
        self._last_hop_ms = 0
        self._last_commit_ms = 0
        self._first_speech_ms: int | None = None
        self._voiced_frames_in_hop = 0
        self._all_words: list[WordToken] = []
        self._rolling_words: list[WordToken] = []
        self._decode_calls = 0
        self._total_stt_compute_s = 0.0

    @property
    def all_words(self) -> tuple[WordToken, ...]:
        return tuple(self._all_words)

    @property
    def decode_calls(self) -> int:
        return self._decode_calls

    @property
    def total_stt_compute_s(self) -> float:
        return self._total_stt_compute_s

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
            self._buffer_start_ms += int(round(trim * 1000.0 / self.SAMPLE_RATE_HZ))
            self._audio_chunks = [joined]
            self._buffered_samples = int(joined.size)
        return joined, self._buffer_start_ms

    def _decode_and_stitch(self, t_now_ms: int) -> None:
        audio_slice, slice_start_ms = self._get_slice_audio()
        if audio_slice.size < int(0.4 * self.SAMPLE_RATE_HZ):
            return

        model = self._ensure_model()
        t0 = time.perf_counter()
        raw_segments, _ = model.transcribe(
            audio_slice,
            language="en",
            beam_size=1,
            word_timestamps=True,
            initial_prompt=self.initial_prompt,
            condition_on_previous_text=False,
            vad_filter=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

        decoded_words: list[WordToken] = []
        for seg in raw_segments:
            for w in getattr(seg, "words", None) or []:
                text = str(getattr(w, "word", "")).strip()
                if not text:
                    continue
                start_ms = slice_start_ms + max(0, int(round(float(w.start) * 1000.0)))
                end_ms = slice_start_ms + max(0, int(round(float(w.end) * 1000.0)))
                if end_ms < start_ms:
                    end_ms = start_ms
                prob = float(max(0.0, min(1.0, float(getattr(w, "probability", 1.0)))))
                decoded_words.append(
                    WordToken(word=text, start_ms=start_ms, end_ms=end_ms, probability=prob)
                )

        self._decode_calls += 1
        self._total_stt_compute_s += time.perf_counter() - t0

        commit_cutoff_ms = max(slice_start_ms, self._last_commit_ms - 150)
        self._all_words = [
            w for w in self._all_words if ((w.start_ms + w.end_ms) / 2.0) < commit_cutoff_ms
        ]
        for w in decoded_words:
            mid_ms = (w.start_ms + w.end_ms) / 2.0
            if mid_ms >= commit_cutoff_ms:
                self._all_words.append(w)

        self._all_words.sort(key=lambda w: (w.start_ms, w.end_ms))
        self._last_commit_ms = t_now_ms

    def _build_window(self, t_now_ms: int) -> TranscriptWindow:
        win_start = max(0, t_now_ms - self.window_ms)
        self._rolling_words = [w for w in self._all_words if w.end_ms >= win_start]

        if self._first_speech_ms is None:
            effective_window_ms = 0
        else:
            effective_window_ms = min(self.window_ms, max(0, t_now_ms - self._first_speech_ms))

        utterance_start = self._first_speech_ms if self._first_speech_ms is not None else win_start
        disfluencies = detect_disfluencies(self._rolling_words, utterance_start_ms=utterance_start)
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
        if frame.is_gated_tts:
            samples = np.zeros(round(frame.sample_rate_hz * frame.duration_ms / 1000.0), dtype=np.float32)
        else:
            samples = np.frombuffer(frame.pcm_s16le, dtype=np.int16).astype(np.float32) / 32768.0
            if is_speech:
                self._voiced_frames_in_hop += 1
                if self._first_speech_ms is None:
                    self._first_speech_ms = frame.t_ms

        if not self._audio_chunks:
            self._buffer_start_ms = frame.t_ms
        self._audio_chunks.append(samples)
        self._buffered_samples += int(samples.size)

        if t_now_ms - self._last_hop_ms < self.hop_ms:
            return None

        if self._voiced_frames_in_hop > 0:
            self._decode_and_stitch(t_now_ms=t_now_ms)

        self._last_hop_ms = t_now_ms
        self._voiced_frames_in_hop = 0
        return self._build_window(t_now_ms=t_now_ms)

    def flush(self, t_now_ms: int) -> TranscriptWindow:
        """Flush any trailing voiced hop at the end of an offline clip."""
        if self._voiced_frames_in_hop > 0:
            self._decode_and_stitch(t_now_ms=t_now_ms)
            self._voiced_frames_in_hop = 0
            self._last_hop_ms = t_now_ms
        return self._build_window(t_now_ms=t_now_ms)
