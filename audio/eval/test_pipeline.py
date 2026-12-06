"""End-to-end pipeline integration, CLI, echo-gate isolation, and thread-shutdown tests."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from typing import Iterator
from unittest import mock

import numpy as np

from ai.fusion import load_signal_events
from audio.capture.replay import WavReplaySource
from audio.features.stt import ChunkedEnglishSTT, resolve_stt_runtime
from audio.feedback.echo_gate import HalfDuplexEchoGate
from audio.feedback.tts import KokoroTTSBackend, MockTTSBackend, WindowsSapiTTSBackend
from audio.main import AudioCoachPipeline, main as audio_main
from audio.schemas import AudioFrame, TranscriptWindow

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_RATE_HZ = 16000


def _write_tone_wav(path: Path, duration_s: float = 8.0, f0_hz: float = 180.0) -> None:
    n = int(round(duration_s * SAMPLE_RATE_HZ))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE_HZ
    sig = (
        1.00 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.35 * np.sin(2.0 * math.pi * (2.0 * f0_hz) * t)
    )
    rms = float(np.sqrt(np.mean(sig * sig)))
    target_rms = 10.0 ** (-16.0 / 20.0)
    pcm = np.clip(sig * (target_rms / rms), -1.0, 1.0)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes((pcm * 32767.0).astype(np.int16).tobytes())


class _FakeWord:
    def __init__(self, word: str, start: float, end: float, probability: float = 0.95) -> None:
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class _FakeSegment:
    def __init__(self, words: list[_FakeWord]) -> None:
        self.text = " ".join(w.word for w in words)
        self.words = words


class _FakeFastWhisperModel:
    def transcribe(self, audio_slice: np.ndarray, **kwargs):
        return [_FakeSegment([_FakeWord("testing", 0.1, 0.35, 0.95)])], None


class _RecordingSTT(ChunkedEnglishSTT):
    """Instrumented ChunkedEnglishSTT recording every frame timestamp that reaches STT."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.received_t_ms: list[int] = []

    def push_frame(self, frame: AudioFrame, is_speech: bool) -> TranscriptWindow | None:
        self.received_t_ms.append(frame.t_ms)
        return super().push_frame(frame, is_speech)


class _ScheduledTtsReplaySource:
    """Wraps WavReplaySource and triggers echo_gate TTS start/end at scheduled stream timestamps."""

    def __init__(self, wav_path: Path, echo_gate: HalfDuplexEchoGate, tts_start_ms: int, tts_end_ms: int) -> None:
        self._inner = WavReplaySource(wav_path, frame_ms=32, realtime=False)
        self._gate = echo_gate
        self._tts_start_ms = tts_start_ms
        self._tts_end_ms = tts_end_ms

    @property
    def dropped_frames(self) -> int:
        return self._inner.dropped_frames

    def stop(self) -> None:
        self._inner.stop()

    def frames(self) -> Iterator[AudioFrame]:
        started = False
        ended = False
        for fr in self._inner.frames():
            if not started and fr.t_ms >= self._tts_start_ms:
                self._gate.on_tts_start(self._tts_start_ms)
                started = True
            if not ended and fr.t_ms >= self._tts_end_ms:
                self._gate.on_tts_end(self._tts_end_ms)
                ended = True
            yield fr


def _build_concatenated_wav(src_paths: list[Path], out_path: Path, target_duration_s: float) -> None:
    """Concatenate 16 kHz mono PCM .wav clips sequentially until reaching target_duration_s."""
    target_samples = int(round(target_duration_s * SAMPLE_RATE_HZ))
    clips: list[np.ndarray] = []
    for p in src_paths:
        with wave.open(str(p), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getframerate() == SAMPLE_RATE_HZ
            clips.append(np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16))
    parts: list[np.ndarray] = []
    collected = 0
    idx = 0
    while collected < target_samples:
        clip = clips[idx % len(clips)]
        take = min(clip.size, target_samples - collected)
        parts.append(clip[:take])
        collected += take
        idx += 1
    pcm = np.concatenate(parts)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm.tobytes())


class _TimedSpeechWhisperModel:
    """Fake Whisper model emitting deterministic words tied to slice length plus optional out-of-bounds word."""

    def __init__(self, inject_hallucinated_future: bool = False) -> None:
        self.inject_hallucinated_future = inject_hallucinated_future

    def transcribe(self, audio_slice: np.ndarray, **kwargs):
        slice_dur_s = max(0.5, float(audio_slice.size) / float(SAMPLE_RATE_HZ))
        words = [_FakeWord("hello", max(0.05, slice_dur_s - 0.8), max(0.25, slice_dur_s - 0.55), 0.96)]
        if self.inject_hallucinated_future:
            words.append(_FakeWord("clamped", max(0.3, slice_dur_s - 0.4), slice_dur_s + 2.5, 0.92))
            words.append(_FakeWord("hallucinated", slice_dur_s + 5.0, slice_dur_s + 5.4, 0.92))
        return [_FakeSegment(words)], None


class _FailOnceSTT(_RecordingSTT):
    def __init__(self, fail_at_call: int = 40, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._fail_at_call = fail_at_call
        self._calls = 0

    def push_frame(self, frame: AudioFrame, is_speech: bool) -> TranscriptWindow | None:
        self._calls += 1
        if self._calls == self._fail_at_call:
            raise RuntimeError("injected transient STT failure")
        return super().push_frame(frame, is_speech)


class _EnduranceScheduledSource:
    """Replays a long .wav while injecting normal TTS mutes and one hung TTS start."""

    def __init__(self, wav_path: Path, echo_gate: HalfDuplexEchoGate) -> None:
        self._inner = WavReplaySource(wav_path, frame_ms=32, realtime=False)
        self._gate = echo_gate
        self._normal_windows = [(25000, 27200), (55000, 57200), (82000, 84200)]
        self._hung_start_ms = 98000

    @property
    def dropped_frames(self) -> int:
        return self._inner.dropped_frames

    def stop(self) -> None:
        self._inner.stop()

    def frames(self) -> Iterator[AudioFrame]:
        started = [False] * len(self._normal_windows)
        ended = [False] * len(self._normal_windows)
        hung_started = False
        for fr in self._inner.frames():
            for i, (s_ms, e_ms) in enumerate(self._normal_windows):
                if not started[i] and fr.t_ms >= s_ms:
                    self._gate.on_tts_start(s_ms)
                    started[i] = True
                if not ended[i] and fr.t_ms >= e_ms:
                    self._gate.on_tts_end(e_ms)
                    ended[i] = True
            if not hung_started and fr.t_ms >= self._hung_start_ms:
                # Deliberately omit on_tts_end so HalfDuplexEchoGate watchdog must recover.
                self._gate.on_tts_start(self._hung_start_ms)
                hung_started = True
            yield fr


class TestAudioPipelineIntegration(unittest.TestCase):
    def test_replay_filler_heavy_cli_and_ai_fusion_compat(self) -> None:
        wav_path = FIXTURES_DIR / "filler_heavy.wav"
        self.assertTrue(wav_path.exists(), f"Missing fixture: {wav_path}")

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "audio_features.json"
            rc = audio_main(
                [
                    "--mode",
                    "replay",
                    "--wav",
                    str(wav_path),
                    "--tts",
                    "mock",
                    "--whisper-model",
                    "tiny.en",
                    "--device",
                    "cpu",
                    "--output",
                    str(out_json),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.exists())

            events, found = load_signal_events(out_json, default_source="audio")
            self.assertTrue(found)
            self.assertGreater(len(events), 0)
            self.assertTrue(all(ev["source"] == "audio" for ev in events))
            self.assertIn("filler_word", {ev["type"] for ev in events})

            raw_items = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIsInstance(raw_items, list)
            self.assertTrue(all({"t_ms", "type", "value", "source"} <= set(item) for item in raw_items))

    def test_replay_baseline_steady_zero_alerts(self) -> None:
        wav_path = FIXTURES_DIR / "baseline_steady.wav"
        self.assertTrue(wav_path.exists(), f"Missing fixture: {wav_path}")

        gate = HalfDuplexEchoGate(tail_guard_ms=400)
        tts = MockTTSBackend(echo_gate=gate)
        pipeline = AudioCoachPipeline(
            vad_backend="auto",
            whisper_model="tiny.en",
            device="cpu",
            tts_backend=tts,
            echo_gate=gate,
            async_stt=False,
            quiet=True,
        )
        source = WavReplaySource(wav_path, realtime=False)
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "baseline_features.json"
            summary = pipeline.run(source=source, output_path=out_json)

        self.assertEqual(summary["session_score"]["total_alerts_triggered"], 0)
        self.assertEqual(summary["alerts"], [])
        self.assertEqual(summary["dropped_frames"], 0)
        self.assertEqual(tts.spoken_cues, [])

    def test_echo_gate_pause_isolation_and_zero_stt_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "echo_test.wav"
            _write_tone_wav(wav_path, duration_s=8.0)

            gate = HalfDuplexEchoGate(tail_guard_ms=400)
            tts = MockTTSBackend(echo_gate=gate)
            stt = _RecordingSTT(model=_FakeFastWhisperModel())
            pipeline = AudioCoachPipeline(
                vad_backend="energy",
                tts_backend=tts,
                echo_gate=gate,
                stt=stt,
                async_stt=False,
                quiet=True,
            )

            # TTS active 3000..5000 ms + 400 ms tail guard -> muted across [3000, 5400) ms
            source = _ScheduledTtsReplaySource(
                wav_path=wav_path,
                echo_gate=gate,
                tts_start_ms=3000,
                tts_end_ms=5000,
            )
            summary = pipeline.run(source=source, output_path=None)

            # 2400 ms mute window / 32 ms = 75 frames gated
            self.assertEqual(summary["gated_frames"], 75)
            leaked = [t for t in stt.received_t_ms if 3000 <= t < 5400]
            self.assertEqual(leaked, [])
            # Zero words transcribed inside the muted + 400 ms tail window
            words_in_mute = [w for w in stt.all_words if 3000 <= w.start_ms < 5400]
            self.assertEqual(words_in_mute, [])
            # Zero false long_pause events created by TTS mute
            self.assertEqual(pipeline.extractor.pauses, ())

    def test_async_stt_clean_thread_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "async_shutdown.wav"
            _write_tone_wav(wav_path, duration_s=3.0)

            gate = HalfDuplexEchoGate(tail_guard_ms=400)
            tts = MockTTSBackend(echo_gate=gate)
            stt = _RecordingSTT(model=_FakeFastWhisperModel())
            pipeline = AudioCoachPipeline(
                vad_backend="energy",
                tts_backend=tts,
                echo_gate=gate,
                stt=stt,
                async_stt=True,
                quiet=True,
            )
            source = WavReplaySource(wav_path, realtime=False)
            summary = pipeline.run(source=source, output_path=None)

            self.assertGreater(summary["total_frames"], 0)
            self.assertFalse(pipeline.is_worker_alive)
            leaked_threads = [
                t.name for t in threading.enumerate() if t.name.startswith("unpause-") and t.is_alive()
            ]
            self.assertEqual(leaked_threads, [])

    def test_stt_buffer_drift_across_tts_mutes_and_timestamp_clamping(self) -> None:
        stt = ChunkedEnglishSTT(model=_TimedSpeechWhisperModel(inject_hallucinated_future=True))
        pcm = (np.ones(512, dtype=np.int16) * 2000).tobytes()
        mute_windows = [(10000, 12400), (25000, 27400), (40000, 42400)]  # 7.2s total skipped > 5.5s buffer

        for t_ms in range(0, 100000, 32):
            if any(s <= t_ms < e for s, e in mute_windows):
                continue
            frame = AudioFrame(
                frame_index=t_ms // 32,
                t_ms=t_ms,
                duration_ms=32,
                sample_rate_hz=SAMPLE_RATE_HZ,
                channels=1,
                pcm_s16le=pcm,
            )
            stt.push_frame(frame, is_speech=True)
        stt.flush(100032)

        self.assertEqual(stt.buffer_resets, 3)
        self.assertGreater(stt.clamped_word_timestamps, 0)
        self.assertTrue(all(w.word != "hallucinated" for w in stt.all_words))
        self.assertTrue(all(w.end_ms <= 100032 for w in stt.all_words))
        words_after_third_mute = [w for w in stt.all_words if w.start_ms >= 42400]
        self.assertGreater(len(words_after_third_mute), 10)
        self.assertGreater(stt.all_words[-1].start_ms, 90000)

    def test_echo_gate_watchdog_auto_recovery(self) -> None:
        gate = HalfDuplexEchoGate(tail_guard_ms=400, max_mute_ms=12000)
        gate.on_tts_start(10000)
        self.assertTrue(gate.is_mic_muted(15000))
        self.assertEqual(gate.watchdog_recoveries, 0)
        self.assertFalse(gate.is_mic_muted(22000))
        self.assertEqual(gate.watchdog_recoveries, 1)

        wall_gate = HalfDuplexEchoGate(tail_guard_ms=400, max_mute_ms=50)
        wall_gate.on_tts_start(10000)
        time.sleep(0.08)
        self.assertFalse(wall_gate.is_mic_muted(10000))
        self.assertEqual(wall_gate.watchdog_recoveries, 1)

    def test_stt_worker_survives_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "worker_resilience.wav"
            _write_tone_wav(wav_path, duration_s=6.0)

            gate = HalfDuplexEchoGate(tail_guard_ms=400)
            tts = MockTTSBackend(echo_gate=gate)
            stt = _FailOnceSTT(fail_at_call=40, model=_FakeFastWhisperModel())
            pipeline = AudioCoachPipeline(
                vad_backend="energy",
                tts_backend=tts,
                echo_gate=gate,
                stt=stt,
                async_stt=True,
                quiet=True,
            )
            source = WavReplaySource(wav_path, realtime=False)
            summary = pipeline.run(source=source, output_path=None)

            self.assertEqual(summary["stt_worker_errors"], 1)
            self.assertGreater(summary["word_count"], 0)
            self.assertFalse(pipeline.is_worker_alive)

    def test_150s_endurance_looped_real_speech_with_tts_and_hung_watchdog(self) -> None:
        filler_wav = FIXTURES_DIR / "filler_heavy.wav"
        steady_wav = FIXTURES_DIR / "baseline_steady.wav"
        self.assertTrue(filler_wav.exists(), f"Missing fixture: {filler_wav}")
        self.assertTrue(steady_wav.exists(), f"Missing fixture: {steady_wav}")

        with tempfile.TemporaryDirectory() as tmp:
            wav_150s = Path(tmp) / "endurance_150s.wav"
            _build_concatenated_wav([filler_wav, steady_wav], wav_150s, target_duration_s=150.0)

            gate = HalfDuplexEchoGate(tail_guard_ms=400, max_mute_ms=12000)
            tts = MockTTSBackend(echo_gate=gate)
            pipeline = AudioCoachPipeline(
                vad_backend="auto",
                whisper_model="tiny.en",
                device="cpu",
                tts_backend=tts,
                echo_gate=gate,
                async_stt=True,
                # Non-realtime replay feeds 150s (~4,688 frames) in ~1s; buffer all frames cleanly.
                stt_queue_maxsize=8192,
                quiet=True,
            )
            source = _EnduranceScheduledSource(wav_path=wav_150s, echo_gate=gate)
            summary = pipeline.run(source=source, output_path=None)

            diag = summary["diagnostics"]
            self.assertGreaterEqual(summary["duration_ms"], 149000)
            self.assertGreaterEqual(diag["watchdog_recoveries"], 1)
            self.assertGreaterEqual(diag["stt_buffer_resets"], 3)
            self.assertEqual(diag["stt_worker_errors"], 0)
            self.assertEqual(summary["dropped_frames"], 0)

            # Between 110 s and 150 s (post-watchdog recovery), VAD & STT must still work cleanly.
            self.assertFalse(gate.is_mic_muted(summary["duration_ms"] + 5000))
            late_metrics = [m for m in pipeline.metrics_history if 110000 <= m.t_ms <= 150000]
            self.assertGreater(len(late_metrics), 5)
            self.assertTrue(any(m.has_sufficient_speech for m in late_metrics))

            after_120s_metrics = [m for m in pipeline.metrics_history if m.t_ms >= 120000]
            self.assertGreater(len(after_120s_metrics), 5)
            self.assertTrue(any(m.wpm > 40.0 for m in after_120s_metrics))

            words_after_120s = [w for w in pipeline.stt.all_words if w.start_ms >= 120000]
            self.assertGreater(len(words_after_120s), 0)

            self.assertFalse(pipeline.is_worker_alive)
            leaked_threads = [
                t.name for t in threading.enumerate() if t.name.startswith("unpause-") and t.is_alive()
            ]
            self.assertEqual(leaked_threads, [])

    def test_persistent_sapi5_worker_dispatch_latency_and_clean_exit(self) -> None:
        done_event = threading.Event()

        class _EventEchoGate(HalfDuplexEchoGate):
            def on_tts_end(self, now_ms: int) -> None:
                super().on_tts_end(now_ms)
                done_event.set()

        gate = _EventEchoGate(tail_guard_ms=400)
        tts = WindowsSapiTTSBackend(echo_gate=gate, volume=0)
        try:
            tts.speak("Warmup.", now_ms=100)
            self.assertTrue(done_event.wait(timeout=12.0), "Warmup SAPI5 cue timed out")

            warm_dispatches_ms: list[float] = []
            for idx, cue in enumerate(("Slow down slightly.", "Keep your tone steady."), start=1):
                done_event.clear()
                tts.speak(cue, now_ms=3000 * idx)
                self.assertTrue(done_event.wait(timeout=10.0), f"Warm SAPI5 cue #{idx} timed out")
                warm_dispatches_ms.append(tts.last_dispatch_ms)

            self.assertTrue(all(d < 100.0 for d in warm_dispatches_ms), msg=f"Slow dispatch: {warm_dispatches_ms}")
            print(f"\n[BENCH] persistent_sapi5_warm_dispatch_ms={[round(x, 2) for x in warm_dispatches_ms]}")
        finally:
            tts.stop()

        self.assertIsNone(tts._active_proc)
        self.assertEqual(tts.tts_errors, 0)
        leaked_threads = [
            t.name for t in threading.enumerate() if t.name.startswith("unpause-") and t.is_alive()
        ]
        self.assertEqual(leaked_threads, [])

    def test_cuda_auto_fallback_to_cpu_tiny_en_without_crash(self) -> None:
        with (
            mock.patch("ctranslate2.get_cuda_device_count", return_value=1),
            mock.patch("faster_whisper.WhisperModel", side_effect=RuntimeError("Library cublas64_12.dll is not found")),
        ):
            dev, model_sz, ctype, threads, hop_ms, preloaded = resolve_stt_runtime(device="auto")
        self.assertEqual(dev, "cpu")
        self.assertEqual(model_sz, "tiny.en")
        self.assertEqual(ctype, "int8")
        self.assertGreaterEqual(threads, 1)
        self.assertEqual(hop_ms, 2000)
        self.assertIsNone(preloaded)

    def test_stt_repetition_loop_guard_caps_identical_tokens(self) -> None:
        class _LoopingWhisperModel:
            def transcribe(self, audio_slice: np.ndarray, **kwargs):
                self.last_kwargs = kwargs
                words = [_FakeWord("um", 0.05 + i * 0.03, 0.07 + i * 0.03, 0.85) for i in range(50)]
                words.extend(
                    [
                        _FakeWord("we", 1.60, 1.70, 0.95),
                        _FakeWord("the", 1.75, 1.85, 0.95),
                        _FakeWord("the", 1.90, 2.00, 0.95),
                        _FakeWord("built", 2.05, 2.25, 0.97),
                    ]
                )
                return [_FakeSegment(words)], None

        fake_model = _LoopingWhisperModel()
        stt = ChunkedEnglishSTT(model_size="small.en", model=fake_model, window_ms=8000, hop_ms=2000)
        pcm = (np.ones(512, dtype=np.int16) * 2000).tobytes()
        for t_ms in range(0, 2600, 32):
            stt.push_frame(
                AudioFrame(
                    frame_index=t_ms // 32,
                    t_ms=t_ms,
                    duration_ms=32,
                    sample_rate_hz=SAMPLE_RATE_HZ,
                    channels=1,
                    pcm_s16le=pcm,
                ),
                is_speech=True,
            )
        stt.flush(2624)

        self.assertEqual(fake_model.last_kwargs.get("no_repeat_ngram_size"), 3)
        self.assertGreater(stt.loop_tokens_dropped, 40)
        words_text = [w.word for w in stt.all_words]
        um_count = sum(1 for w in words_text if w == "um")
        self.assertLessEqual(um_count, 3)
        self.assertEqual(words_text[-4:], ["we", "the", "the", "built"])

    def test_expressive_600ms_dip_immune_vs_2000ms_sustained_drop_triggers(self) -> None:
        def _write_dip_wav(path: Path, dip_s: float) -> None:
            sr = SAMPLE_RATE_HZ
            n_pre = int(round(6.5 * sr))
            n_dip = int(round(dip_s * sr))
            n_post = int(round((12.0 - 6.5 - dip_s) * sr))

            def _tone(n: int, dbfs: float, offset_s: float) -> np.ndarray:
                t = (np.arange(n, dtype=np.float64) / sr) + offset_s
                sig = np.sin(2.0 * math.pi * 180.0 * t) + 0.35 * np.sin(2.0 * math.pi * 360.0 * t)
                rms = float(np.sqrt(np.mean(sig * sig)))
                return (sig * ((10.0 ** (dbfs / 20.0)) / rms)).astype(np.float32)

            pcm = np.concatenate(
                [
                    _tone(n_pre, -16.0, 0.0),
                    _tone(n_dip, -28.0, 6.5),
                    _tone(n_post, -16.0, 6.5 + dip_s),
                ]
            )
            pcm = np.clip(pcm, -1.0, 1.0)
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes((pcm * 32767.0).astype(np.int16).tobytes())

        with tempfile.TemporaryDirectory() as tmp:
            brief_wav = Path(tmp) / "brief_600ms_dip.wav"
            sustained_wav = Path(tmp) / "sustained_2000ms_drop.wav"
            _write_dip_wav(brief_wav, 0.6)
            _write_dip_wav(sustained_wav, 2.0)

            gate_a = HalfDuplexEchoGate(tail_guard_ms=400)
            pipe_a = AudioCoachPipeline(
                vad_backend="energy",
                tts_backend=MockTTSBackend(echo_gate=gate_a),
                echo_gate=gate_a,
                stt=_RecordingSTT(model=_FakeFastWhisperModel()),
                async_stt=False,
                quiet=True,
            )
            sum_a = pipe_a.run(WavReplaySource(brief_wav, realtime=False), output_path=None)
            self.assertEqual([a for a in sum_a["alerts"] if a["dimension"] == "steadiness"], [])
            self.assertLess(max(m.rms_drop_db for m in pipe_a.metrics_history), 9.0)

            gate_b = HalfDuplexEchoGate(tail_guard_ms=400)
            pipe_b = AudioCoachPipeline(
                vad_backend="energy",
                tts_backend=MockTTSBackend(echo_gate=gate_b),
                echo_gate=gate_b,
                stt=_RecordingSTT(model=_FakeFastWhisperModel()),
                async_stt=False,
                quiet=True,
            )
            sum_b = pipe_b.run(WavReplaySource(sustained_wav, realtime=False), output_path=None)
            self.assertGreaterEqual(max(m.rms_drop_db for m in pipe_b.metrics_history), 9.0)
            self.assertIn("steadiness_volume_drop", [a["reason_code"] for a in sum_b["alerts"]])

    def test_pipeline_tts_mute_window_preserves_rolling_wpm(self) -> None:
        class _Steady120WpmModel:
            def transcribe(self, audio_slice: np.ndarray, **kwargs):
                dur_s = float(audio_slice.size) / float(SAMPLE_RATE_HZ)
                word_pool = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
                words = []
                idx = 0
                t = 0.10
                while t + 0.30 < dur_s:
                    words.append(_FakeWord(word_pool[idx % len(word_pool)], t, t + 0.30, 0.95))
                    idx += 1
                    t += 0.46  # ~130 WPM nominal, ~110-125 WPM after seam/lookahead
                return [_FakeSegment(words)], None

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "steady_120wpm_mute.wav"
            _write_tone_wav(wav_path, duration_s=14.0)

            gate = HalfDuplexEchoGate(tail_guard_ms=400)
            tts = MockTTSBackend(echo_gate=gate)
            stt = _RecordingSTT(model=_Steady120WpmModel(), window_ms=8000, hop_ms=2000)
            pipeline = AudioCoachPipeline(
                vad_backend="energy",
                tts_backend=tts,
                echo_gate=gate,
                stt=stt,
                async_stt=False,
                quiet=True,
            )
            # 2,500 ms mute window: [4000, 6100] + 400 ms tail = [4000, 6500) ms
            source = _ScheduledTtsReplaySource(
                wav_path=wav_path,
                echo_gate=gate,
                tts_start_ms=4000,
                tts_end_ms=6100,
            )
            summary = pipeline.run(source=source, output_path=None)

            suff_wpms = [m.wpm for m in pipeline.metrics_history if m.has_sufficient_speech]
            self.assertGreater(len(suff_wpms), 0)
            self.assertTrue(all(w >= 105.0 for w in suff_wpms), msg=f"WPM dipped below 105: {suff_wpms}")
            self.assertEqual([a for a in summary["alerts"] if a["reason_code"] == "pace_too_slow"], [])

    def test_kokoro_tts_backend_echo_gate_and_fallback(self) -> None:
        import io
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x00\x00" * 240)
        sample_wav = buf.getvalue()

        class _FakeKokoroEngine:
            def __init__(self, wav_out: bytes | None) -> None:
                self.wav_out = wav_out
                self.calls: list[tuple[str, str, float]] = []

            def synthesize_wav(self, text: str, voice_id: str = "claire", speed: float = 1.02) -> bytes | None:
                self.calls.append((text, voice_id, speed))
                return self.wav_out

        clock_ms = [1000]
        gate = HalfDuplexEchoGate(tail_guard_ms=400)
        played: list[bytes] = []
        done_evt = threading.Event()

        def _fake_play(wav_bytes: bytes) -> None:
            self.assertTrue(gate.is_mic_muted(clock_ms[0]))
            clock_ms[0] += 400
            played.append(wav_bytes)
            done_evt.set()

        backend = KokoroTTSBackend(
            echo_gate=gate,
            clock_ms_fn=lambda: clock_ms[0],
            fallback_to_sapi=False,
            engine=_FakeKokoroEngine(sample_wav),
            playback_fn=_fake_play,
        )
        try:
            backend.speak("Slow down slightly.", now_ms=clock_ms[0])
            self.assertTrue(done_evt.wait(timeout=3.0))
            backend._queue.join()
            self.assertEqual(played, [sample_wav])
            # End at 1400 -> muted through 1799 (400 ms tail guard), unmuted at 1800.
            self.assertTrue(gate.is_mic_muted(1799))
            self.assertFalse(gate.is_mic_muted(1800))
        finally:
            backend.stop()

        # Unavailable Kokoro returns None cleanly without crashing when fallback_to_sapi=False.
        unavailable = KokoroTTSBackend(
            echo_gate=HalfDuplexEchoGate(tail_guard_ms=400),
            fallback_to_sapi=False,
            engine=_FakeKokoroEngine(None),
        )
        try:
            s_ms, e_ms = unavailable.speak("Test cue.", now_ms=500)
            self.assertEqual(s_ms, 500)
            self.assertGreater(e_ms, s_ms)
            time.sleep(0.1)
            self.assertEqual(unavailable.tts_errors, 0)
        finally:
            unavailable.stop()

        leaked = [t.name for t in threading.enumerate() if t.is_alive() and t.name.startswith("unpause-kokoro")]
        self.assertEqual(leaked, [])


if __name__ == "__main__":
    unittest.main()
