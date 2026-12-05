"""End-to-end pipeline integration, CLI, echo-gate isolation, and thread-shutdown tests."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from typing import Iterator

import numpy as np

from ai.fusion import load_signal_events
from audio.capture.replay import WavReplaySource
from audio.features.stt import ChunkedEnglishSTT
from audio.feedback.echo_gate import HalfDuplexEchoGate
from audio.feedback.tts import MockTTSBackend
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


if __name__ == "__main__":
    unittest.main()
