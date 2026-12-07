"""Deterministic offline verification suite for Stage 1 (`audio/features/` & `audio/eval/`)."""

from __future__ import annotations

import math
import tempfile
import time
import unittest
import wave
from pathlib import Path

import numpy as np

from audio.eval.run_eval import evaluate_fixture, load_wav_frames
from audio.features.disfluency import detect_disfluencies
from audio.features.dsp import AcousticFeatureExtractor, compute_rms_dbfs, estimate_f0_yin
from audio.features.stt import ChunkedEnglishSTT, merge_repetition_sightings, normalize_stt_gain, stitch_chunk_words
from audio.features.vad import VoiceActivityDetector
from audio.schemas import AudioFrame, DisfluencyHit, WordToken

SAMPLE_RATE_HZ = 16000


def _write_wav_i16(path: Path, samples_f32: np.ndarray, sample_rate_hz: int = SAMPLE_RATE_HZ) -> None:
    clipped = np.clip(samples_f32, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm.tobytes())


def _rms_scaled_harmonic_tone(
    duration_s: float,
    f0_hz: float,
    target_dbfs: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    n = int(round(duration_s * sample_rate_hz))
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    sig = (
        1.00 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.35 * np.sin(2.0 * math.pi * (2.0 * f0_hz) * t)
        + 0.15 * np.sin(2.0 * math.pi * (3.0 * f0_hz) * t)
    )
    current_rms = float(np.sqrt(np.mean(sig * sig)))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    return (sig * (target_rms / current_rms)).astype(np.float32)


def _fm_semitone_sweep(
    duration_s: float,
    center_f0_hz: float,
    amplitude_semitones: float,
    mod_hz: float,
    target_dbfs: float = -16.0,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    n = int(round(duration_s * sample_rate_hz))
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    inst_f0 = center_f0_hz * (2.0 ** ((amplitude_semitones * np.sin(2.0 * math.pi * mod_hz * t)) / 12.0))
    phase = 2.0 * math.pi * np.cumsum(inst_f0) / sample_rate_hz
    sig = np.sin(phase) + 0.3 * np.sin(2.0 * phase)
    current_rms = float(np.sqrt(np.mean(sig * sig)))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    return (sig * (target_rms / current_rms)).astype(np.float32)


def _ambient_pink_white_noise(
    duration_s: float,
    target_dbfs: float = -50.0,
    seed: int = 42,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate_hz))
    white = rng.standard_normal(n)
    # Simple 1-pole low-pass blended with white noise for synthetic room noise.
    pink = np.zeros(n, dtype=np.float64)
    acc = 0.0
    for i in range(n):
        acc = 0.96 * acc + 0.04 * white[i]
        pink[i] = acc
    mix = 0.7 * pink + 0.3 * white
    current_rms = float(np.sqrt(np.mean(mix * mix)))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    return (mix * (target_rms / max(current_rms, 1e-9))).astype(np.float32)


class _DummyWord:
    def __init__(self, word: str, start: float, end: float, probability: float = 0.95) -> None:
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class _DummySegment:
    def __init__(self, words: list[_DummyWord]) -> None:
        self.words = words


class _FakeWhisperModel:
    """Deterministic fake WhisperModel that fails the test if invoked on pure silence."""

    def __init__(self, forbid_calls: bool = False) -> None:
        self.forbid_calls = forbid_calls

    def transcribe(self, audio_slice: np.ndarray, **kwargs):
        if self.forbid_calls:
            raise AssertionError("Whisper decode must NOT be invoked during pure silence")
        return [_DummySegment([_DummyWord("testing", 0.1, 0.4, 0.96)])], None


class TestStage1Features(unittest.TestCase):
    def test_f0_pure_tone_and_fm_semitone_std(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pure_wav = root / "pure_180hz.wav"
            _write_wav_i16(pure_wav, _rms_scaled_harmonic_tone(5.0, 180.0, -16.0))
            frames, _ = load_wav_frames(pure_wav, frame_ms=32)

            extractor = AcousticFeatureExtractor(vad=VoiceActivityDetector(backend="energy"))
            f0_estimates: list[float] = []
            semitone_stds: list[float] = []
            for fr in frames:
                feats = extractor.process_frame(fr)
                if extractor.last_f0_hz is not None:
                    f0_estimates.append(extractor.last_f0_hz)
                if feats.voiced_frame_count >= 20:
                    semitone_stds.append(feats.pitch_std_semitones)

            mean_f0 = float(np.mean(f0_estimates[5:]))
            self.assertLessEqual(abs(mean_f0 - 180.0), 1.5)
            self.assertLess(max(semitone_stds), 0.20)

            # Gender-invariant FM sweep: 120 Hz vs 240 Hz center with +-6.0 st sinusoid (theoretical std ~4.24 st)
            theoretical_std = 6.0 / math.sqrt(2.0)
            measured_stds: list[float] = []
            for center_hz in (120.0, 240.0):
                fm_wav = root / f"fm_{int(center_hz)}.wav"
                _write_wav_i16(
                    fm_wav,
                    _fm_semitone_sweep(10.0, center_f0_hz=center_hz, amplitude_semitones=6.0, mod_hz=0.5),
                )
                fm_frames, _ = load_wav_frames(fm_wav, frame_ms=32)
                fm_ext = AcousticFeatureExtractor(vad=VoiceActivityDetector(backend="energy"))
                last_feats = None
                for fr in fm_frames:
                    last_feats = fm_ext.process_frame(fr)
                assert last_feats is not None
                measured_stds.append(last_feats.pitch_std_semitones)
                self.assertAlmostEqual(last_feats.pitch_std_semitones, theoretical_std, delta=0.60)

            self.assertLess(abs(measured_stds[0] - measured_stds[1]), 0.35)

    def test_rms_dbfs_and_drop_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "rms_drop.wav"
            seg1 = _rms_scaled_harmonic_tone(7.0, 180.0, -16.0)
            seg2 = _rms_scaled_harmonic_tone(2.5, 180.0, -27.0)  # 11.0 dB drop
            seg3 = _rms_scaled_harmonic_tone(2.5, 180.0, -16.0)
            _write_wav_i16(wav_path, np.concatenate([seg1, seg2, seg3]))

            frames, _ = load_wav_frames(wav_path, frame_ms=32)
            extractor = AcousticFeatureExtractor(vad=VoiceActivityDetector(backend="energy"))
            steady_rms: list[float] = []
            max_drop_db = 0.0

            for fr in frames:
                feats = extractor.process_frame(fr)
                if 500 <= fr.t_ms <= 6500:
                    steady_rms.append(feats.rms_dbfs)
                max_drop_db = max(max_drop_db, feats.rms_drop_db)

            self.assertAlmostEqual(float(np.mean(steady_rms)), -16.0, delta=0.5)
            self.assertGreaterEqual(max_drop_db, 9.0)
            self.assertAlmostEqual(max_drop_db, 11.0, delta=1.0)

    def test_pause_detection_exact_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "long_pauses.wav"
            burst1 = _rms_scaled_harmonic_tone(3.0, 180.0, -16.0)
            gap1 = np.zeros(int(1.5 * SAMPLE_RATE_HZ), dtype=np.float32)  # [3000, 4500]
            burst2 = _rms_scaled_harmonic_tone(3.5, 190.0, -16.0)
            gap2 = np.zeros(int(2.6 * SAMPLE_RATE_HZ), dtype=np.float32)  # [8000, 10600]
            burst3 = _rms_scaled_harmonic_tone(3.4, 175.0, -16.0)
            _write_wav_i16(wav_path, np.concatenate([burst1, gap1, burst2, gap2, burst3]))

            frames, _ = load_wav_frames(wav_path, frame_ms=32)
            extractor = AcousticFeatureExtractor(vad=VoiceActivityDetector(backend="energy"))
            for fr in frames:
                extractor.process_frame(fr)

            pauses = extractor.pauses
            self.assertEqual(len(pauses), 2)

            expected = [(3000, 4500, 1500), (8000, 10600, 2600)]
            max_err = 0
            for det, (exp_s, exp_e, exp_d) in zip(pauses, expected):
                s_err = abs(det.start_ms - exp_s)
                e_err = abs(det.end_ms - exp_e)
                d_err = abs(det.duration_ms - exp_d)
                max_err = max(max_err, s_err, e_err, d_err)
                self.assertLessEqual(s_err, 250)
                self.assertLessEqual(e_err, 250)
                self.assertLessEqual(d_err, 250)

            print(f"\n[BENCH] pause_max_err_ms={max_err}")

    def test_silence_noise_zero_hallucinations_and_cpu_rtf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "silence_noise.wav"
            _write_wav_i16(wav_path, _ambient_pink_white_noise(15.0, target_dbfs=-50.0))

            fixture = {
                "id": "silence_noise",
                "filename": "silence_noise.wav",
                "duration_ms": 15000,
                "reference_wpm": 0.0,
                "expected_fillers": [],
                "control_non_fillers": [],
                "expected_pauses": [],
                "max_whisper_hallucinations": 0,
            }
            gates = {
                "max_rtf_cpu": 0.50,
                "max_dsp_telemetry_latency_ms": 500,
                "grammatical_so_false_positive_max": 0,
            }

            # Real Silero-ONNX VAD + real ChunkedEnglishSTT(tiny.en) guard:
            # VAD skips all silent frames so Whisper produces 0 words and 0 decode calls.
            res = evaluate_fixture(
                fixture=fixture,
                wav_path=wav_path,
                gates=gates,
                whisper_model="tiny.en",
                vad_backend="auto",
                max_rtf=0.50,
            )

            self.assertTrue(res["passed"], msg=f"Failures: {res['failures']}")
            self.assertEqual(res["vad_backend"], "silero")
            self.assertEqual(res["whisper_decode_calls"], 0)
            self.assertEqual(res["word_count"], 0)
            self.assertEqual(res["detected_pauses"], [])
            self.assertLess(res["max_dsp_ms"], 500.0)
            self.assertLess(res["rtf"], 0.50)

            print(
                f"\n[BENCH] vad_backend={res['vad_backend']} "
                f"mean_dsp_ms={res['mean_dsp_ms']:.3f} max_dsp_ms={res['max_dsp_ms']:.3f} "
                f"silence_rtf={res['rtf']:.4f} decode_calls={res['whisper_decode_calls']}"
            )

    def test_eval_runner_on_synthetic_long_pauses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "long_pauses.wav"
            burst1 = _rms_scaled_harmonic_tone(3.0, 180.0, -16.0)
            gap1 = np.zeros(int(1.8 * SAMPLE_RATE_HZ), dtype=np.float32)  # [3000, 4800]
            burst2 = _rms_scaled_harmonic_tone(4.0, 185.0, -16.0)
            gap2 = np.zeros(int(2.6 * SAMPLE_RATE_HZ), dtype=np.float32)  # [8800, 11400]
            burst3 = _rms_scaled_harmonic_tone(3.6, 175.0, -16.0)
            _write_wav_i16(wav_path, np.concatenate([burst1, gap1, burst2, gap2, burst3]))

            fixture = {
                "id": "long_pauses",
                "filename": "long_pauses.wav",
                "duration_ms": 15000,
                "reference_wpm": 0.0,
                "expected_fillers": [],
                "control_non_fillers": [],
                "expected_pauses": [
                    {"start_ms": 3000, "end_ms": 4800, "duration_ms": 1800},
                    {"start_ms": 8800, "end_ms": 11400, "duration_ms": 2600},
                ],
            }
            gates = {
                "max_rtf_cpu": 0.50,
                "max_dsp_telemetry_latency_ms": 500,
                "pause_timestamp_tolerance_ms": 250,
                "pause_duration_tolerance_ms": 250,
                "grammatical_so_false_positive_max": 0,
            }

            fake_stt = ChunkedEnglishSTT(model=_FakeWhisperModel(forbid_calls=False))
            res = evaluate_fixture(
                fixture=fixture,
                wav_path=wav_path,
                gates=gates,
                vad_backend="energy",
                max_rtf=0.50,
                stt_instance=fake_stt,
            )
            self.assertTrue(res["passed"], msg=f"Failures: {res['failures']}")
            self.assertEqual(res["pause_recall"], 1.0)
            self.assertLessEqual(res["max_pause_start_error_ms"], 250)
            self.assertLessEqual(res["max_pause_duration_error_ms"], 250)

    def test_disfluency_detection_and_contextual_so(self) -> None:
        words = [
            WordToken("So,", 100, 350, 0.92),              # utterance-initial contextual_so -> FLAG
            WordToken("um,", 400, 650, 0.88),              # filler -> FLAG
            WordToken("we", 800, 950, 0.98),
            WordToken("we", 1050, 1200, 0.97),             # repetition ("we we") -> FLAG
            WordToken("built", 1250, 1550, 0.99),
            WordToken("it", 1600, 1750, 0.99),
            WordToken("so", 1800, 1950, 0.98),             # grammatical "so fast" -> IGNORE
            WordToken("fast", 1980, 2250, 0.99),
            WordToken("and", 2300, 2450, 0.99),
            WordToken("then", 2500, 2700, 0.99),
            WordToken("and", 2800, 2950, 0.96),            # bigram repetition ("and then") -> FLAG
            WordToken("then", 2980, 3180, 0.96),
            WordToken("added", 3220, 3500, 0.99),
            WordToken("locks", 3540, 3820, 0.99),
            WordToken("so", 3860, 4000, 0.98),             # grammatical "so that" -> IGNORE
            WordToken("that", 4020, 4200, 0.99),
            WordToken("retries", 4240, 4600, 0.99),
            WordToken("never", 4640, 4900, 0.99),
            WordToken("cost", 4940, 5200, 0.99),
            WordToken("so", 5240, 5400, 0.98),             # grammatical "so much" -> IGNORE
            WordToken("much.", 5420, 5700, 0.99),
            WordToken("I", 5750, 5850, 0.99),
            WordToken("think", 5880, 6100, 0.99),
            WordToken("so", 6130, 6300, 0.98),             # grammatical "think so" -> IGNORE
            WordToken("so", 6750, 6950, 0.91),             # pause-flanked (450ms pre-gap) -> FLAG
            WordToken("uh", 7050, 7250, 0.89),             # filler -> FLAG
            WordToken("we", 7350, 7500, 0.98),
            WordToken("deployed", 7550, 7950, 0.99),
            WordToken("er", 8050, 8250, 0.87),             # filler -> FLAG
            WordToken("ah", 8350, 8550, 0.86),             # filler -> FLAG
        ]

        hits = detect_disfluencies(words, utterance_start_ms=100)
        summary = [(h.t_ms, h.kind, h.text) for h in hits]
        expected = [
            (100, "contextual_so", "so"),
            (400, "filler", "um"),
            (1050, "repetition", "we we"),
            (2800, "repetition", "and then"),
            (6750, "contextual_so", "so"),
            (7050, "filler", "uh"),
            (8050, "filler", "er"),
            (8350, "filler", "ah"),
        ]
        self.assertEqual(summary, expected)

    def test_disfluency_catches_ehm_and_stretched_hesitations(self) -> None:
        # Whisper spells hesitations many ways; every one must count, real words must not.
        words = [
            WordToken("Ehm,", 100, 300, 0.4),     # FLAG
            WordToken("I", 350, 420, 0.99),
            WordToken("am", 450, 600, 0.99),      # real word -> IGNORE
            WordToken("emm", 650, 850, 0.5),      # FLAG
            WordToken("with", 900, 1050, 0.99),
            WordToken("him,", 1100, 1250, 0.99),  # real word -> IGNORE
            WordToken("hmmm...", 1300, 1600, 0.3),  # FLAG
            WordToken("ummmm", 1650, 1900, 0.4),  # FLAG
            WordToken("ehm-ehm", 1950, 2300, 0.4),  # FLAG (hyphen-joined run)
        ]
        hits = detect_disfluencies(words, utterance_start_ms=100)
        self.assertEqual(
            [(h.t_ms, h.text) for h in hits if h.kind == "filler"],
            [(100, "ehm"), (650, "emm"), (1300, "hmmm"), (1650, "ummmm"), (1950, "ehm-ehm")],
        )

    def test_repeat_across_sentence_end_is_not_a_stutter(self) -> None:
        # Whisper chunk-edge artifact "…reporting system. System." must not count; "We, we" must.
        words = [
            WordToken("reporting", 0, 300, 0.9),
            WordToken("system.", 320, 600, 0.9),
            WordToken("System.", 650, 900, 0.8),
            WordToken("We,", 1000, 1150, 0.9),
            WordToken("we", 1200, 1350, 0.9),
            WordToken("rebuilt", 1400, 1700, 0.9),
        ]
        reps = [h.text for h in detect_disfluencies(words) if h.kind == "repetition"]
        self.assertEqual(reps, ["we we"])

    def test_repetition_sightings_survive_whisper_tidying(self) -> None:
        # Pass 1 heard "we we we" (two hits); pass 2 re-decoded it as a single "we".
        hit = lambda t: DisfluencyHit(t_ms=t, end_ms=t + 150, text="we we", kind="repetition", confidence=0.9)
        merged = merge_repetition_sightings((), [hit(3540), hit(3700)])
        self.assertEqual([h.t_ms for h in merged], [3540, 3700])
        # A repetition still present in the transcript absorbs only ONE matching sighting.
        merged = merge_repetition_sightings((hit(3545),), [hit(3540), hit(3700)])
        self.assertEqual(sorted(h.t_ms for h in merged), [3545, 3700])

    def test_stt_seam_deduplication_preserves_mid_chunk_stutters(self) -> None:
        committed = [
            WordToken("distributed", 13072, 13692, 0.85),
            WordToken("locks.", 13692, 14092, 0.72),
        ]
        decoded = [
            WordToken("locks", 13988, 14228, 0.79),  # seam duplicate within +-350ms -> drop
            WordToken("we", 14400, 14550, 0.96),
            WordToken("we", 14650, 14800, 0.94),     # genuine mid-chunk stutter -> preserve!
            WordToken("built", 14850, 15150, 0.98),
        ]
        merged = stitch_chunk_words(committed, decoded, seam_ms=14000, seam_window_ms=350)
        self.assertEqual([w.word for w in merged], ["distributed", "locks", "we", "we", "built"])

        # Also check stem/punctuation seam match ("so..." -> "So," within 350ms)
        committed_so = [WordToken("conditions,", 10396, 11036, 0.90), WordToken("so...", 11596, 11950, 0.67)]
        decoded_so = [WordToken("So,", 12150, 12250, 0.90), WordToken("uh,", 12350, 12490, 0.80)]
        merged_so = stitch_chunk_words(committed_so, decoded_so, seam_ms=12000, seam_window_ms=350)
        self.assertEqual([w.word for w in merged_so], ["conditions,", "so...", "uh,"])

    def test_stt_only_gain_normalization(self) -> None:
        quiet = _rms_scaled_harmonic_tone(1.0, 180.0, -36.0)
        raw_db_before = compute_rms_dbfs(quiet)
        boosted = normalize_stt_gain(quiet, target_dbfs=-20.0, max_gain_db=18.0)
        self.assertAlmostEqual(compute_rms_dbfs(boosted), -20.0, delta=0.3)
        # Raw array for DSP must remain untouched (-36 dBFS).
        self.assertAlmostEqual(compute_rms_dbfs(quiet), raw_db_before, delta=0.01)

        # Hard +18 dB cap on -50 dBFS signal -> max -32 dBFS.
        very_quiet = _rms_scaled_harmonic_tone(1.0, 180.0, -50.0)
        capped = normalize_stt_gain(very_quiet, target_dbfs=-20.0, max_gain_db=18.0)
        self.assertAlmostEqual(compute_rms_dbfs(capped), -32.0, delta=0.3)

        # Loud -14 dBFS signal must not be attenuated.
        loud = _rms_scaled_harmonic_tone(1.0, 180.0, -14.0)
        unchanged = normalize_stt_gain(loud, target_dbfs=-20.0, max_gain_db=18.0)
        self.assertAlmostEqual(compute_rms_dbfs(unchanged), -14.0, delta=0.1)

    def test_stt_time_overlap_keeps_higher_prob_token(self) -> None:
        # ("aligned.", 4988..5188, p=0.24) + ("lines.", 5104..6084, p=0.86) -> keep "lines."
        merged_align = stitch_chunk_words(
            [WordToken("it's", 4748, 4988, 0.50), WordToken("aligned.", 4988, 5188, 0.24)],
            [WordToken("lines.", 5104, 6084, 0.86), WordToken("True", 6324, 6444, 0.60)],
            seam_ms=5200,
        )
        self.assertEqual([w.word for w in merged_align], ["it's", "lines.", "True"])

        # ("weeks,", 13492..13732, p=0.72) vs ("wigs", 13476..13936, p=0.50) -> keep "weeks,"
        merged_weeks = stitch_chunk_words(
            [WordToken("two", 13272, 13492, 0.65), WordToken("weeks,", 13492, 13732, 0.72)],
            [WordToken("wigs", 13476, 13936, 0.50), WordToken("P99", 13936, 14716, 0.51)],
            seam_ms=13800,
        )
        self.assertEqual([w.word for w in merged_weeks], ["two", "weeks,", "P99"])

    def test_stt_skips_silent_hops_without_redecoding(self) -> None:
        class _TailModel:
            def transcribe(self, _audio: np.ndarray, **_kwargs: object) -> tuple[list[object], None]:
                words = [
                    type("_W", (), {"word": "hello", "start": 0.20, "end": 0.45, "probability": 0.95})(),
                    type("_W", (), {"word": "world", "start": 0.70, "end": 0.92, "probability": 0.95})(),
                ]
                seg = type("_S", (), {"text": "hello world", "avg_logprob": -0.2, "compression_ratio": 1.0, "words": words})()
                return [seg], None

        stt = ChunkedEnglishSTT(
            hop_ms=1000,
            chunk_ms=4000,
            overlap_ms=1500,
            right_lookahead_ms=500,
            model=_TailModel(),
        )
        pcm = np.zeros(512, dtype=np.int16).tobytes()
        for idx in range(160):  # 5,120 ms total
            t_ms = idx * 32
            is_sp = t_ms < 960
            stt.push_frame(
                AudioFrame(
                    frame_index=idx,
                    t_ms=t_ms,
                    duration_ms=32,
                    sample_rate_hz=SAMPLE_RATE_HZ,
                    channels=1,
                    pcm_s16le=pcm,
                    is_gated_tts=False,
                ),
                is_speech=is_sp,
            )

        self.assertEqual([w.word for w in stt.all_words], ["hello"])
        self.assertEqual(stt.decode_calls, 1)
        self.assertGreaterEqual(stt.skipped_silent_hops, 4)

        stt.flush(5120)
        self.assertEqual([w.word for w in stt.all_words], ["hello", "world"])
        self.assertEqual(stt.decode_calls, 2)


if __name__ == "__main__":
    unittest.main()
