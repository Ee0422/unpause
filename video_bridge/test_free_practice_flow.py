"""Deterministic offline tests for Free Practice multi-turn follow-ups and nested debriefs."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from audio.features.vad import PauseInterval
from audio.feedback.echo_gate import HalfDuplexEchoGate
from audio.feedback.tts import MockTTSBackend
from audio.schemas import AcousticFeatures, AudioFrame, WordToken
from video.detectors import Baseline
from video_bridge import interviewer, server
from video_bridge import audio_runner


class _FakePipeline:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.baseline = Baseline()
        self.blink_times: list[int] = []
        self.away_since = None
        self.mp = None
        self.rest_samples = {"smile": [], "distress": [], "brow": []}
        self.personal = None

    def end_calibration(self) -> None:
        return None


class _FakeSharedModels:
    def create_pipeline(self) -> _FakePipeline:
        return _FakePipeline()


class _FakeTtsEngine:
    def status(self) -> dict:
        return {"ok": True, "ready": True, "loading": False, "default_voice": "claire", "voices": []}

    def prewarm_texts(self, _texts: list[str], voice_id: str = "claire") -> None:
        return None


class _FakeAudioRunner:
    def __init__(self) -> None:
        self._mode = "browser"
        self._pipeline = None
        self.is_running = False
        self._t_ms = 0
        self.slices: list[dict] = []
        self.default_slice = {
            "answer_text": "I built the service and cut latency across the whole queue.",
            "word_count": 11,
            "wpm": 135.0,
            "fillers_count": 0,
            "longest_pause_ms": 400,
            "filler_breakdown": {},
            "filler_example": "",
            "pause_before": "",
            "pause_after": "",
        }

    def is_available(self, mode: str = "browser") -> bool:
        return True

    def start(self, **_kwargs) -> dict:
        self.is_running = True
        return {"ok": True}

    def stop(self, **_kwargs) -> dict | None:
        was_running = self.is_running
        self.is_running = False
        if not was_running:
            return None
        return {
            "session_score": {
                "overall_score_0_100": 82,
                "fluency_score_0_100": 80,
                "pace_score_0_100": 85,
                "steadiness_score_0_100": 84,
                "clarity_score_0_100": 81,
            },
            "transcript_text": "session transcript",
            "word_count": 50,
        }

    def current_t_ms(self) -> int:
        self._t_ms += 1000
        return self._t_ms

    def begin_turn_capture(self, _audio_ms: int) -> None:
        return None

    def update_stt_context(self, **_kwargs) -> None:
        return None

    def drain_browser_audio(self, _timeout_s: float) -> int:
        return self._t_ms + 500

    def transcribe_turn_buffer(self):
        return None, None, self._t_ms + 500

    def wait_for_stt_flush(self, _timeout_s: float) -> int:
        return self._t_ms + 500

    def get_turn_slice(self, _start_ms: int, end_ms: int | None = None, clean_words=None) -> dict:
        if self.slices:
            return self.slices.pop(0)
        return dict(self.default_slice)


class FreePracticeFlowTests(unittest.TestCase):
    def _make_session(self, session_id: str = "test_sess") -> tuple[server.CoachSession, _FakeAudioRunner, tempfile.TemporaryDirectory]:
        tmp = tempfile.TemporaryDirectory()
        audio_runner = _FakeAudioRunner()
        with (
            mock.patch.object(server, "AudioSessionRunner", return_value=audio_runner),
            mock.patch.object(server, "get_tts_engine", return_value=_FakeTtsEngine()),
            mock.patch.object(server, "OUT_DIR", tmp.name),
        ):
            sess = server.CoachSession(session_id=session_id, shared=_FakeSharedModels())
        sess._session_out_dir = lambda: (os.path.join(tmp.name, session_id), f"outputs/sessions/{session_id}")
        return sess, audio_runner, tmp

    def test_1_free_practice_multiturn_chain_and_thread_history(self) -> None:
        sess, audio, tmp = self._make_session("chain")
        try:
            start_res = sess.start_session(mode="free", video_enabled=False, context="Backend Engineer")
            self.assertEqual(start_res["mode"], "free")

            audio.slices = [
                {**audio.default_slice, "answer_text": "I rebuilt our ingestion queue and migrated storage without downtime for customers.", "word_count": 12},
                {**audio.default_slice, "answer_text": "We used idempotency keys and dual-write checks before switching reads over completely.", "word_count": 12},
                {**audio.default_slice, "answer_text": "Latency dropped forty percent and pager alerts fell to zero after launch.", "word_count": 12},
                {**audio.default_slice, "answer_text": "I would add shadow load tests earlier next time before cutting over traffic.", "word_count": 13},
            ]

            recorded_calls: list[dict] = []

            def fake_eval(**kwargs):
                recorded_calls.append(kwargs)
                if not kwargs["is_followup"]:
                    fu = "How did you guarantee zero data loss during the storage migration?"
                else:
                    idx = kwargs["followup_index"]
                    fu = f"Follow-up question number {idx + 2} probing next point?"
                return {
                    "no_speech": False,
                    "headline": "Tighten the opening",
                    "issues": [interviewer._issue("", problem="State outcome first.", solution_points=["Lead with result."])],
                    "what_worked": "",
                    "to_sharpen": "Lead with result.",
                    "followup_question": fu,
                    "spoken_response": "Lead with your result first.",
                }

            with mock.patch.object(server, "evaluate_answer_fast", side_effect=fake_eval):
                sess.turn_start(question="Opening pitch", is_followup=False, turn_index=0)
                r0 = sess.turn_finish(question="Opening pitch", is_followup=False, turn_index=0)
                self.assertEqual(r0["feedback"]["followup_question"], "How did you guarantee zero data loss during the storage migration?")

                sess.turn_start(question=r0["feedback"]["followup_question"], is_followup=True, turn_index=0, followup_index=0)
                r1 = sess.turn_finish(question=r0["feedback"]["followup_question"], is_followup=True, turn_index=0, followup_index=0)

                sess.turn_start(question=r1["feedback"]["followup_question"], is_followup=True, turn_index=0, followup_index=1)
                r2 = sess.turn_finish(question=r1["feedback"]["followup_question"], is_followup=True, turn_index=0, followup_index=1)

                sess.turn_start(question=r2["feedback"]["followup_question"], is_followup=True, turn_index=0, followup_index=2)
                sess.turn_finish(question=r2["feedback"]["followup_question"], is_followup=True, turn_index=0, followup_index=2)

            self.assertEqual(len(sess.turns), 1)
            followups = sess.turns[0]["followups"]
            self.assertEqual([f["followup_index"] for f in followups], [0, 1, 2])
            self.assertEqual(len(recorded_calls), 4)
            self.assertEqual(recorded_calls[0]["session_mode"], "free")
            self.assertEqual(recorded_calls[0]["thread_history"], [])
            self.assertEqual(len(recorded_calls[1]["thread_history"]), 1)
            self.assertEqual(len(recorded_calls[2]["thread_history"]), 2)
            self.assertEqual(len(recorded_calls[3]["thread_history"]), 3)
            self.assertIn("rebuilt our ingestion queue", recorded_calls[3]["thread_history"][0]["answer_text"])
            self.assertIn("idempotency keys", recorded_calls[3]["thread_history"][1]["answer_text"])
            self.assertIn("Latency dropped forty percent", recorded_calls[3]["thread_history"][2]["answer_text"])
        finally:
            tmp.cleanup()

    def test_2_soft_cap_enforced_at_max_followups(self) -> None:
        answer = "We reduced batch queue lag from ninety seconds down to four seconds using worker pooling."
        mocked_llm = {
            "headline": "Good result — tighten setup",
            "issues": [
                {
                    "quote": "reduced batch queue lag from ninety seconds",
                    "problem": "Mention team size and ownership earlier.",
                    "problem_points": ["Missing your direct ownership."],
                    "solution_points": ['Say: "I designed the worker pool and cut lag to 4s."'],
                }
            ],
            "followup_question": "This 7th follow-up must be stripped by deterministic cap!",
            "spoken_response": "Lead with your personal role first.",
        }

        with mock.patch.object(interviewer, "_call_gemini_json", return_value=mocked_llm):
            allowed = interviewer.evaluate_answer_fast(
                question="Follow-up 5",
                answer_text=answer,
                is_followup=True,
                session_mode="free",
                followup_index=interviewer.FREE_PRACTICE_MAX_FOLLOWUPS - 2,
            )
            self.assertNotEqual(allowed["followup_question"], "")

            capped = interviewer.evaluate_answer_fast(
                question="Follow-up 6",
                answer_text=answer,
                is_followup=True,
                session_mode="free",
                followup_index=interviewer.FREE_PRACTICE_MAX_FOLLOWUPS - 1,
            )
            self.assertEqual(capped["followup_question"], "")

        with mock.patch.object(interviewer, "_call_gemini_json", return_value=None):
            fallback_capped = interviewer.evaluate_answer_fast(
                question="Follow-up 6",
                answer_text=answer,
                is_followup=True,
                session_mode="free",
                followup_index=interviewer.FREE_PRACTICE_MAX_FOLLOWUPS - 1,
            )
            self.assertEqual(fallback_capped["followup_question"], "")

    def test_3_adaptive_mode_stops_after_first_followup(self) -> None:
        answer = "I investigated the database timeout and added an index that cut p95 latency by half."
        mocked_llm = {
            "headline": "Lead with the outcome",
            "issues": [
                {
                    "quote": "added an index that cut p95 latency",
                    "problem": "State baseline query time too.",
                    "problem_points": ["Missing starting latency."],
                    "solution_points": ['Say: "I cut p95 latency from 800ms to 400ms."'],
                }
            ],
            "followup_question": "Should never appear in adaptive after follow-up 1",
            "spoken_response": "State the starting number first.",
        }
        with mock.patch.object(interviewer, "_call_gemini_json", return_value=mocked_llm):
            parent = interviewer.evaluate_answer_fast(
                question="Tell me about a latency fix.",
                answer_text=answer,
                is_followup=False,
                session_mode="adaptive",
                followup_index=0,
            )
            self.assertNotEqual(parent["followup_question"], "")

            after_fu = interviewer.evaluate_answer_fast(
                question=parent["followup_question"],
                answer_text=answer,
                is_followup=True,
                session_mode="adaptive",
                followup_index=0,
            )
            self.assertEqual(after_fu["followup_question"], "")

    def test_4_retry_overwrite_isolation(self) -> None:
        sess, audio, tmp = self._make_session("retry")
        try:
            sess.start_session(mode="free", video_enabled=False, context="Product Manager")
            seen_histories: list[list[dict]] = []

            def fake_eval(**kwargs):
                seen_histories.append(list(kwargs.get("thread_history") or []))
                return {
                    "no_speech": False,
                    "headline": "Tighten metric",
                    "issues": [],
                    "what_worked": "",
                    "to_sharpen": "Add metric.",
                    "followup_question": "Next probe?",
                    "spoken_response": "Add metric.",
                }

            audio.slices = [
                {**audio.default_slice, "answer_text": "Opening pitch words stayed steady and clear.", "word_count": 7},
                {**audio.default_slice, "answer_text": "First follow-up answer stayed unchanged.", "word_count": 5},
                {**audio.default_slice, "answer_text": "Old buggy second follow-up attempt.", "word_count": 5},
                {**audio.default_slice, "answer_text": "Clean retried second follow-up answer with 30% lift.", "word_count": 8},
            ]

            with mock.patch.object(server, "evaluate_answer_fast", side_effect=fake_eval):
                sess.turn_start(question="Opening", is_followup=False, turn_index=0)
                sess.turn_finish(question="Opening", is_followup=False, turn_index=0)

                sess.turn_start(question="FU0", is_followup=True, turn_index=0, followup_index=0)
                sess.turn_finish(question="FU0", is_followup=True, turn_index=0, followup_index=0)

                sess.turn_start(question="FU1", is_followup=True, turn_index=0, followup_index=1)
                sess.turn_finish(question="FU1", is_followup=True, turn_index=0, followup_index=1)

                # Retry follow-up index 1 with the exact same coordinates
                sess.turn_start(question="FU1", is_followup=True, turn_index=0, followup_index=1)
                sess.turn_finish(question="FU1", is_followup=True, turn_index=0, followup_index=1)

            self.assertEqual(len(sess.turns), 1)
            self.assertEqual(sess.turns[0]["answer_text"], "Opening pitch words stayed steady and clear.")
            fus = sess.turns[0]["followups"]
            self.assertEqual(len(fus), 2)
            self.assertEqual([f["followup_index"] for f in fus], [0, 1])
            self.assertEqual(fus[0]["answer_text"], "First follow-up answer stayed unchanged.")
            self.assertEqual(fus[1]["answer_text"], "Clean retried second follow-up answer with 30% lift.")
            # On retry of index 1, thread_history must NOT include the old attempt at index 1
            self.assertEqual(len(seen_histories[3]), 2)
        finally:
            tmp.cleanup()

    def test_5_unanswered_followup_omitted_from_debrief(self) -> None:
        sess, audio, tmp = self._make_session("unanswered")
        try:
            sess.start_session(mode="free", video_enabled=False, context="Engineer")
            audio.slices = [
                {**audio.default_slice, "answer_text": "We shipped the billing rewrite across twelve services in six weeks.", "word_count": 11},
                {**audio.default_slice, "answer_text": "I owned the reconciliation script that caught duplicate charges early.", "word_count": 10},
                # Pending unanswered follow-up (user hits End & debrief silently)
                {**audio.default_slice, "answer_text": "", "word_count": 0},
            ]

            def fake_eval(**kwargs):
                return {
                    "no_speech": False,
                    "headline": "Good",
                    "issues": [interviewer._issue("shipped the billing rewrite", problem="Add test details.", solution_points=["Explain tests."])],
                    "what_worked": "",
                    "to_sharpen": "Add test details.",
                    "followup_question": "Suggested unanswered follow-up?",
                    "spoken_response": "Add test details.",
                }

            with (
                mock.patch.object(server, "evaluate_answer_fast", side_effect=fake_eval),
                mock.patch.object(interviewer, "_call_gemini_json", return_value=None),
                mock.patch.object(server, "run_ai_fusion_pipeline", None),
            ):
                sess.turn_start(question="Opening pitch", is_followup=False, turn_index=0)
                sess.turn_finish(question="Opening pitch", is_followup=False, turn_index=0)

                sess.turn_start(question="FU 1", is_followup=True, turn_index=0, followup_index=0)
                sess.turn_finish(question="FU 1", is_followup=True, turn_index=0, followup_index=0)

                # User opens follow-up 2 but clicks End & debrief without speaking
                sess.turn_start(question="Suggested unanswered follow-up?", is_followup=True, turn_index=0, followup_index=1)
                end_res = sess.end_session()

            debrief = end_res["debrief"]
            self.assertEqual(debrief["session_mode"], "free")
            self.assertEqual(len(debrief["per_question"]), 1)
            fus = debrief["per_question"][0]["followups"]
            self.assertEqual(len(fus), 1)
            self.assertEqual(fus[0]["question"], "FU 1")
        finally:
            tmp.cleanup()

    def test_6_strict_quote_grounding_and_filler_aggregation(self) -> None:
        turns = [
            {
                "turn_index": 0,
                "question": "Opening pitch",
                "answer_text": "Alpha parent answer built the payment router and cut checkout failures.",
                "delivery": {"wpm": 140, "fillers_count": 2, "filler_breakdown": {"um": 2}, "filler_example": "um built"},
                "feedback": {
                    "issues": [
                        interviewer._issue(
                            "built the payment router",
                            problem="Give exact failure drop.",
                            solution_points=['Say: "I cut checkout failures by 40%."'],
                        )
                    ],
                    "to_sharpen": "Give exact failure drop.",
                },
                "followups": [
                    {
                        "followup_index": 0,
                        "question": "How did you test retries?",
                        "answer_text": "Beta retry answer added exponential backoff and idempotency keys in production.",
                        "delivery": {"wpm": 145, "fillers_count": 3, "filler_breakdown": {"um": 3}, "filler_example": "um added"},
                        "feedback": {
                            "issues": [
                                interviewer._issue(
                                    "added exponential backoff",
                                    problem="State retry cap.",
                                    solution_points=['Say: "We capped retries at three attempts."'],
                                )
                            ],
                            "to_sharpen": "State retry cap.",
                        },
                    }
                ],
            }
        ]

        # 1. Cross-contaminated Gemini quotes must be stripped from the wrong answer
        cross_contaminated_ai = {
            "overall_impression": "Lead with numbers across both answers.",
            "strengths": ["Clear architecture."],
            "priorities": ["Lead with numbers."],
            "per_question": [
                {
                    "tags": ["Full response"],
                    "issues": [
                        {
                            "quote": "added exponential backoff",  # Belongs to follow-up, NOT parent!
                            "problem": "Parent missing percentage.",
                            "problem_points": ["No percentage drop."],
                            "solution_points": ['Say: "I cut failures by [your number]%."'],
                        }
                    ],
                    "what_was_missing": "Missing failure percentage.",
                    "stronger_rewrite": "I cut checkout failures by [your number]% using the payment router.",
                    "followups": [
                        {
                            "tags": ["Steady pace"],
                            "issues": [
                                {
                                    "quote": "built the payment router",  # Belongs to parent, NOT follow-up!
                                    "problem": "Missing backoff cap.",
                                    "problem_points": ["Max retries omitted."],
                                    "solution_points": ['Say: "We capped retries at [your number]."'],
                                }
                            ],
                            "what_was_missing": "Missing max retry count.",
                            "stronger_rewrite": "We added exponential backoff with idempotency keys and capped retries at [your number].",
                        }
                    ],
                }
            ],
        }

        with mock.patch.object(interviewer, "_call_gemini_json", return_value=cross_contaminated_ai):
            debrief = interviewer.build_full_debrief(turns, role="Backend", session_mode="free")

        self.assertEqual(debrief["session_mode"], "free")
        pq0 = debrief["per_question"][0]
        # Cross-answer quote must be cleared because it wasn't in parent answer_text
        self.assertEqual(pq0["issues"][0]["quote"], "")
        self.assertEqual(len(pq0["followups"]), 1)
        fu0 = pq0["followups"][0]
        # Cross-answer quote must be cleared because it wasn't in follow-up answer_text
        self.assertEqual(fu0["issues"][0]["quote"], "")
        self.assertIn("backoff", fu0["stronger_rewrite"])
        # Filler aggregation across parent (2) + followup (3) = 5 -> priority emitted
        self.assertTrue(any("um" in p and "5 times" in p for p in debrief["priorities"]))

        # 2. Offline fallback debrief also preserves strict isolation and session_mode
        fb_debrief = interviewer._fallback_debrief(turns, None, None, session_mode="free")
        self.assertEqual(fb_debrief["session_mode"], "free")
        self.assertEqual(fb_debrief["per_question"][0]["issues"][0]["quote"], "built the payment router")
        self.assertEqual(fb_debrief["per_question"][0]["followups"][0]["issues"][0]["quote"], "added exponential backoff")
        self.assertTrue(fb_debrief["per_question"][0]["followups"][0]["stronger_rewrite"])

    def test_7_turn_slice_wpm_and_interviewer_pace_thresholds(self) -> None:
        runner = audio_runner.AudioSessionRunner()
        short_words = [
            WordToken(word="word", start_ms=1000 + i * 320, end_ms=1220 + i * 320, probability=0.92)
            for i in range(6)
        ]
        runner._pipeline = SimpleNamespace(
            stt=SimpleNamespace(all_words=tuple(short_words), repetition_sightings=()),
            extractor=SimpleNamespace(pauses=()),
        )
        short_slice = runner.get_turn_slice(1000, 3200)
        self.assertIsNone(short_slice["wpm"])

        steady_words = [
            WordToken(word="word", start_ms=1000 + i * 400, end_ms=1220 + i * 400, probability=0.92)
            for i in range(12)
        ]
        runner._pipeline = SimpleNamespace(
            stt=SimpleNamespace(all_words=tuple(steady_words), repetition_sightings=()),
            extractor=SimpleNamespace(pauses=()),
        )
        steady_slice = runner.get_turn_slice(1000, 6000)
        self.assertIsNotNone(steady_slice["wpm"])
        assert steady_slice["wpm"] is not None
        self.assertGreaterEqual(steady_slice["wpm"], 140.0)
        self.assertLessEqual(steady_slice["wpm"], 160.0)

        self.assertIsNone(interviewer._delivery_issue({"wpm": 195}, word_count=12))
        fast_issue = interviewer._delivery_issue({"wpm": 195}, word_count=24)
        self.assertIsNotNone(fast_issue)
        self.assertNotIn("Rushed pace", interviewer._build_tags("six short fast words here", {"wpm": 195}))
        self.assertIn(
            "Rushed pace",
            interviewer._build_tags(
                "one two three four five six seven eight nine ten eleven twelve",
                {"wpm": 195},
            ),
        )

    def test_8_configurable_policy_suppresses_pause_cue_during_speech_and_flush(self) -> None:
        gate = HalfDuplexEchoGate(tail_guard_ms=400)
        tts = MockTTSBackend(echo_gate=gate)
        policy = audio_runner._ConfigurableCoachingPolicy(interrupt_immediately=True)

        def _acoustic(t_ms: int, is_speech: bool, active_pause_ms: int = 0) -> AcousticFeatures:
            return AcousticFeatures(
                t_ms=t_ms,
                window_ms=8000,
                is_speech=is_speech,
                speech_prob=0.9 if is_speech else 0.05,
                rms_dbfs=-22.0 if is_speech else -70.0,
                rms_std_dbfs=3.0,
                rms_drop_db=1.0,
                pitch_semitones=0.0 if is_speech else None,
                pitch_std_semitones=2.0,
                pitch_range_p90_p10_semitones=4.0,
                active_pause_ms=active_pause_ms,
                voiced_ratio=0.6,
                voiced_frame_count=60,
            )

        policy.on_vad_frame(1000, is_speech=True, tts=tts)
        ev = policy.on_dsp_tick(4200, _acoustic(4200, is_speech=False, active_pause_ms=3100))
        self.assertIsNotNone(ev)

        # Even in immediate mode, fluency_long_pause must not fire while user is talking or on a short <800ms breath.
        for i in range(14):
            self.assertIsNone(policy.on_vad_frame(4232 + i * 32, is_speech=True, tts=tts))
        for i in range(12):
            self.assertIsNone(policy.on_vad_frame(4680 + i * 32, is_speech=False, tts=tts))
        self.assertEqual(len(tts.spoken_cues), 0)

        # Synthetic silence during wait_for_stt_flush must not trigger pause cues and clears pending pause cue.
        policy.set_turn_active(False)
        self.assertIsNone(policy.pending_event)
        self.assertIsNone(policy.on_dsp_tick(8000, _acoustic(8000, is_speech=False, active_pause_ms=3500)))

        # New turn ignores prior-turn pauses and still catches a real stall when silent >= 800 ms.
        policy.on_turn_start(existing_pauses=[PauseInterval(1000, 4200, 3200)])
        policy.on_vad_frame(9000, is_speech=True, tts=tts)
        for i in range(26):
            policy.on_vad_frame(12000 + i * 32, is_speech=False, tts=tts)
        ev2 = policy.on_dsp_tick(12800, _acoustic(12800, is_speech=False, active_pause_ms=3100))
        self.assertIsNotNone(ev2)
        delivered = policy.on_vad_frame(12832, is_speech=False, tts=tts)
        self.assertIsNotNone(delivered)
        assert delivered is not None
        self.assertEqual(delivered.reason_code, "fluency_long_pause")

    def test_9_bridge_stt_tentative_words_preview(self) -> None:
        class _PreviewModel:
            def transcribe(self, _audio: object, **_kwargs: object) -> tuple[list[object], None]:
                words = [
                    SimpleNamespace(word="hello", start=0.20, end=0.50, probability=0.95),
                    SimpleNamespace(word="preview", start=0.90, end=1.10, probability=0.95),
                    SimpleNamespace(word="noise", start=1.12, end=1.20, probability=0.25),
                ]
                seg = SimpleNamespace(text="hello preview noise", avg_logprob=-0.2, compression_ratio=1.0, words=words)
                return [seg], None

        stt = audio_runner._BridgeChunkedSTT(
            hop_ms=1200,
            chunk_ms=4000,
            overlap_ms=1500,
            right_lookahead_ms=500,
            model=_PreviewModel(),
        )
        pcm = np.zeros(512, dtype=np.int16).tobytes()
        for idx in range(40):  # 1,280 ms -> triggers 1st hop at 1,216 ms (safe_end=716 ms)
            t_ms = idx * 32
            stt.push_frame(
                AudioFrame(
                    frame_index=idx,
                    t_ms=t_ms,
                    duration_ms=32,
                    sample_rate_hz=16000,
                    channels=1,
                    pcm_s16le=pcm,
                    is_gated_tts=False,
                ),
                is_speech=(t_ms < 1120),
            )

        self.assertEqual([w.word for w in stt.all_words], ["hello"])
        # Low-probability (0.25) edge guess must be filtered from tentative preview.
        self.assertEqual([w.word for w in stt.tentative_words], ["preview"])

        # Backlog deferral: while _defer_decode is True, frames buffer without decoding;
        # once cleared, the very next frame triggers the deferred catch-up decode.
        calls_before_defer = stt.decode_calls
        stt._defer_decode = True
        for idx in range(40, 90):  # +1,600 ms
            stt.push_frame(
                AudioFrame(
                    frame_index=idx,
                    t_ms=idx * 32,
                    duration_ms=32,
                    sample_rate_hz=16000,
                    channels=1,
                    pcm_s16le=pcm,
                    is_gated_tts=False,
                ),
                is_speech=True,
            )
        self.assertEqual(stt.decode_calls, calls_before_defer)
        stt._defer_decode = False
        stt.push_frame(
            AudioFrame(
                frame_index=90,
                t_ms=90 * 32,
                duration_ms=32,
                sample_rate_hz=16000,
                channels=1,
                pcm_s16le=pcm,
                is_gated_tts=False,
            ),
            is_speech=True,
        )
        self.assertEqual(stt.decode_calls, calls_before_defer + 1)

        stt.flush(2912)
        self.assertEqual([w.word for w in stt.all_words], ["hello", "preview", "noise"])
        self.assertEqual(stt.tentative_words, ())

        stt.clear_tentative()
        self.assertEqual(stt.tentative_words, ())
        stt.replace_turn_words(0, 2912, [WordToken("clean", 100, 400, 0.99)])
        self.assertEqual([w.word for w in stt.all_words], ["clean"])
        self.assertEqual(stt.tentative_words, ())


if __name__ == "__main__":
    unittest.main()
