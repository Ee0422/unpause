"""Unit tests for the ai fusion, diagnosis, and verification pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ai.fusion import cluster_anomalies
from ai.llm import verify_followup_answer
from ai.main import run_pipeline


class TestAiPipeline(unittest.TestCase):
    def _write_json(self, path: Path, data: object) -> None:
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def test_audio_only_mode_when_video_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_p = root / "audio_features.json"
            trans_p = root / "transcript.json"
            out_p = root / "diagnosis.json"

            self._write_json(
                audio_p,
                [
                    {"t_ms": 25000, "type": "long_pause", "value": 1200},
                    {"t_ms": 26200, "type": "volume_drop", "value": -1.8},
                ],
            )
            self._write_json(
                trans_p,
                {
                    "segments": [
                        {
                            "id": 0,
                            "start_ms": 24000,
                            "end_ms": 28000,
                            "text": "we used that... cache sync mechanism",
                        }
                    ],
                    "events": [],
                },
            )

            result = run_pipeline(
                audio_path=audio_p,
                transcript_path=trans_p,
                video_path=root / "nonexistent_video.json",
                output_path=out_p,
                offline=True,
            )

            self.assertEqual(result["mode"], "audio_only")
            self.assertEqual(result["total_anomalies_analyzed"], 1)
            self.assertIn("trigger_text", result)
            self.assertIn("detected_signals", result)
            self.assertIn("root_cause", result)
            self.assertIn("diagnosis", result)
            self.assertIn("should_interrupt_now", result)
            self.assertIn("nudge", result["feedback"])
            self.assertIn("follow_up_question", result["feedback"])

    def test_audio_video_mode_merges_video_signals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_p = root / "audio_features.json"
            trans_p = root / "transcript.json"
            video_p = root / "video_features.json"
            out_p = root / "diagnosis.json"

            self._write_json(audio_p, [{"t_ms": 25000, "type": "long_pause", "value": 1100}])
            self._write_json(
                video_p,
                [{"t_ms": 26000, "type": "look_away", "value": 1.6, "source": "video"}],
            )
            self._write_json(
                trans_p,
                {
                    "segments": [
                        {
                            "id": 0,
                            "start_ms": 24500,
                            "end_ms": 27500,
                            "text": "Our database sharding strategy handles peak traffic cleanly.",
                        }
                    ],
                    "events": [],
                },
            )

            result = run_pipeline(
                audio_path=audio_p,
                transcript_path=trans_p,
                video_path=video_p,
                output_path=out_p,
                offline=True,
            )

            self.assertEqual(result["mode"], "audio_video")
            self.assertIn("look_away", result["detected_signals"])
            self.assertEqual(result["inferred_scenario"], "technical_deep_dive")

    def test_warmup_and_single_signal_gating_and_cooldown(self) -> None:
        segments = [
            {
                "id": 0,
                "start_ms": 1000,
                "end_ms": 15000,
                "text": "I have five years of experience building distributed backend systems.",
            },
            {
                "id": 1,
                "start_ms": 20000,
                "end_ms": 23000,
                "text": "We reduced query latency by forty percent using read replicas.",
            },
            {
                "id": 2,
                "start_ms": 25500,
                "end_ms": 29500,
                "text": "And then we built... the cache sync pipeline.",
            },
            {
                "id": 3,
                "start_ms": 30000,
                "end_ms": 34000,
                "text": "Maybe it sort of synced asynchronously across nodes.",
            },
        ]
        events = [
            # Inside warmup (<20000ms) -> ignored
            {"t_ms": 5000, "type": "long_pause", "value": 1500, "source": "audio"},
            {"t_ms": 5500, "type": "volume_drop", "value": -2.0, "source": "audio"},
            # Isolated single signal on confident speech (>4s away from 26000ms) -> ignored
            {"t_ms": 21000, "type": "volume_drop", "value": -0.7, "source": "audio"},
            # Valid multi-signal cluster at 26000ms -> accepted
            {"t_ms": 26000, "type": "long_pause", "value": 1200, "source": "audio"},
            {"t_ms": 27000, "type": "volume_drop", "value": -1.8, "source": "audio"},
            # Within 12s cooldown of 26000ms -> suppressed
            {"t_ms": 31000, "type": "long_pause", "value": 1100, "source": "audio"},
            {"t_ms": 32000, "type": "filler_word", "value": "sort of", "source": "stt"},
        ]

        clusters = cluster_anomalies(
            events=events,
            segments=segments,
            warmup_ms=20000,
            window_ms=4000,
            cooldown_ms=12000,
        )
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["t_ms"], 26000)

    def test_single_signal_with_weak_content_triggers(self) -> None:
        segments = [
            {
                "id": 0,
                "start_ms": 24000,
                "end_ms": 28000,
                "text": "I guess maybe we sort of rolled it out.",
            }
        ]
        events = [{"t_ms": 25000, "type": "long_pause", "value": 1300, "source": "audio"}]

        clusters = cluster_anomalies(events=events, segments=segments, warmup_ms=20000)
        self.assertEqual(len(clusters), 1)

    def test_verify_followup_answer_clears_or_keeps_flag(self) -> None:
        item = {
            "trigger_text": "we used that... cache sync mechanism",
            "detected_signals": ["long_pause_1.2s", "volume_drop"],
            "root_cause": "story_transition_gap",
            "diagnosis": "Transition gap (not a knowledge gap)",
            "should_interrupt_now": True,
            "verified_cleared": False,
            "feedback": {
                "nudge": "Lead with the outcome.",
                "follow_up_question": "Which step of the sync was hardest to handle?",
            },
        }

        strong = verify_followup_answer(
            item,
            "We used an idempotency key with Redis distributed locks so concurrent cache updates could not overwrite newer writes.",
            offline=True,
        )
        self.assertTrue(strong["verified_cleared"])

        weak = verify_followup_answer(
            item,
            "Not sure, maybe it just synced somehow.",
            offline=True,
        )
        self.assertFalse(weak["verified_cleared"])


if __name__ == "__main__":
    unittest.main()
