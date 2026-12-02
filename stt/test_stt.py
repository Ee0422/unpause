"""Unit tests for the stt module."""

from __future__ import annotations

import unittest

from stt.main import build_transcript_payload, detect_fillers, detect_speed_spikes


def _make_words(tokens: list[str], start_ms: int, step_ms: int) -> list[dict]:
    """Generate synthetic timestamped word entries spaced by step_ms."""
    words = []
    t = start_ms
    for token in tokens:
        words.append(
            {
                "word": token,
                "start_ms": t,
                "end_ms": t + int(step_ms * 0.8),
                "probability": 0.99,
            }
        )
        t += step_ms
    return words


class TestSttModule(unittest.TestCase):
    def test_detect_fillers_single_and_multi_without_double_count(self) -> None:
        words = _make_words(
            ["So,", "um,", "you", "know,", "we", "sort", "of", "like", "deployed", "it."],
            start_ms=1000,
            step_ms=400,
        )
        events = detect_fillers(words)
        values = [e["value"] for e in events]

        self.assertEqual(values, ["um", "you know", "sort of", "like"])
        self.assertTrue(all(e["type"] == "filler_word" and e["source"] == "stt" for e in events))

    def test_detect_speed_spikes_normal_vs_rush(self) -> None:
        # 2 words/sec baseline during first 20s (40 words spaced by 500ms)
        baseline_words = _make_words(["word"] * 40, start_ms=0, step_ms=500)
        # Normal continuation: 10 words at 500ms step (2 words/sec)
        normal_words = baseline_words + _make_words(["steady"] * 10, start_ms=20500, step_ms=500)

        baseline_wps, normal_events = detect_speed_spikes(normal_words)
        self.assertAlmostEqual(baseline_wps, 2.0, delta=0.2)
        self.assertEqual(normal_events, [])

        # Sudden rush after 20s: 18 words in 4.5s (4 words/sec = ~2x baseline)
        rushed_words = baseline_words + _make_words(["rush"] * 18, start_ms=21000, step_ms=250)
        _, rush_events = detect_speed_spikes(rushed_words)
        self.assertGreaterEqual(len(rush_events), 1)
        self.assertEqual(rush_events[0]["type"], "speed_up")
        self.assertEqual(rush_events[0]["source"], "stt")
        self.assertGreaterEqual(rush_events[0]["value"], 1.35)

    def test_build_transcript_payload_structure_and_sorting(self) -> None:
        seg0_words = _make_words(["Hello", "everybody"] * 10, start_ms=0, step_ms=500)
        seg1_words = _make_words(
            ["we", "uh", "actually", "rushed", "through", "all", "these", "cache", "details", "really", "fast", "today", "now", "right", "here"],
            start_ms=21000,
            step_ms=250,
        )
        segments = [
            {"id": 0, "start_ms": 0, "end_ms": 10000, "text": "Hello everybody", "words": seg0_words},
            {"id": 1, "start_ms": 21000, "end_ms": 25000, "text": "we uh actually rushed ...", "words": seg1_words},
        ]
        payload = build_transcript_payload(segments, source="sample/test.wav", language="en")

        self.assertIn("meta", payload)
        self.assertIn("segments", payload)
        self.assertIn("events", payload)
        self.assertEqual(payload["meta"]["source"], "sample/test.wav")
        self.assertEqual(payload["meta"]["duration_ms"], 25000)

        t_values = [e["t_ms"] for e in payload["events"]]
        self.assertEqual(t_values, sorted(t_values))
        event_types = {e["type"] for e in payload["events"]}
        self.assertIn("filler_word", event_types)


if __name__ == "__main__":
    unittest.main()
