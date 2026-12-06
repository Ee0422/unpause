"""Regression test for guarding unsupported looking_away directions in video_bridge/server.py."""

from __future__ import annotations

import unittest
from unittest import mock

from video.detectors import Baseline
from video_bridge import server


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
    voice_available = False

    def create_pipeline(self) -> _FakePipeline:
        return _FakePipeline()


class _FakeTtsEngine:
    def status(self) -> dict:
        return {"ok": True, "ready": True, "loading": False, "default_voice": "claire", "voices": []}


class VideoCoachNudgeGuardTests(unittest.TestCase):
    def test_repeated_down_up_off_frame_looking_away_does_not_raise_keyerror(self) -> None:
        with mock.patch.object(server, "get_tts_engine", return_value=_FakeTtsEngine()):
            sess = server.CoachSession(session_id="test_guard", shared=_FakeSharedModels())

        events = []
        t_ms = 1000
        for direction in ("down", "down", "down", "up", "up", "up", "off-frame", "off-frame", "off-frame"):
            events.append(
                {
                    "t_ms": t_ms,
                    "type": "looking_away",
                    "value": {"direction": direction, "duration_s": 1.6},
                    "source": "video",
                }
            )
            t_ms += 1000

        with sess._lock:
            sess._drain_coach_events_locked(events, t_ms)
            latest_nudge = sess._pick_nudge(False)

        self.assertIsNotNone(latest_nudge)
        self.assertEqual(latest_nudge["kind"], "gaze")
        self.assertIn("Center yourself", latest_nudge["message"])
        self.assertEqual(len(sess.coach.nudges), 9)


if __name__ == "__main__":
    unittest.main()
