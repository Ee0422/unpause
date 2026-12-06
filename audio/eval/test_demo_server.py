"""Automated HTTP & SSE integration tests for `audio/demo/server.py`."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from audio.demo.server import DemoHTTPServer, create_demo_server


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        return int(resp.status), json.loads(raw)


class TestDemoServer(unittest.TestCase):
    def _start_test_server(self, tmp_dir: str) -> tuple[DemoHTTPServer, threading.Thread]:
        out_path = Path(tmp_dir) / "audio_features.json"
        server = create_demo_server(host="127.0.0.1", port=0, output_path=out_path)
        srv_thread = threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.1),
            name="test-demo-http-server",
            daemon=True,
        )
        srv_thread.start()
        return server, srv_thread

    def _assert_no_leaked_threads(self) -> None:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            leaked = [
                t.name
                for t in threading.enumerate()
                if t.is_alive()
                and (
                    t.name.startswith("unpause-")
                    or t.name == "test-demo-http-server"
                    or t.name == "test-demo-sse-reader"
                )
            ]
            if not leaked:
                return
            time.sleep(0.05)
        leaked = [
            t.name
            for t in threading.enumerate()
            if t.is_alive()
            and (
                t.name.startswith("unpause-")
                or t.name == "test-demo-http-server"
                or t.name == "test-demo-sse-reader"
            )
        ]
        self.assertEqual(leaked, [], f"Leaked background threads: {leaked}")

    def test_get_clips_and_index_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            server, srv_thread = self._start_test_server(tmp_dir)
            try:
                with urllib.request.urlopen(f"{server.base_url}/", timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                self.assertIn("Unpause Live Audio Coach", html)
                self.assertIn("Start Live Coaching", html)
                self.assertIn("Test Speaker Sound", html)
                self.assertIn("/api/devices", html)
                self.assertIn("Rolling 8 s Window (updates every 2 s)", html)
                self.assertIn("Coaching Side Chat", html)
                self.assertNotIn("Unseen Clean Voice", html)
                self.assertNotIn("Fast Pace Demo", html)
                self.assertNotIn("Long Pauses Demo", html)

                status, data = _http_json(f"{server.base_url}/api/clips")
                self.assertEqual(status, 200)
                clips = data["clips"]
                clip_ids = {c["id"] for c in clips}
                for required in ("baseline_steady", "rushed_pace", "filler_heavy", "long_pauses"):
                    self.assertIn(required, clip_ids)
                for c in clips:
                    self.assertTrue(c["available"])
                    self.assertGreater(c["duration_s"], 0.0)
            finally:
                server.close_and_shutdown()
                srv_thread.join(timeout=5.0)
        self._assert_no_leaked_threads()

    def test_invalid_start_returns_400_and_idle_stop_is_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            server, srv_thread = self._start_test_server(tmp_dir)
            try:
                for bad_wav in (
                    "audio/eval/fixtures/does_not_exist.wav",
                    "../outputs/escape.wav",
                    None,
                ):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        _http_json(
                            f"{server.base_url}/api/start",
                            method="POST",
                            payload={"mode": "replay", "wav_path": bad_wav, "tts": "mock", "device": "cpu"},
                        )
                    self.assertEqual(ctx.exception.code, 400)
                    ctx.exception.close()

                stop_status, stop_data = _http_json(f"{server.base_url}/api/stop", method="POST", payload={})
                self.assertEqual(stop_status, 200)
                self.assertTrue(stop_data["ok"])
                self.assertTrue(stop_data["already_stopped"])
            finally:
                server.close_and_shutdown()
                srv_thread.join(timeout=5.0)
        self._assert_no_leaked_threads()

    def test_get_devices_and_test_sound_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            server, srv_thread = self._start_test_server(tmp_dir)
            try:
                dev_status, dev_data = _http_json(f"{server.base_url}/api/devices")
                self.assertEqual(dev_status, 200)
                self.assertIsInstance(dev_data["devices"], list)
                self.assertIn("default_index", dev_data)

                snd_status, snd_data = _http_json(
                    f"{server.base_url}/api/test-sound",
                    method="POST",
                    payload={"text": "Audio coach ready."},
                )
                self.assertEqual(snd_status, 200)
                self.assertTrue(snd_data["ok"], f"Speaker sound test failed: {snd_data}")
                self.assertEqual(snd_data["tts_errors"], 0)
                self.assertGreater(snd_data["duration_ms"], 300.0)
                self.assertIsNone(snd_data["error"])
            finally:
                server.close_and_shutdown()
                srv_thread.join(timeout=5.0)
        self._assert_no_leaked_threads()

    def test_replay_filler_heavy_sse_stream_and_zero_leaked_threads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            server, srv_thread = self._start_test_server(tmp_dir)
            events: list[tuple[str, dict[str, Any]]] = []
            events_lock = threading.Lock()
            connected_evt = threading.Event()
            summary_evt = threading.Event()
            stop_reader = threading.Event()
            reader_errors: list[Exception] = []

            def _read_sse() -> None:
                try:
                    req = urllib.request.Request(f"{server.base_url}/api/stream", method="GET")
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        current_event = "message"
                        while not stop_reader.is_set():
                            raw_line = resp.readline()
                            if not raw_line:
                                break
                            line = raw_line.decode("utf-8").rstrip("\r\n")
                            if line.startswith(":"):
                                connected_evt.set()
                                continue
                            if line.startswith("event:"):
                                current_event = line[len("event:") :].strip()
                                continue
                            if line.startswith("data:"):
                                payload = json.loads(line[len("data:") :].strip())
                                with events_lock:
                                    events.append((current_event, payload))
                                if current_event == "status":
                                    connected_evt.set()
                                if current_event == "summary":
                                    summary_evt.set()
                                    break
                            elif line == "":
                                current_event = "message"
                except Exception as exc:
                    if not stop_reader.is_set():
                        reader_errors.append(exc)

            sse_thread = threading.Thread(target=_read_sse, name="test-demo-sse-reader", daemon=True)
            sse_thread.start()
            try:
                self.assertTrue(connected_evt.wait(timeout=5.0), "SSE stream failed to connect")

                start_status, start_data = _http_json(
                    f"{server.base_url}/api/start",
                    method="POST",
                    payload={
                        "mode": "replay",
                        "wav_path": "audio/eval/fixtures/filler_heavy.wav",
                        "tts": "mock",
                        "device": "cpu",
                        "realtime": False,
                    },
                )
                self.assertEqual(start_status, 200)
                self.assertTrue(start_data["ok"])

                self.assertTrue(summary_evt.wait(timeout=45.0), "Timed out waiting for SSE summary event")
                self.assertEqual(reader_errors, [], f"SSE reader encountered errors: {reader_errors}")

                stop_status, stop_data = _http_json(f"{server.base_url}/api/stop", method="POST", payload={})
                self.assertEqual(stop_status, 200)
                self.assertTrue(stop_data["ok"])
                self.assertIsNotNone(stop_data["session_score"])
                self.assertGreaterEqual(stop_data["exported_events_count"], 1)

                with events_lock:
                    telemetry_events = [d for ev, d in events if ev == "telemetry"]
                    level_events = [d for ev, d in events if ev == "level"]
                    coach_events = [d for ev, d in events if ev == "coach_event"]
                    summary_events = [d for ev, d in events if ev == "summary"]

                self.assertGreaterEqual(len(telemetry_events), 1)
                self.assertGreaterEqual(len(level_events), 1)
                self.assertTrue(
                    any(ev.get("dimension") == "fluency" for ev in coach_events),
                    f"Expected a fluency coach_event in {coach_events}",
                )
                self.assertEqual(len(summary_events), 1)
                self.assertGreaterEqual(summary_events[0]["exported_events_count"], 1)
                self.assertTrue(Path(summary_events[0]["output_path"]).is_file())
            finally:
                stop_reader.set()
                server.close_and_shutdown()
                sse_thread.join(timeout=5.0)
                srv_thread.join(timeout=5.0)

        self._assert_no_leaked_threads()


if __name__ == "__main__":
    unittest.main()
