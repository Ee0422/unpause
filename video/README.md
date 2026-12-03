# video/

Optional facial expression, gaze, and head-pose signal extractor.

- **Input:** Camera stream or video file path (`--input`)
- **Output:** `outputs/video_features.json` (list of `{t_ms, type, value, source: "video"}` events)
- **Run stub:** `python video/main.py`
