# audio/

Extracts acoustic anomaly events from microphone input or an audio file.

- **Input:** Mic stream or audio file path (`--input`)
- **Output:** `outputs/audio_features.json` (list of `{t_ms, type, value}` events)
- **Run stub:** `python audio/main.py`
