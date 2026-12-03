# stt/

Transcribes speech with word-level timestamps using `faster-whisper` and extracts linguistic/timing anomaly events (`filler_word`, `speed_up`) relative to the speaker's own baseline pace.

- **Input:** Audio or video file path (`--input`)
- **Output:** `outputs/transcript.json` (timestamped segments, word list, and `stt` events)

## Usage

```bash
python stt/main.py --input sample/demo.wav --output outputs/transcript.json
```

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--input` | *(required)* | Path to audio/video file |
| `--output` | `outputs/transcript.json` | Output JSON path |
| `--model` | `base` | `faster-whisper` model size (`tiny`, `base`, `small`, etc.) |
| `--device` | `auto` | Compute device (`auto`, `cpu`, `cuda`) |
| `--compute-type` | `int8` | CTranslate2 precision (`int8`, `float16`, `float32`) |
| `--language` | `None` | Optional ISO language code (auto-detected if omitted) |

## Output Schema (`outputs/transcript.json`)

```json
{
  "meta": {
    "source": "sample/demo.wav",
    "duration_ms": 34000,
    "language": "en",
    "baseline_wps": 2.4
  },
  "segments": [
    {
      "id": 0,
      "start_ms": 24000,
      "end_ms": 29500,
      "text": "we used that um cache sync mechanism",
      "words": [
        { "word": "we", "start_ms": 24000, "end_ms": 24200, "probability": 0.98 }
      ]
    }
  ],
  "events": [
    { "t_ms": 25100, "type": "filler_word", "value": "um", "source": "stt" },
    { "t_ms": 27000, "type": "speed_up", "value": 1.45, "source": "stt" }
  ]
}
```

## Tests

```bash
python -m unittest discover -s stt -p "test_*.py" -v
```
