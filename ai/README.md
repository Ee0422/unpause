# ai/

Fuses detected audio, STT, and optional video signals with the transcript, filters out personal-baseline warmup and isolated blips, diagnoses the root cause of a stumble, and generates actionable coaching nudges + verification follow-up questions.

- **Inputs:** `outputs/audio_features.json`, `outputs/transcript.json`, optional `outputs/video_features.json`
- **Output:** `outputs/diagnosis.json`

## Quick Demo (Offline, No API Key Needed)

```bash
python ai/main.py --demo --offline
```

Verify a follow-up answer against the generated diagnosis:

```bash
python ai/main.py --verify-reply "We used an idempotency key with Redis distributed locks so concurrent cache updates could not overwrite newer writes." --offline
```

## Full Usage

```bash
python ai/main.py \
  --audio outputs/audio_features.json \
  --transcript outputs/transcript.json \
  --video outputs/video_features.json \
  --output outputs/diagnosis.json \
  --context-text "Senior backend engineer interview"
```

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--audio` | `outputs/audio_features.json` | Acoustic events JSON |
| `--transcript` | `outputs/transcript.json` | Transcript segments + STT events JSON |
| `--video` | `outputs/video_features.json` | Optional video events JSON (skipped cleanly if absent -> `audio_only` mode) |
| `--output` | `outputs/diagnosis.json` | Output diagnosis JSON |
| `--context` | `None` | Optional path to résumé/topic `.txt` file |
| `--context-text` | `""` | Optional inline topic/résumé text |
| `--warmup-ms` | `20000` | Warm-up baseline window ignored for anomaly triggering |
| `--offline` | `False` | Use deterministic local classifier instead of calling an LLM |
| `--demo` | `False` | Generate mock inputs in `outputs/` and run the full pipeline |
| `--verify-reply` | `None` | Evaluate a follow-up response against the latest item in `outputs/diagnosis.json` |

### Environment Variables (Optional LLM Mode)

Set in `.env` (never commit `.env`):
- `LLM_API_KEY` (or `GEMINI_API_KEY`)
- `LLM_MODEL` (e.g. `gemini-2.5-flash` or `gpt-4o-mini`)
- `LLM_BASE_URL` (optional, for OpenAI-compatible endpoints)

If no key is set or an API call fails, `ai/` automatically falls back to its deterministic local heuristic so the demo stays reliable.

## Output Schema (`outputs/diagnosis.json`)

```json
{
  "trigger_text": "And then we used that... cache sync mechanism across regions.",
  "detected_signals": ["long_pause_1.2s", "filler_uh", "volume_drop", "look_away"],
  "root_cause": "story_transition_gap",
  "diagnosis": "Transition gap (not a knowledge gap)",
  "should_interrupt_now": true,
  "verified_cleared": false,
  "feedback": {
    "nudge": "Say the outcome of 'used cache sync' first, then explain how it connects.",
    "follow_up_question": "Which part of 'used cache sync' was hardest to get right?"
  },
  "mode": "audio_video",
  "inferred_scenario": "technical_deep_dive",
  "total_anomalies_analyzed": 1,
  "items": []
}
```

## Tests

```bash
python -m unittest discover -s ai -p "test_*.py" -v
```
