# `audio/` — Real-Time English Audio Coaching Module

Self-contained 3-stage local Python engine (**Collection → Analysis → Real-Time TTS Feedback**) built against objective, research-backed English speaking standards (no warm-up phase or personal-baseline calibration).

See [`audio/docs/AUDIO_SPEC.md`](docs/AUDIO_SPEC.md) for exact formulas, thresholds, latency budgets, and acceptance gates.

---

## Module Layout

```text
audio/
├── docs/AUDIO_SPEC.md        # Quantitative spec & acceptance gates
├── schemas.py                # Strict stdlib dataclass contracts
├── capture/                  # Stage 1A: 16 kHz mono LiveMicSource & WavReplaySource
├── features/                 # Stage 1A+1B: Silero/energy VAD, YIN F0 semitones, RMS dBFS, faster-whisper STT, disfluency filter
├── analyzer/                 # Stage 2: 10 s rolling evaluator (Pace, Fluency, Steadiness, Clarity) & JSON exporter
├── feedback/                 # Stage 3: Anti-nag CoachingPolicy, HalfDuplexEchoGate (+400 ms tail), offline TTS backends
├── eval/                     # Offline .wav evaluation harness, fixture recorder, and unit/integration tests
├── requirements.txt          # Windows CPU-safe audio dependencies
└── main.py                   # Real-time CLI orchestrator (`python -m audio.main`)
```

---

## Setup

Install dependencies from the repo root (no MSVC compilation required on Windows):

```powershell
pip install -r audio/requirements.txt
```

---

## Verification & Offline Evaluation

Run the full unit & pipeline integration suite:

```powershell
python -m unittest audio.eval.test_features audio.eval.test_analyzer_feedback audio.eval.test_pipeline -v
```

Record 16 kHz mono `.wav` fixtures (optional):

```powershell
python -m audio.eval.record_fixtures --list-devices
python -m audio.eval.record_fixtures --manifest audio/eval/fixtures/manifest.template.json
```

Run the offline `.wav` evaluation matrix across all 6 fixtures (strict CPU-only parity):

```powershell
python -m audio.eval.run_eval --manifest audio/eval/fixtures/manifest.json --device cpu
```

---

## Running the Real-Time Coach

### Offline `.wav` Replay Demo
```powershell
python -m audio.main --mode replay --wav audio/eval/fixtures/filler_heavy.wav --tts mock --device cpu --output outputs/audio_features.json
```

### Live Microphone Coach (Windows SAPI5 Local TTS + Echo Gate)
List microphone indices:
```powershell
python -m audio.main --list-devices
```

Start live coaching (`Ctrl+C` or `--duration` stops cleanly and writes `outputs/audio_features.json`):
```powershell
python -m audio.main --mode live --tts sapi --device auto --output outputs/audio_features.json
```

Optional flags:
- `--device {auto,cpu,cuda}` — compute device tiering (`auto` uses `tiny.en` CPU by default, or `small.en` CUDA if available)
- `--mic-device <index>` — select a specific microphone input device
- `--whisper-model <name>` — override Whisper model size
- `--duration <seconds>` — auto-stop timer for quick demos
- `--tts {sapi,mock,piper}` — swap offline TTS backend (`--piper-model <path.onnx>` for Piper)
- `--realtime` — pace `--mode replay` in real time with async STT worker thread

---

## Output Compatibility (`outputs/audio_features.json`)

Writes timestamped JSON events compatible with `ai/fusion.py`:

```json
[
  { "t_ms": 5632, "type": "long_pause", "value": 1728, "source": "audio" },
  { "t_ms": 1880, "type": "filler_word", "value": "um", "source": "audio" }
]
```
