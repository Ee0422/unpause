# AI Interview Video Coach

Real-time camera coach for interview practice: facial expression, gaze,
voice tone/pace, and outfit analysis — all local, no API cost.
See `USER_GUIDE.md` for the one-glance usage guide.

## Setup

```powershell
git clone https://github.com/<you>/<repo>.git
cd <repo>
python -m venv CV\.venv
CV\.venv\Scripts\pip install -r requirements.txt
```

## Run

```powershell
CV\.venv\Scripts\python.exe video\main.py
```

First run downloads the garment classifier automatically. Press **4** in the
video window for an outfit check; **M** for minimal HUD; **Q** to quit.

## Models (important!)

Two model files are needed. They are large binaries — either commit them
with **Git LFS**, or download them after cloning:

| file | size | what it does | get it from |
|---|---|---|---|
| `video/models/face_landmarker.task` | 3.7 MB | MediaPipe Face Landmarker (468 pts + blendshapes) | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task` |
| `video/deepfashion2.onnx` | 12 MB | DeepFashion2 shirt detector (13 garment classes) | `https://huggingface.co/dumbtintin/yolov8n-deepfashion2/resolve/main/yolov8n-deepfashion2.onnx` |
| `video/yolov8n-cls.pt` | 5.3 MB | ImageNet classifier fallback | auto-downloads on first use |

If a model file is missing, the corresponding feature degrades gracefully
(face pipeline falls back to Haar/FER; outfit falls back to neckline
heuristic).

## Architecture

System-wide design (mirrors the audio module of the AI high-pressure
interview trainer): cheap local **Detection** → event-triggered **Analysis**
→ structured **Feedback** payloads.

- **Input:** Camera stream or video file path (`--input`)
- **Output:** `outputs/video_features.json` (list of `{t_ms, type, value, source: "video"}` events)
  and `outputs/video_feedback.json` (coaching tips + rating report)
- **Run:** `python video/main.py` (from the repo root)

## File map

| file | role |
|---|---|
| `video/main.py` | entry point, live loop, HUD, mode switcher (keys 1-5, M) |
| `video/detectors.py` | expression/gaze/distress/outfit/grooming detectors, personal baseline |
| `video/coach.py` | coaching tips, instant nudges, rating aggregator |
| `video/voice.py` | mic monitor: RMS energy, speech pace, pause detection |
| `video/garment_detect.py` | garment detection interface (DeepFashion2 primary + ImageNet fallback) |
| `video/shirt_detector.py` | DeepFashion2 ONNX wrapper (CLAHE, 640×640, NMS) |
| `video/garments.py` | ImageNet classifier fallback |
| `USER_GUIDE.md` | end-user quick guide |

## Event types

| type | meaning |
|---|---|
| `expression_state` | 3-channel state: `smile` / `distress` / `neutral` + active state (EMA-smoothed, hysteresis-stabilized, adaptive personal thresholds) |
| `expression_professionalism` | weighted expression score, z-deviation vs personal baseline |
| `gaze_state` | on-camera/away, iris offset, head yaw in degrees |
| `looking_away` | emitted when away ≥ 0.8 s (anti-nuisance glances ignored) |
| `distress_level` | brow-stress-weighted distress composite, z-scored |
| `distress_alarm` | fires when distress crosses the escalation line (red border HUD) |
| `voice_state` | mic energy vs personal baseline, speech pace (peaks/s), pauses |
| `outfit_rating` | color match, formality, garment detected, grooming (hair/skin/tidiness), aura |
| `calibration_complete` | 20 s personal baseline + adaptive thresholds |

`video_feedback.json` contains `tips` (throttled coaching advice with
severity/positive flags) and `instant_nudges` (real-time state-change
feedback). The banner prioritizes outfit tips during the 10 s outfit-focus
window after a manual check (key 4).
