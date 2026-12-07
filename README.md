# Unpause

**Turn every pause into progress.**

Unpause is a real-time, 1-on-1 spoken interview and Q&A practice coach for job interviews, thesis defenses, and pitch Q&A. While you answer out loud, it listens to your delivery (pauses, speaking pace, volume drops, filler words) and optionally watches camera presence (eye contact and facial tension), gives quick coaching and follow-up questions after each turn, and finishes with a structured hiring-manager debrief.

> Built for the **YTL AI Lab Hackathon**. Released under [PolyForm Noncommercial 1.0.0](LICENSE) — a self-practice tool for candidates, never for screening or evaluating other people.

---

## Key Features

- **Two Practice Formats:**
  - **1-on-1 Interview (Adaptive):** Generates tailored questions from your target role, focus (`Mixed`, `Technical`, or `Behavioral`), and optional uploaded/pasted resume + key technical terms, followed by contextual follow-up questions.
  - **Free Practice:** Start with an open pitch or story and get progressive follow-ups based on what you actually said.
- **Spoken Interviewer & Live Notes:** Natural local TTS voices powered by **Kokoro-ONNX** (`Claire · Warm` default, plus `Michael`, `Emma`, `George`, or `Device voice`), live captions, and real-time **Live Notes** with filler highlights.
- **Real-Time Acoustic & Delivery Coaching:** Streams 16 kHz browser mic audio to **Silero VAD** + **faster-whisper** (`base.en` default, with `tiny.en` / `small.en` options) and delivers optional mid-answer spoken cues (`Natural pause` or `Immediate interrupt`).
- **Optional Camera Mirror & Live Face Analysis:** Uses **MediaPipe Face Landmarker** directly in your browser (with server JPEG fallback) to measure calibrated eye contact and facial tension without saving video.
  - **Shortcut:** Press **`D`** (or click **`Press D: Face analysis`** on the video tile) during a live session to inspect real-time `smile` / `distress` / `neutral` and gaze readouts.
  - **Pre-session Check Framing:** Optional lighting, framing, and attire check before you begin.
- **Private Accounts & Saved History (Optional):** Sign in with **Google OAuth** or **email & password** via **Supabase** to save debriefs privately in PostgreSQL with Row-Level Security (`supabase/migrations/0001_init.sql`), or run locally without Supabase using browser `localStorage`.

---

## Architecture & Repository Layout

```text
Browser (Next.js App Router — app/, components/, lib/)
  ├── Mic (16 kHz PCM) & Webcam (in-browser MediaPipe landmarks)
  ├── /api/video-coach/* ──> Python FastAPI Backend (video_bridge/server.py)
  │                             ├── audio/        (VAD, DSP, rolling metrics, policy)
  │                             ├── video/        (gaze, expression, outfit/framing)
  │                             ├── ai/           (multimodal fusion diagnosis)
  │                             ├── stt/          (speech-to-text helpers)
  │                             └── video_bridge/ (Kokoro TTS, Gemini interviewer, FastAPI)
  └── /api/sessions* & /auth/* ──> Supabase Auth + PostgreSQL (supabase/migrations/0001_init.sql)
```

| Folder | Role |
|---|---|
| `app/` | Next.js 16 App Router pages (marketing site, `/login`, `/signup`, `/dashboard`, `/practice`, `/questions`, `/history`, and `/api/*` routes) |
| `components/` | Shared UI components (`video-coach-camera.tsx`, `debrief-view.tsx`, `delivery-details-drawer.tsx`, auth forms, chrome) |
| `lib/` | Browser audio/TTS player (`browser-audio.ts`), in-browser MediaPipe (`browser-mediapipe.ts`), debrief helpers, Supabase clients |
| `video_bridge/` | Isolated FastAPI backend (`server.py`, `audio_runner.py`, `interviewer.py`, `tts_engine.py`, `signals.py`, `review.py`) |
| `audio/`, `video/`, `ai/`, `stt/` | Core signal-processing, computer vision, fusion, and STT modules |
| `supabase/` | SQL migrations (`0001_init.sql`) for profiles, OAuth links, sessions, turns, debriefs, and RLS policies |
| `scripts/` | Local PowerShell helper scripts (`start-video-bridge.ps1`) |

---

## Getting Started (Local Development)

### Prerequisites
- **Node.js 18+** (with `npm`)
- **Python 3.10–3.13**
- **Git LFS** (`git lfs install`) for camera model weights (`video/models/face_landmarker.task` and `video/deepfashion2.onnx`)

### 1. Clone & Pull Model Weights
```bash
git clone https://github.com/Ee0422/unpause.git
cd unpause
git lfs install
git lfs pull
```

### 2. Install Python & Node Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r video_bridge\requirements-bridge.txt
npm install
```

**macOS / Linux:**
```bash
python3 -m venv .venv
.venv/bin/pip install -r video_bridge/requirements-bridge.txt
npm install
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` (or `.env.local` for Next.js) — **never commit `.env` files**:

```env
# Python backend (video_bridge)
GEMINI_API_KEY=                   # Optional: enables Gemini question planning, turn feedback & debriefs
UNPAUSE_INTERNAL_TOKEN=           # Recommended in production: shared secret with Next.js proxy
UNPAUSE_CORS_ORIGINS=http://localhost:3000
UNPAUSE_WHISPER_MODEL=base.en

# Next.js frontend
VIDEO_BRIDGE_URL=http://127.0.0.1:8765
VIDEO_BRIDGE_TOKEN=               # Must match UNPAUSE_INTERNAL_TOKEN if set

# Supabase Auth & Database (optional — omit for local-only mode using localStorage)
NEXT_PUBLIC_SUPABASE_URL=
NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY=
```

- **Without `GEMINI_API_KEY`:** The Practice Room still works offline using built-in fallback questions and local evaluation.
- **With Supabase enabled:** Apply `supabase/migrations/0001_init.sql` in your Supabase SQL editor (or `supabase db push`) to create the RLS-protected tables and profile trigger, and configure Google OAuth redirect URL (`<your-origin>/auth/callback`) if using Google sign-in.

### 4. Run Backend & Frontend (Two Terminals)

**Terminal 1 — Python Backend (`video_bridge`):**
- Windows (PowerShell):
  ```powershell
  .\scripts\start-video-bridge.ps1
  ```
- macOS / Linux:
  ```bash
  .venv/bin/python video_bridge/server.py
  ```
*(First startup caches quantized Kokoro voice weights in `video_bridge/.cache/` and Whisper `base.en` outside Git.)*

**Terminal 2 — Next.js Web App (from repo root):**
```bash
npm run dev
```

Open `http://localhost:3000` (or go straight to `http://localhost:3000/practice`) and allow microphone and optional camera permissions.

---

## Running Tests & Build Checks

```powershell
# Python syntax & unit tests
.\.venv\Scripts\python.exe -m py_compile video_bridge/server.py video_bridge/audio_runner.py
.\.venv\Scripts\python.exe -m unittest video_bridge/test_video_coach_nudge_guard.py audio.eval.test_features audio.eval.test_analyzer_feedback

# TypeScript & Next.js production build
npx tsc --noEmit
npm run build
```

---

## Docker & Cloud Deployment

A root [`Dockerfile`](Dockerfile) builds the Python backend with `espeak-ng`, Git LFS weights, Kokoro, and Whisper pre-warmed:

```bash
docker build -t unpause-backend .
docker run --rm -p 8765:8765 \
  -e GEMINI_API_KEY=your_key_here \
  -e UNPAUSE_INTERNAL_TOKEN=your_shared_secret \
  unpause-backend
```

For public hosting:
1. **Python Backend (`Dockerfile`):** Deploy to a persistent container host with **2 GB+ RAM** (Railway, Fly.io, Render, or a VPS). Set `GEMINI_API_KEY`, `UNPAUSE_INTERNAL_TOKEN`, and `UNPAUSE_CORS_ORIGINS`.
2. **Next.js Frontend (Vercel / Node host):** Set `VIDEO_BRIDGE_URL`, `VIDEO_BRIDGE_TOKEN` (matching `UNPAUSE_INTERNAL_TOKEN`), and your `NEXT_PUBLIC_SUPABASE_*` variables.

---

## Privacy & Non-Screening Commitment

- Raw microphone audio and camera video are processed live in memory / in browser and are **never recorded or saved**.
- When AI coaching is enabled, only text transcripts and summary delivery metrics are sent to the Gemini API — never raw audio or video.
- Saved debriefs in Supabase are isolated per user with Row-Level Security (`auth.uid() = user_id`), and users can delete individual sessions or all history at any time.
- Unpause is strictly a **self-practice tool for candidates** — it is not built or licensed for screening, ranking, or evaluating other people.

---

## Credits & Third-Party Attributions

Unpause relies on open-source software, open-weight models, and research datasets. Full license details and citations are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):

- **Speech & VAD:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT), [OpenAI Whisper](https://github.com/openai/whisper) (MIT), [Silero VAD](https://github.com/snakers4/silero-vad) (MIT), [webrtcvad](https://github.com/wiseman/py-webrtcvad) (BSD-3-Clause)
- **Interviewer Voice (TTS):** [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0), [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) (MIT), [eSpeak NG](https://github.com/espeak-ng/espeak-ng) (GPL-3.0)
- **Vision & Framing Check:** [Google MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Apache-2.0), **DeepFashion2** (Ge et al., CVPR 2019 — non-commercial research use only), [`dumbtintin/yolov8n-deepfashion2`](https://huggingface.co/dumbtintin/yolov8n-deepfashion2), and [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0 fallback)
- **AI, Web & Infra:** Google Gemini API, Next.js, React, FastAPI, Uvicorn, OpenCV, ONNX Runtime, Supabase, and Google Fonts (**Inter** & **Instrument Serif**, SIL OFL 1.1)
- **Hackathon:** Originally built for the **YTL AI Lab Hackathon**.

---

## License

[PolyForm Noncommercial License 1.0.0](LICENSE) — free for personal and non-commercial use only.
