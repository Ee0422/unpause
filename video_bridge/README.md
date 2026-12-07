# Unpause Backend (`video_bridge`)

Isolated FastAPI backend powering live browser microphone audio, speech recognition, camera presence, interview evaluation, and unified Kokoro-ONNX TTS without modifying `audio/`, `video/`, `ai/`, or `stt/`.

## Local Team Testing (Windows / macOS / Linux)

**Prerequisites:** Node.js 18+, Python 3.10–3.13, and Git LFS (`git lfs install`).

1. **Pull `main` and download camera models (Git LFS):**

```powershell
git fetch origin
git checkout main
git pull origin main
git lfs pull
```

2. **One-time dependency install:**

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\pip.exe install -r video_bridge\requirements-bridge.txt
  npm install
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r video_bridge/requirements-bridge.txt
  npm install
  ```

3. **Optional API key (for adaptive follow-up questions & tailored debriefs):**

Create `video_bridge/.env` (gitignored — never commit it):

```env
GEMINI_API_KEY=your_key_here
```

*(If omitted, the Practice Room still works offline using built-in local evaluation and fallback questions.)*

4. **Run in two terminals:**

- **Terminal 1 (Python backend):**
  - Windows: `.\scripts\start-video-bridge.ps1`
  - macOS / Linux: `.venv/bin/python video_bridge/server.py`
  *(First startup caches quantized Kokoro voice weights in `video_bridge/.cache/` and Whisper `base.en` locally outside Git. Browser voice acts as instant fallback while models finish warming up.)*
- **Terminal 2 (Web app):**
  ```powershell
  npm run dev
  ```
- Open `http://localhost:3000/practice` and allow microphone + camera permissions.

---

## Alternative: Run Backend via Docker

```bash
docker build -t unpause-backend .
docker run --rm -p 8765:8765 -e GEMINI_API_KEY=your_key_here unpause-backend
```

Then run `npm run dev` (or point `VIDEO_BRIDGE_URL` to your container URL) and open `/practice`.

## Public Deployment

1. **Python Backend Container (`Dockerfile` at repo root):**
   - Deploy to a persistent container host with **2 GB+ RAM** (Railway, Fly.io, Render, or a VPS).
   - Set environment variable `GEMINI_API_KEY`, `UNPAUSE_INTERNAL_TOKEN` (shared secret checked on every non-`/health` request), and `UNPAUSE_CORS_ORIGINS=https://your-vercel-domain.vercel.app`.
   - Optional rate-limit tuning env vars: `UNPAUSE_MAX_FRAME_REQ_PER_MIN` (default `600`), `UNPAUSE_MAX_AUDIO_REQ_PER_MIN` (default `900`), `UNPAUSE_MAX_LLM_REQ_PER_MIN` (default `40`), `UNPAUSE_MAX_TTS_REQ_PER_MIN` (default `90`).
2. **Next.js Frontend (Vercel / Node host):**
   - Set `VIDEO_BRIDGE_URL=https://your-python-backend-url` and `VIDEO_BRIDGE_TOKEN` (matching `UNPAUSE_INTERNAL_TOKEN`) so `/api/video-coach/*` proxies securely with `X-User-Id` attribution.
