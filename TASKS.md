# Unpause — Project Roadmap & Unfinished Tasks

> **For Teammates & AI Coding Agents:**  
> This is the single source of truth for what is **unfinished**, what is **mocked**, and what needs improvement before public launch.  
> Read this file before planning new features so you know the current architecture, priorities, and module boundaries.

## How to Use This File
- **Status markers:**
  - `[ ]` **Todo** — not implemented yet (or currently mocked/placeholder)
  - `[/]` **In progress** — actively being worked on
  - `[x]` **Done** — implemented and verified in prototype (`feat/web-video-integration`)
- **Module boundaries (do not break teammates' modules unintentionally):**
  - Core engine folders: `audio/`, `video/`, `ai/`, `stt/` (keep their contracts intact; any cross-module edits should be coordinated).
  - Web integration & backend: `video_bridge/`, `app/`, `components/`, `lib/`.
  - Never commit `.env`, `video_bridge/.env`, `video_bridge/.cache/`, or `outputs/`.

---

## Current Prototype Snapshot

| Area | Current State | Launch Gap |
|---|---|---|
| Practice Room (`/practice`) | Working end-to-end (browser mic + cam + Kokoro TTS + Gemini Q&A) | History lives only in browser `localStorage` |
| Auth (`/login`, `/signup`) | UI-only forms (redirect without verification) | No real auth, password hashing, cookies, or Google OAuth |
| Dashboard & History (`/dashboard`, `/history`) | Initial UI shells built (backed by browser `localStorage`) | Needs real DB persistence, auth gating, progress charts & saved resumes |
| Database | None (`localStorage` + per-tab memory in `video_bridge`) | Needs managed PostgreSQL + persistent storage |
| Python Backend (`video_bridge/`) | FastAPI + Uvicorn + per-tab `X-Session-Id` + `Dockerfile` | Needs auth guard, rate limits, cloud deployment |
| Audio / STT | Browser 192 ms PCM + `base.en` + domain prompt | Jargon glossary, `small.en`/cloud STT option, speaker echo tuning |
| Video Feedback | End-session review + per-turn eye contact % | Gaze direction & facial tension missing per-turn / mid-answer |
| Website Pages & `README.md` | Draft hackathon marketing copy + outdated root `README.md` | Must update claims, fix dead links, clean template leftovers |

---

## P0 — Launch Blockers (Must Complete Before Public Release)

### 1. Database Choice & Persistent Storage
- **Recommended stack:** **PostgreSQL** (managed via **Supabase** or **Neon**) paired with **Prisma** or **Drizzle ORM** in Next.js (keeps type safety with TypeScript and offers built-in connection pooling for Vercel serverless functions).
  - *Why PostgreSQL:* Relational data (users → sessions → turns → debriefs + JSONB metrics/timelines), easy migration, zero vendor lock-in, works seamlessly with Auth.js / Supabase Auth.
  - *Avoid for production:* SQLite on serverless/ephemeral containers (loses data on redeploy).
- [ ] **Provision managed PostgreSQL database** (Supabase or Neon) and configure `DATABASE_URL` in `.env.example` & deployment settings.
- [ ] **Design & run core schema migrations:**
  - `users` (`id`, `name`, `email`, `password_hash`, `image`, `created_at`)
  - `oauth_accounts` (`provider`, `provider_account_id`, `user_id`)
  - `resumes` (`id`, `user_id`, `filename`, `extracted_text`, `target_role`, `updated_at`)
  - `interview_sessions` (`id`, `user_id`, `role`, `mode`, `voice_id`, `duration_ms`, `created_at`)
  - `interview_turns` (`id`, `session_id`, `turn_index`, `question`, `answer_text`, `followup_question`, `followup_answer`, `delivery_json`, `feedback_json`)
  - `debriefs` (`id`, `session_id`, `overall_impression`, `strengths_json`, `priorities_json`, `per_question_json`, `scores_json`, `video_review_json`, `diagnosis_json`, `transcript_text`)
- [ ] **Migrate Practice Room persistence off `localStorage`:** save finished sessions via Next.js API routes (`POST /api/sessions`, `GET /api/sessions`, `GET /api/sessions/[id]`, `DELETE /api/sessions/[id]`) while optionally keeping guest preview in `localStorage`.
- [ ] **Object storage (optional if keeping recordings/resumes):** decide whether uploaded resume PDFs stay text-only in Postgres or store files in Cloudflare R2 / S3 / Supabase Storage.

### 2. Real Authentication (Email/Password + Google OAuth)
Currently [app/login/page.tsx](app/login/page.tsx) and [app/signup/page.tsx](app/signup/page.tsx) are UI placeholders that redirect directly to `/dashboard` or `/thanks` without authentication (and `login/page.tsx` explicitly promises HttpOnly cookies & real privacy).
- [ ] **Install & configure Auth provider:** **Auth.js v5 (NextAuth)** with Prisma/Drizzle adapter (or **Supabase Auth** if choosing Supabase).
- [ ] **Implement real Email + Password auth:** `bcrypt` / `argon2` password hashing, validation, real login error messages, and signed `HttpOnly` session cookies.
- [ ] **Implement Google OAuth:** add `"Continue with Google"` button on `/login` and `/signup`, configure Google Cloud OAuth credentials (`GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`), and link accounts safely by verified email.
- [ ] **Add Email Verification & Password Reset flow:** update helper copy (`"No password reset email yet"` in `login/page.tsx` / `signup/page.tsx`) and send transactional reset/verification emails (Resend / Postmark).
- [ ] **Add Auth Middleware & User Isolation:** protect `/dashboard` (and gate or scope `/practice` history + `/api/sessions/*` + `X-User-Id` checks to the authenticated user).
- [ ] **Implement Account Settings & 1-Click Delete All Data:** honor the promise on `/login` and `/privacy` (*"one click deletes all of it"*) with real cascade deletion of user sessions, debriefs, resumes, and account.
- [ ] **Update navbar ([components/chrome.tsx](components/chrome.tsx)):** show user avatar/account menu + Log out when signed in instead of static Login / Sign up links.

### 3. Dashboard & Detailed Analytics (`/dashboard`)
Initial `/dashboard` ([app/(studio)/dashboard/page.tsx](app/(studio)/dashboard/page.tsx)) and `/history` ([app/(studio)/history/page.tsx](app/(studio)/history/page.tsx)) UI shells are now implemented on top of browser `localStorage`, but still need database persistence, auth protection, and deeper analytics.
- [x] **Create studio overview & history shells (`app/(studio)/dashboard/page.tsx`, `app/(studio)/history/page.tsx`):** quick-start cards, summary metrics, and local debrief review (`components/debrief-view.tsx`).
- [ ] **Connect Dashboard & History to PostgreSQL + Filters:** replace `localStorage` with server-backed sessions, plus search/filter by role, date, mode, and score.
- [ ] **Build Session Detail View (`app/dashboard/[id]/page.tsx`):**
  - Overall hiring-manager debrief (`overall_impression`, strengths, focus next time).
  - Audio breakdown (Fluency, Pace, Steadiness, Clarity scores + WPM, filler breakdown, pause stats).
  - Video presence breakdown (Eye contact %, Composure %, gaze-direction distribution, first-impression/outfit notes, clickable timeline moments).
  - Multimodal root-cause diagnosis (`diagnosis.json` from `ai/fusion.py`) mapped directly onto transcript timestamps.
  - Per-question Q&A cards with original answer, follow-up answer, feedback tags, and `"How a stronger answer sounds"` rewrites + highlighted filler-word transcript.
- [ ] **Add Progress Trends Over Time:** clean multi-session charts tracking WPM stability, filler rate reduction, eye contact %, and overall fluency/clarity across dates.
- [ ] **Saved Profiles / Resumes Manager:** let users save/reuse target roles and uploaded resume text on `/dashboard` without re-uploading every session.
- [ ] **Export & Delete Controls:** export debrief as Markdown/PDF and delete individual sessions cleanly.

### 4. Production Backend & Cloud Deployment
`video_bridge/` now runs FastAPI + Uvicorn with per-tab `X-Session-Id` isolation and a root `Dockerfile`, but needs hardening for real public traffic.
- [ ] **Host Next.js frontend (Vercel)** with `VIDEO_BRIDGE_URL`, `AUTH_SECRET`, `DATABASE_URL`, and OAuth env vars configured.
- [ ] **Host Python backend (`Dockerfile`) on a 2 GB+ RAM persistent container host** (Railway, Fly.io, Render, or VPS) with `GEMINI_API_KEY` and strict `UNPAUSE_CORS_ORIGINS`.
- [ ] **Authenticate Next.js → Python Backend requests:** require a shared secret header (`X-Internal-Token` checked by `video_bridge/server.py`) so random users on the internet cannot hit the Python container directly to burn Gemini/CPU quota.
- [ ] **Add Rate Limiting & Payload Caps:** per-IP / per-user limits on `/tts`, `/interview/plan`, `/interview/turn-finish`, `/frame`, `/audio/chunk`, plus max request body sizes and max concurrent Whisper/MediaPipe jobs.
- [ ] **Pre-warm models inside Docker image:** ensure both Kokoro (`kokoro-v1.0.fp16.onnx` + `voices-v1.0.bin`), all 4 voice presets' premade cues, and Whisper `base.en` are baked in during image build so container cold starts take seconds instead of downloading at runtime.
- [ ] **Fix stale session file cleanup:** delete per-session temp directories in `outputs/sessions/<id>/` automatically after `end_session()` returns JSON or on TTL eviction so container disk does not fill up.
- [ ] **Add `/health` readiness check & monitoring:** expose model readiness (`tts_ready`, `whisper_ready`, `mediapipe_ready`, memory/session count) for container health probes.

---

## P1 — Core Experience & AI Quality Improvements

### 5. Audio & Speech Recognition Improvements
- [ ] **Add Custom Domain Vocabulary / Glossary Input (high impact):** allow users or auto-extracted resumes to explicitly hint unusual terms (e.g., `H-bridge`, `STM32`, `Kubernetes`, company/product names) into Whisper `initial_prompt` + optional post-STT regex normalization.
- [ ] **Upgrade STT Tier Option (`small.en` / cloud Whisper API):** add env config / production tier using `small.en` (on GPU/larger CPU) or Whisper API fallback for much higher accuracy on accents and dense engineering jargon.
- [ ] **Refine Turn-End STT Flush (eliminate synthetic silence side-effects):** instead of pushing 2.2 s of synthetic `0x00` bytes in `AudioSessionRunner.wait_for_stt_flush`, expose/trigger a clean thread-safe `stt.flush()` boundary per turn so pauses and acoustic tail metrics are 100% immune to synthetic padding.
- [ ] **Tune Open-Speaker Echo Gate & Calibration:** verify real-world browser echo cancellation when users don't wear headphones while Kokoro speaks at faster cue cadence (`hop_ms=1200`).
- [ ] **Cross-browser Audio Testing:** test `BrowserMicStreamer` and `UnifiedSpeechPlayer.unlock()` on **Safari macOS, iOS Safari, Firefox, and Android Chrome** (especially `AudioContext` sample rate handling and mobile autoplay rules).

### 6. Video & Multimodal Feedback Improvements
- [ ] **Include Richer Video Signals Per Turn:** currently `_video_turn_slice()` in `video_bridge/server.py` only passes `eye_contact_pct` to `evaluate_answer_fast()`. Also pass dominant gaze direction (e.g., `looking down` vs `looking side`), warm/tense expression percentages, and stress spikes for that turn window so spoken feedback reacts to camera habits too.
- [ ] **Optional Pre-Made Spoken Video Cue Mid-Answer:** add a subtle pre-cached cue (e.g., `"Bring your eyes back to the camera."`) when sustained look-away exceeds ~2.5 s (strict cooldown so it never nags).
- [ ] **Surface `ai/fusion` (`diagnosis.json`) in the UI:** `server.py` already runs `ai.main.run_pipeline` at session end and returns `diagnosis`, but `app/practice/page.tsx` does not display those multimodal root-cause clusters yet. Render them clearly in `/practice` Review and `/dashboard/[id]`.
- [ ] **Better Pre-Session Framing & Lighting Guidance:** surface actionable lighting/torso/camera-angle feedback in the pre-flight card before starting an interview.

### 7. Voice, Interview Flow & UX Polish
- [ ] **Pre-warm all 4 Kokoro Voices (`claire`, `michael`, `emma`, `george`):** cache all 9 static lines × 4 voices (~36 tiny WAVs) at build/startup so switching voices in Settings is zero-latency for every preset.
- [ ] **Voice Speed Control in Settings:** add a simple `0.9× / 1.0× / 1.1×` speaking pace selector alongside voice selection.
- [ ] **Interview Customization:** let users pick question count (3 / 5), interview style (Behavioral, System Design / Technical, Thesis Defense, Pitch Q&A), and difficulty/strictness of follow-ups.
- [ ] **Smart Follow-up Transition:** avoid speaking a canned transition when `turnFeedback.no_speech` is true; add keyboard shortcuts (e.g., Space/Enter to finish answering or advance).

### 8. Website Information, Copy & `README.md` Sync
Several pages and docs still reflect early hackathon templates and contradict how the product now works:
- [ ] **Rewrite Root [README.md](README.md):**
  - Current README still says *"Setup instructions will be finalised during the hackathon"*, tells users `cd app` (Next.js now lives at repo root!), omits Git LFS (`git lfs pull`), `video_bridge/`, browser audio streaming, Kokoro TTS, and Docker deployment.
  - Consolidate clear repo architecture (`audio/`, `video/`, `ai/`, `stt/`, `video_bridge/`, `app/`), local setup, and deployment docs.
- [ ] **Audit Guest vs Signed-In Navigation Links Across Website:**
  - Once real auth exists, route guest CTAs in [app/page.tsx](app/page.tsx), [app/login/page.tsx](app/login/page.tsx), and [app/pricing/page.tsx](app/pricing/page.tsx) cleanly between `/practice` and authenticated `/dashboard`.
- [ ] **Update Pricing Page ([app/pricing/page.tsx](app/pricing/page.tsx)):** currently claims *"Free in full, forever during the hackathon"*. Decide final public tiers (e.g., Free local/limited tier vs Pro hosted tier or open-source framing) and update copy cleanly.
- [ ] **Update Privacy Page ([app/privacy/page.tsx](app/privacy/page.tsx)):** accurately document what runs locally vs what leaves to cloud APIs (Gemini LLM, hosted backend if deployed, Google OAuth data, deletion policy, no raw video/audio stored permanently if ephemeral).
- [ ] **Update How It Works ([app/how-it-works/page.tsx](app/how-it-works/page.tsx)) & About ([app/about/page.tsx](app/about/page.tsx)):** align copy with the 1-on-1 adaptive interviewer experience (tailored questions, real-time spoken feedback, follow-ups, hiring-manager debrief with rewrites).
- [ ] **Audit & Clean Unused Nested Template Files:** verify whether leftover `app/src/app/` and `app/package.json` (Next.js route shows `○ /src/app` in `next build`!) should be removed to keep the codebase clean.

---

## P2 — Testing, CI/CD & Observability

- [ ] **GitHub Actions CI Workflow:** run `npm run build`, Next.js lint/typecheck, `py_compile`, `python -m unittest audio.eval.test_features audio.eval.test_analyzer_feedback`, and FastAPI `TestClient` integration tests on every PR.
- [ ] **Playwright End-to-End Smoke Tests:** verify landing → login/auth → `/practice` UI → `/dashboard` debrief rendering without hydration or console errors.
- [ ] **Error Tracking & Metrics:** add Sentry (frontend + FastAPI) and structured request latency / LLM cost telemetry (never logging user audio/transcript PII).
- [ ] **Docker Build Verification in CI:** periodically build `Dockerfile` in CI to catch missing Linux native libs (`espeak-ng`, OpenCV/MediaPipe shared libs).

---

## Already Completed in Current Prototype (`feat/web-video-integration`)

- [x] Isolated `video_bridge/` FastAPI + Uvicorn backend plus repetition-burst interruption support & unit tests in `audio/`.
- [x] Studio layout (`app/(studio)/layout.tsx`), `/dashboard`, and `/history` UI shells with shared debrief viewer (`components/debrief-view.tsx`).
- [x] Multi-session isolation (`X-Session-Id` + 30-min idle TTL) sharing singleton MediaPipe, DeepFashion2, Whisper, and Kokoro models.
- [x] Browser mic streaming (`BrowserAudioSource`, 192 ms anti-aliased 16 kHz PCM) & Next.js `/api/video-coach/[action]` proxy compatible with Next.js 16.5 `cacheComponents`.
- [x] Unified browser-played Kokoro-ONNX (`kokoro-v1.0.fp16.onnx`) TTS with curated Settings presets (`Claire · Warm` default) + disk-cached premade cues + gesture-unlocked `<audio>` playback + browser fallback.
- [x] Upgraded STT (`base.en` + dynamic domain prompt + phonetic-slip tolerance in Gemini prompts).
- [x] Mid-answer spoken cues ON by default with `Natural pause` / `Immediate interrupt` toggle + spoken post-answer interviewer feedback & follow-ups.
- [x] Calibrated 3D gaze + personal-relative facial expression tracking (`CalibratedSignalTracker`) + plain-English post-session video review + browser `localStorage` debrief history.
- [x] Teammate & container setup docs (`video_bridge/README.md`, `Dockerfile`, `.dockerignore`, `video_bridge/requirements-bridge.txt`).
