# Unpause

**Turn every pause into progress.**

Unpause is a real-time training coach for high-pressure Q&A such as job interviews, thesis defenses and pitch Q&A. While you speak, it listens for the signals a transcript loses: long pauses, a voice that fades, sudden rushing, filler words and, optionally, facial expression. It then works out **why** you stumbled and helps you fix it on the spot.

> Built for the **YTL AI Lab Hackathon** (online).

---

## The problem

Existing AI interview tools act like mock exams. They run a full 30-minute simulation and then hand you a long report full of numbers (words per minute, filler count) that few people read. Three things go wrong:

- **A mock exam isn't training.** Dropping someone into a long, high-pressure simulation makes them more flustered. Real improvement comes from short, targeted practice.
- **Generic questions.** Static question banks don't match what real interviewers ask, and users don't know what to ask themselves.
- **Report fatigue.** Raw metrics and long write-ups leave the user to work out "so what do I change?"

## Our approach: Detect → Analyze → Feedback

| Step | What it does | Where it runs |
|---|---|---|
| **1. Detect** | Captures acoustic (and optional visual) anomalies every few milliseconds, measured against **your own baseline** | Locally, with no AI calls and no cost |
| **2. Analyze** *(the core)* | Fuses signals with the transcript and context to find the **root cause**: a knowledge gap, a broken story transition, or just nerves | LLM, called **only when an anomaly is detected** |
| **3. Feedback** | Tells you right after the sentence what happened and why, with a short nudge or a follow-up question. You can rewind about 20 seconds and answer again | UI |

### Key ideas

- **Personal baseline.** The first ~20 seconds is a natural warm-up question. During it Unpause silently learns your normal pace, volume and pause length, then keeps refining that baseline over time (a rolling average). All judgements are relative to *you*, so natural speaking speed, accent and microphone don't cause false alarms.
- **No single signal decides.** A topic is flagged only when an acoustic anomaly **and** weak content appear together. A targeted follow-up question then verifies it: answer it well and the flag is cleared ("nervous, but you know it").
- **Dual-speed real time.** Anomaly markers appear on the timeline instantly. The diagnosis arrives 1–2 seconds after you finish a sentence, so it never interrupts your thinking.
- **Cost-aware.** Detection is free and local. The LLM receives only short transcript snippets plus a small anomaly summary, never raw audio. An anti-nag counter makes sure a single stumble doesn't trigger a popup.
- **Adapts automatically.** Paste your résumé or topic (optional) and start talking. Unpause infers whether this is a technical deep-dive, business questioning or storytelling practice. No setup forms.
- **Questions that grow from your answers.** Follow-ups target the exact words where you hesitated, so the toughest and most relevant questions come from your own experience.

## Signals

| Signal | Source | What it may indicate |
|---|---|---|
| Long / dense pauses | Audio (VAD) | Lost train of thought, knowledge gap |
| Volume drop at end of sentence | Audio (RMS energy) | Low confidence |
| Sudden speed-up | Audio (word timestamps) | Trying to rush past a weak point |
| Filler words | Speech-to-text | Hesitation |
| Pitch shift *(optional, relative only)* | Audio | Uncertainty, rising intonation |
| Facial expression, gaze, head pose *(optional)* | Video (OpenCV + MediaPipe) | Stress, looking away, discomfort |

## Modes

The modules are independent. Unpause uses whatever input is available:

- **Audio-only mode.** Microphone or audio file. Works for daily practice: presentations, calls, voice notes.
- **Audio + Video mode.** Adds the facial-expression module as extra evidence. When voice and face change together on the same topic, confidence goes up.

If the video module is unavailable, the system still runs fully in audio-only mode.

## Architecture

```
mic / video ──┬─> audio/   (DSP: pause, RMS, rate, baseline)   ──> audio_features.json ─┐
              ├─> stt/     (speech-to-text, word timestamps)   ──> transcript.json ─────┤
              └─> video/   (OpenCV facial expression, optional) ──> video_features.json ─┤
                                                                                          v
                                       ai/  (fusion + root-cause analysis + follow-up) ──> diagnosis.json
                                                                                          v
                                       app/ (live timeline, feedback, rewind)
```

Each module reads its input and writes **one JSON file**. Modules never import each other.

### Shared data format

Every feature file is a list of time-stamped events (milliseconds from session start):

```json
[
  { "t_ms": 12400, "type": "long_pause",  "value": 1240 },
  { "t_ms": 13000, "type": "volume_drop", "value": -1.9 },
  { "t_ms": 13200, "type": "look_away",   "value": 1.8, "source": "video" }
]
```

The analysis layer outputs ready-to-display feedback:

```json
{
  "trigger_text": "we used that... cache sync mechanism",
  "detected_signals": ["long_pause_1.1s", "rms_drop"],
  "root_cause": "story_transition_gap",
  "diagnosis": "Transition gap (not a knowledge gap)",
  "should_interrupt_now": true,
  "feedback": {
    "nudge": "Say the conclusion first, then explain how it syncs.",
    "follow_up_question": "Which step of the sync was hardest to handle?"
  }
}
```

## Repository structure

```
audio/    acoustic feature extraction and baseline
stt/      speech-to-text with word-level timestamps
video/    facial expression analysis (OpenCV), optional
ai/       fusion, root-cause analysis, follow-up generation
app/      user interface (Next.js)
sample/   links to test recordings (large files live in shared Drive, not Git)
```

## Getting started

> Setup instructions will be finalised during the hackathon.

```bash
git clone https://github.com/Ee0422/unpause.git
cd unpause
pip install -r requirements.txt
cp .env.example .env    # add your API keys here; never commit .env

# Frontend (Next.js)
cd app
npm install
npm run dev
```

## Team workflow

- Use **GitHub Desktop**: *Fetch* before you start, then *Commit* and *Push* when done.
- **Only edit your own folder.** This keeps merge conflicts close to zero.
- If you change your JSON output format, tell the team first.
- Never commit API keys or large video files.

## Privacy

Detection runs locally. Raw audio and video are not sent to the LLM, only short transcript snippets and numeric anomaly summaries. Unpause is a **self-practice tool for candidates**. It is not designed or intended for screening or evaluating other people.

## Roadmap

- Pitch-based analysis tuned per speaker
- Progress tracking across sessions
- More scenarios: presentations, sales pitches, language speaking exams

## License

[PolyForm Noncommercial 1.0.0](LICENSE) — non-commercial use only.
