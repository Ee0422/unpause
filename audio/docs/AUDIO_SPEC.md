# Unpause Audio Module Quantitative Specification (`audio/`)

**Status:** Draft for approval (`feat/audio-pipeline`)  
**Scope:** Real-time English-only 3-stage local audio coaching engine (`audio/` only)  
**Target Hardware:** Local Windows laptop (CPU-only worst case, Python 3.10+)

---

## 1. Scope & Non-Goals

### In Scope
1. **Stage 1 — Real-Time Data Collection** (`audio/capture/`, `audio/features/`):
   - Live microphone capture (and deterministic `.wav` file replay) at `16,000 Hz`, mono, `16-bit` signed PCM (`pcm_s16le`).
   - Local zero-cost DSP: Voice Activity Detection (VAD), RMS loudness (`dBFS`), pause timing (`ms`), and within-window relative vocal pitch (`semitones`, normalized against the current rolling window median F0—never raw Hz).
   - Local English-only chunked Speech-to-Text (`faster-whisper`, `language="en"`) configured to preserve fillers and repetitions, paired with a contextual `"so"` filter and exact word-repetition detector.
2. **Stage 2 — Real-Time Data Analysis** (`audio/analyzer/`):
   - Time-aligns acoustic telemetry and transcript tokens over an `8,000 ms` (`8.0 s`) rolling window evaluated every `2,000 ms` (`2.0 s`) on CPU (`1,000 ms` when CUDA Tier is active), supplemented by a `250 ms` Fast-Path DSP check for immediate pause and steadiness alerts.
   - Evaluates **4 objective, research-backed English dimensions** (`pace`, `fluency`, `steadiness`, `clarity`) and computes a display-only `0–100` `SessionScore`.
3. **Stage 3 — Real-Time Data Feedback** (`audio/feedback/`):
   - Applies anti-nag persistence, per-dimension cooldowns, global cooldowns, and priority arbitration so spoken coaching triggers **only** on sustained or repeated drops below objective standards.
   - Waits for a natural phrase gap (`>= 350 ms` VAD silence) before speaking, plays audio non-blockingly on a dedicated worker thread, and enforces half-duplex mic gating during TTS playback plus a `400 ms` acoustic tail guard.
   - Emits compatible event records for `outputs/audio_features.json` (`{t_ms, type, value, source: "audio"}`) without modifying any folder outside `audio/`.

### Explicit Non-Goals
- **No warm-up phase or personal-baseline calibration:** No 20 s calibration flow, no baseline EMA/Z-score storage, and no `warmup_ms` gating inside `audio/`. All thresholds are objective English standards (with F0 normalized within the active 10 s rolling window so male and female voices share identical semitone steadiness thresholds).
- **No non-English languages:** Hard-pinned to English (`language="en"`).
- **No edits outside `audio/`:** `stt/`, `ai/`, `video/`, `app/`, and root config files remain untouched.
- **No cloud LLM calls in Content Clarity:** Clarity analysis is 100% local and deterministic (`< 50 ms`, `$0` API cost).

---

## 2. Unidirectional Architecture Layout (`audio/`)

All dependencies flow strictly downward in a directed acyclic graph (DAG):

```text
audio/schemas.py  (leaf typed contracts; zero sibling imports)
       ▲
       ├── audio/capture/     (Stage 1A: sounddevice mic stream, .wav replay, half-duplex gate)
       ├── audio/features/    (Stage 1A+1B: VAD, RMS dBFS, F0 semitones, chunked faster-whisper, disfluency filter)
       ├── audio/analyzer/    (Stage 2: 10.0 s rolling window alignment, 4 objective evaluators, SessionScore)
       ├── audio/feedback/    (Stage 3: anti-nag state machine, gap gate, swappable TTS backend, JSON exporter)
       └── audio/eval/        (Offline .wav harness: fixtures/manifest.template.json + run_eval.py)
               ▲
               └── audio/main.py  (thin composition root wiring capture -> features -> analyzer -> feedback)
```

| Package / File | Responsibility | Allowed `audio.*` Imports |
|---|---|---|
| `audio/docs/AUDIO_SPEC.md` | Authoritative quantitative spec, formulas, gates, and contracts | N/A |
| `audio/schemas.py` | Immutable stdlib dataclass contracts with unit-suffixed fields & validation | None (stdlib only) |
| `audio/capture/` | 16 kHz mono PCM frame producer (`sounddevice` live + `.wav` replay) and half-duplex TTS gate | `audio.schemas` |
| `audio/features/` | Pure-NumPy / `silero-vad` ONNX, RMS dBFS, within-window F0 semitones, `faster-whisper` (`tiny.en`), filler & contextual `"so"` detection | `audio.schemas`, `audio.capture` |
| `audio/analyzer/` | `10,000 ms` ring buffer alignment, 4 objective English evaluators, display-only `SessionScore` | `audio.schemas` |
| `audio/feedback/` | Anti-nag persistence + cooldown state machine, `>= 350 ms` gap gate, swappable offline `TTSBackend`, `outputs/audio_features.json` writer | `audio.schemas` |
| `audio/eval/` | Deterministic 16 kHz `.wav` test suite (`fixtures/manifest.template.json`, `run_eval.py`) | `audio.schemas`, `audio.capture`, `audio.features`, `audio.analyzer`, `audio.feedback` |
| `audio/main.py` | Thin CLI entrypoint wiring the 3-stage pipeline | `audio.*` |

---

## 3. Audio Format, Windowing, Stride & Latency Budget

### 3.1 Input Stream Standard
- **Sample Rate:** `16,000 Hz`
- **Channels:** `1` (mono)
- **Sample Format:** `int16` (`pcm_s16le`, `2 bytes/sample`), normalized to `float32` in `[-1.0, 1.0]` for DSP (`sample_f32 = sample_i16 / 32768.0`).
- **Capture Frame Size:** `32 ms` (`512` samples = `1,024` bytes), matching `silero-vad` native 16 kHz frame size.

### 3.2 Per-Stage Windowing & CPU Latency Budget

| Stage | Sub-Component | Window / Frame | Hop / Stride | Compute Budget (CPU) | End-to-End Target |
|---|---|---|---|---|---|
| **1A: Acoustic DSP** | VAD (`silero-vad` ONNX or pure-NumPy energy+ZCR fallback; never source-compiled `webrtcvad`) | `32 ms` (`512` samples) | `32 ms` | `< 5 ms` / frame | **Telemetry `< 500 ms`** |
| **1A: Acoustic DSP** | RMS Loudness (`dBFS`) | `32 ms` frame (`8,000 ms` rolling stats) | `32 ms` frame / `250 ms` fast-path DSP tick | `< 2 ms` / frame | `< 500 ms` |
| **1A: Acoustic DSP** | Pitch F0 (`semitones`) | `64 ms` (`1,024` samples), `[75, 400] Hz`, periodicity `>= 0.75`, 3-frame median filter | `32 ms` / `250 ms` fast-path DSP tick | `< 10 ms` / frame | `< 500 ms` |
| **1B: English STT** | `faster-whisper` (`tiny.en` `int8` CPU default; optional `small.en` `float16` CUDA) | Up to `4,000 ms` active speech + `1,500 ms` left context overlap | `2,000 ms` CPU (`1,000 ms` CUDA) | `<= 800 ms` / hop (**RTF < 0.50**) | `<= 2,800 ms` post-speech |
| **1B: Disfluency** | Hesitation prompt + contextual `"so"` + repetition detector + loop guard | `8,000 ms` stitched word buffer | `2,000 ms` CPU (`1,000 ms` CUDA) | `< 5 ms` | Included in Stage 2 |
| **2: Analysis** | Rolling 4-dimension evaluator + `SessionScore` | `8,000 ms` (`8.0 s`) rolling window | `2,000 ms` STT hop + `250 ms` DSP tick | **`< 50 ms`** | `< 50 ms` after STT |
| **3: Feedback** | Anti-nag + rotation + natural-gap gate + offline TTS (persistent SAPI5 / Piper) | 1-slot pending cue (`8,000 ms` max TTL) | Checked every `32 ms` VAD frame | `< 50 ms` warm SAPI5 dispatch | Speaks on gap (micro-gap `150 ms` / `4 s` override for `pace_too_fast`) |

### 3.3 `faster-whisper` Hardware Tiering, Streaming & Loop Guard
To counter Whisper's default removal of disfluencies, silence hallucinations, and repetition loops:
1. **CPU-First Hardware Tiering (`--device {auto,cpu,cuda}`, default `auto`):**
   - **Universal CPU Tier (default & fallback):** `WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=min(8, physical_cores))`, `hop_ms=2000`. All acceptance gates (6/6 Alert Matrix, TTFA ceilings, Cue Diversity, 0/0 FP, and `RTF < 0.50`) MUST pass on `--device cpu`.
   - **Optional CUDA Tier (auto-enabled only if CUDA + `cublas64_12.dll` pass a 1 s smoke check):** `WhisperModel("small.en", device="cuda", compute_type="float16")`, `hop_ms=1000`. If CUDA/cuBLAS is unavailable or fails the smoke check, logs one concise warning and falls back cleanly to the Universal CPU Tier.
2. **Decoding Flags:**
   - `language="en"`, `beam_size=1`, `word_timestamps=True`, `temperature=0.0`
   - `condition_on_previous_text=False`, `repetition_penalty=1.02`, `no_repeat_ngram_size=3` for `small.en`+ (`0` for `tiny.en`, avoiding forced alternate outro hallucinations), plus a universal post-decode consecutive-identical-token cap (`< 3` identical consecutive tokens, preserving 2-word stutters like `"the the"` while eliminating `"um, um, um..."` loops)
   - `vad_filter=False` (upstream Stage 1A VAD gates silence so short vocalized fillers like `"um"` / `"uh"` are never clipped inside Whisper, while pure-silence hops bypass Whisper completely)
   - `no_speech_threshold=0.75`, `log_prob_threshold=-1.5`, `compression_ratio_threshold=2.4`
3. **Minimal Hesitation `initial_prompt`:**
   ```text
   Um, uh, er, ah, hmm.
   ```
4. **Silence Skip Guarantee:** If Stage 1A VAD records `0` voiced frames in the new hop, Stage 1B does **not** invoke Whisper—emitting an empty hop (`0` hallucinated words, `0 ms` Whisper CPU). Also re-anchors slice timestamps whenever echo-gate TTS mute skips exceed `500 ms`.
5. **Overlap Stitching:** Each inference runs over up to `5,500 ms` (`4,000 ms` chunk + `1,500 ms` left overlap), clamping timestamps strictly inside `[slice_start_ms, slice_end_ms]` and resolving seam overlaps by keeping higher-probability tokens.

### 3.4 Minimum Active-Speech Gate for Scoring & Alerting
To avoid noisy ratios on nearly empty windows (e.g., session start `< 4 s` or long silence), Stage 2 sets `has_sufficient_speech = True` **only when all** hold:
- `ungated_window_ms >= 4,000` (where `effective_window_ms = min(window_ms, t_now_ms - first_speech_ms)` once speech begins, and `ungated_window_ms = effective_window_ms - gated_tts_ms` excludes frames muted by `HalfDuplexEchoGate` so TTS playback never artificially depresses WPM)
- `voiced_ratio >= 0.30` (fraction of `32 ms` frames with `is_speech == True` inside `effective_window_ms`)
- `word_count >= 5` (required for `pace`, `fluency` rate checks, and `clarity`)
- `voiced_frame_count >= 40` (`>= 1.28 s` of voiced speech inside the 10 s window, required for `steadiness` F0/RMS variance)

*(Note: Discrete `long_pause` detection tracks continuous mid-speech VAD silence independently once speech has started, even while `voiced_ratio` dips during a `>= 1,500 ms` pause.)*

---

## 4. Scoring Design: Per-Dimension Triggers vs. Composite `SessionScore`

**Rule:** Real-time TTS feedback **never** triggers off the `0–100` composite `SessionScore`.

Why this separation is mandatory:
1. **No masking across dimensions:** A speaker rushing at `205 WPM` with crisp pronunciation and steady volume could still score `~78/100` overall, hiding an actionable pace failure.
2. **Actionable 1-sentence coaching:** Spoken coaching must name a concrete physical adjustment (`"Slow down. Let each point land."`, `"Drop the fillers. Pause silently instead."`). A composite score drop cannot tell the speaker *what* to change mid-session.
3. **Research-grounded physical units:** Thresholds map directly to measurable English speech units (`WPM`, `fillers/min`, `pause ms`, `semitones`, `dB`), whereas `SessionScore` (`0–100`) is a weighted summary strictly for post-hop UI telemetry and session review:

$$\text{SessionScore}_{0..100} = 0.30 \cdot S_{\text{fluency}} + 0.25 \cdot S_{\text{pace}} + 0.25 \cdot S_{\text{steadiness}} + 0.20 \cdot S_{\text{clarity}}$$

---

## 5. Objective English Formulas & Thresholds (4 Dimensions)

### 5.1 Pace Control (`pace`)
*Research basis: Conversational & presentation English averages ~130–160 WPM; intelligibility and listener comprehension degrade above ~180–190 WPM or below ~100–110 WPM (Tauroza & Allison, 1990; Goldman-Eisler, 1968; Yuan et al., 2006).*

- **Metrics (over `ungated_window_s = max(ungated_window_ms / 1000.0, 1.0)`):**
  $$\text{wpm} = \frac{\text{word\_count}}{\text{ungated\_window\_s}} \times 60$$
  $$\text{articulation\_wpm} = \frac{\text{word\_count}}{\max(\text{voiced\_speech\_s}, 0.5)} \times 60$$
  where `voiced_speech_s` sums only non-pause speech intervals (excluding VAD silences `>= 250 ms`).
- **Bands:**
  - **Optimal:** `125.0 <= wpm <= 165.0` and `articulation_wpm <= 205.0`
  - **Acceptable (No Alert):** `105.0 <= wpm <= 185.0` (smoothed via `alpha = 0.70` EMA over `>= 3 s / >= 6` lexical non-filler words; sustained fast check requires `>= 5 s / >= 10 words`)
  - **Fail — Too Fast (`pace_too_fast`):** `pace_window_ms >= 5000` **AND** `pace_word_count >= 10` **AND** (`wpm > 185.0` **OR** (`wpm > 165.0` **AND** `articulation_wpm > 260.0`))
  - **Fail — Too Slow (`pace_too_slow`):** `wpm < 105.0` **AND** `longest_pause_ms < 1500` *(if a long pause caused the low WPM, Fluency owns the diagnosis rather than double-penalizing Pace)*
- **Display Sub-Score (`0–100`):**
  $$S_{\text{pace}} = \begin{cases} 100.0, & 125 \le \text{wpm} \le 165 \\ \max\left(0.0,\, 100.0 \cdot \frac{\text{wpm} - 75.0}{125.0 - 75.0}\right), & \text{wpm} < 125 \\ \max\left(0.0,\, 100.0 \cdot \frac{235.0 - \text{wpm}}{235.0 - 165.0}\right), & \text{wpm} > 165 \end{cases}$$

### 5.2 Fluency (`fluency`)
*Research basis: Spontaneous English disfluency averages ~2–6% of words (~4–8 fillers/min); speakers above ~10–12 fillers/min or ~6%+ disfluency ratio are perceived as noticeably hesitant; mid-utterance pauses >= 1.2–1.5 s indicate lexical retrieval or planning breakdown rather than syntactic breathing (~0.3–0.6 s) (Shriberg, 1994; Bortfeld et al., 2001; Goldman-Eisler, 1968; Zellner, 1994).*

- **Filler & Disfluency Lexicon:**
  - **Core vocalized fillers (always flagged):** `{"um", "uh", "umm", "uhh", "er", "erm", "ah", "hmm"}`
  - **Discourse fillers (always flagged):**
    - Bigrams (matched first so tokens are not double-counted): `("you", "know")`, `("i", "mean")`, `("sort", "of")`, `("kind", "of")`
    - Singles: `{"like", "basically", "actually", "literally"}`
  - **Contextual `"so"` Filter (`kind="contextual_so"`):**
    - **Ignore (Grammatical `"so"`):**
      1. Next token is in `{"that", "much", "many", "far", "long", "well", "good", "fast", "hard", "big", "small", "often", "soon", "bad", "high", "low"}` *(degree/purpose `"so that"`, `"so fast"`)*, **OR**
      2. Preceded by `{"or", "if", "do", "think", "hope", "guess", "suppose", "told", "said"}` *(e.g. `"or so"`, `"if so"`, `"think so"`)*, **OR**
      3. Followed by `{"on"}` when preceded by `"and"` (`"and so on"`).
    - **Flag (Hesitation `"so"`):** Does **not** match any grammatical rule above **AND** meets at least one prosodic/structural cue:
      1. Preceded by VAD/inter-word silence `>= 300 ms` or at utterance start, **OR**
      2. Followed by VAD/inter-word silence `>= 250 ms` or immediately adjacent to another filler (`"so, um"`).
  - **Word Repetitions (`kind="repetition"`):**
    - Consecutive identical normalized token (`norm(w[i]) == norm(w[i-1])`, gap `<= 1,500 ms`, excluding emphatic/lexicalized pairs `{"bye", "ha", "no", "very"}`), **OR**
    - Immediate consecutive bigram repeat (`(w[i-2], w[i-1]) == (w[i], w[i+1])`, gap `<= 1,500 ms`).
- **Pause Detection:**
  - Pre-speech silence before the first spoken word of the session (`_has_seen_speech == False`) is **never** counted as a pause or live stall.
  - **Unnatural pause:** continuous mid-speech VAD silence (`is_speech == False`) lasting `>= 1,200 ms` (exported to `outputs/audio_features.json` as `type="long_pause"`, `value=duration_ms`).
  - **Severe pause:** `>= 1,500 ms`.
  - **Severe stall:** `>= 3,000 ms`.
- **Metrics (over `10.0 s` window):**
  $$\text{fillers\_per\_min} = \frac{\text{filler\_count}}{\max(\text{effective\_window\_s}, 1.0)} \times 60, \qquad \text{filler\_ratio} = \frac{\text{filler\_count}}{\max(\text{word\_count}, 1)}$$
- **Fail Conditions (any triggers a failing Fluency hop):**
  1. **Filler Density (`fluency_filler_spike`):** `fillers_per_min >= 12.0` **AND** `filler_ratio >= 0.06`, **OR** `filler_count + repetition_count >= 3` in the `10.0 s` window.
  2. **Repetition (`fluency_repetition_burst`):** `repetition_count >= 2` in the `10.0 s` window.
  3. **Unnatural Pauses (`fluency_long_pause`):** `longest_pause_ms >= 1,500` **OR** `unnatural_pause_count >= 2` (`>= 1,200 ms` pauses in `10.0 s`). *(See Section 6.2 for discrete pause anti-nag gating.)*
- **Display Sub-Score (`0–100`):**
  $$S_{\text{fluency}} = \operatorname{clip}\!\left(100 - 400 \cdot \text{filler\_ratio} - 15 \cdot \text{repetition\_count} - 25 \cdot \max\!\left(0,\, \frac{\text{longest\_pause\_ms} - 1000}{1000}\right) - 10 \cdot \text{unnatural\_pause\_count},\; 0,\; 100\right)$$

### 5.3 Vocal Steadiness (`steadiness`)
*Research basis: Converting F0 to semitones relative to the speaker's local median normalizes out biological pitch differences between male (~85–155 Hz) and female (~165–255 Hz) voices. Healthy conversational English F0 standard deviation is ~1.5–4.0 semitones (up to ~5.5 st in expressive narration), whereas erratic vocal stress/cracking exceeds `5.8` semitones or `13.8` semitones p90–p10 span; sustained trailing loudness drops `>= 9.0 dB` over `>= 1.6 s` indicate vocal fade-out (Traunmüller & Eriksson, 1995; Hincks, 2005; Rosenberg & Hirschberg, 2009).*

- **Within-Window Pitch Normalization (No Warm-Up Required):**
  For all valid voiced frames (`is_speech == True`, `75.0 <= f_hz <= 400.0`, `periodicity >= 0.75`) inside the current `8.0 s` window, compute the rolling window median $f_{\text{med}} = \operatorname{median}(\{f_i\})$ and transform every voiced frame into relative semitones:
  $$\Delta s_i = 12 \cdot \log_2\!\left(\frac{f_i}{f_{\text{med}}}\right)$$
- **Metrics:**
  - `pitch_std_semitones`: standard deviation of $\{\Delta s_i\}$ across voiced frames in the `8.0 s` window.
  - `pitch_range_p90_p10_semitones`: $P_{90}(\Delta s) - P_{10}(\Delta s)$ in the `8.0 s` window.
  - `rms_dbfs`: per-frame loudness $20 \cdot \log_{10}(\max(\text{rms}, 10^{-6}))$, clipped to `[-120.0, 0.0]`.
  - `rms_mean_dbfs`: mean across voiced frames in the `8.0 s` window; `rms_std_dbfs`: std dev of 16-frame (`~512 ms`) smoothed voiced RMS blocks so brief consonant-vs-vowel contrast does not inflate steadiness variance.
  - `rms_drop_db`: maximum sustained drop $\max_j \left(\operatorname{median}(\text{rms\_dbfs}_{\text{win}}) - \operatorname{mean}(\text{voiced\_rms}_{j..j+49})\right)$ comparing the rolling median voiced level against any contiguous 50-voiced-frame (`~1,600 ms`) sub-span inside the `8,000 ms` window (requires `>= 50` voiced frames) so brief `~0.5–0.6 s` expressive dips are ignored.
- **Thresholds:**
  - **Optimal:** `1.2 <= pitch_std_semitones <= 4.5`, `pitch_range_p90_p10_semitones <= 11.0`, `rms_std_dbfs <= 5.5 dB`, `rms_drop_db < 7.0 dB`
  - **Fail — Pitch Instability (`steadiness_pitch_erratic`):** `pitch_std_semitones > 5.8` **OR** `pitch_range_p90_p10_semitones > 13.8`
  - **Fail — Loudness Instability / Fade (`steadiness_volume_drop`):** `rms_std_dbfs > 7.5 dB` **OR** `rms_drop_db >= 9.0 dB`
  - *(Extreme monotone `< 0.7 semitones` penalizes display `S_steadiness` only and does **not** trigger real-time TTS interruption, preventing false alarms on calm flat speakers.)*
- **Display Sub-Score (`0–100`):**
  $$S_{\text{steadiness}} = \operatorname{clip}\!\left(100 - 12 \cdot \max(0, \sigma_{\text{st}} - 4.5) - 10 \cdot \max(0, \sigma_{\text{rms}} - 5.5) - 8 \cdot \max(0, \text{drop}_{\text{db}} - 7.0) - 25 \cdot \max(0, 0.8 - \sigma_{\text{st}}),\; 0,\; 100\right)$$

### 5.4 Content Clarity (`clarity`)
*100% local deterministic proxy (`< 50 ms`, zero LLM/API calls).*

- **Local Components (over `10.0 s` window):**
  1. `mean_word_confidence`: mean `probability` in `[0.0, 1.0]` across non-filler words in the window (mumbled/slurred/unintelligible articulation drops Whisper word probability).
  2. `disfluency_ratio = (filler_count + repetition_count) / max(word_count, 1)`.
  3. `hedge_ratio = hedge_count / max(word_count, 1)`, matching local hedging phrases `{"i think", "maybe", "kind of", "sort of", "not sure", "i guess", "probably", "hopefully", "something like"}`.
  4. `fragment_ratio = abandoned_fragment_count / max(phrase_count, 1)`, where an abandoned fragment is a speech burst of `< 3` non-filler words bounded by pauses `>= 800 ms`.
- **Composite Clarity Index (`[0.0, 1.0]`):**
  $$\text{clarity\_index} = \operatorname{clip}\!\Big(0.45 \cdot \text{mean\_word\_confidence} + 0.25 \cdot (1 - \min(1,\, 5 \cdot \text{disfluency\_ratio})) + 0.15 \cdot (1 - \min(1,\, 8 \cdot \text{hedge\_ratio})) + 0.15 \cdot (1 - \text{fragment\_ratio}),\; 0.0,\; 1.0\Big)$$
- **Thresholds:**
  - **Optimal:** `clarity_index >= 0.80` **AND** `mean_word_confidence >= 0.75`
  - **Fail (`clarity_low`):** `clarity_index < 0.65` **OR** `mean_word_confidence < 0.50`
- **Display Sub-Score (`0–100`):**
  $$S_{\text{clarity}} = \operatorname{round}(\text{clarity\_index} \times 100.0,\; 1)$$

---

## 6. Anti-Nag Rules, Anti-Starvation Rotation, Fast-Path DSP & TTS Echo Policy

### 6.1 Severity-Tiered Rolling Persistence & `250 ms` Fast-Path DSP
- **Mild breach (`pace`, `steadiness`, `clarity`, `fluency` fillers/repetitions):** triggers after **2 consecutive failing hops** (`~4.0 s`) OR **3 failing hops within `30,000 ms`**; pure-DSP mild steadiness breaches (`rms_drop_db >= 9.0`, `rms_std_dbfs > 7.5`, `pitch_std_semitones > 5.5`, `pitch_range_p90_p10_semitones > 12.0`) also trigger on the `250 ms` fast-path tick once continuously sustained for `>= 1,800 ms`.
- **Extreme breach (Option E fast trigger):** fires after **1 hop** (or immediately on the `250 ms` fast-path DSP tick) when severity clearly crosses extreme thresholds:
  - `pace`: `wpm >= 205.0` or (`wpm > 175.0` and `articulation_wpm >= 265.0`)
  - `fluency_filler`: (`fillers_per_min >= 20.0` and `filler_ratio >= 0.12`) or `repetition_count >= 3`
  - `steadiness`: `rms_drop_db >= 11.0` or `pitch_range_p90_p10_semitones >= 14.5` or `pitch_std_semitones >= 6.8`
  - `clarity`: `clarity_index < 0.50` or `mean_word_confidence < 0.40`

### 6.2 Discrete Pause Persistence (`fluency_long_pause`)
Evaluated on both the `250 ms` fast-path DSP tick and `2.0 s` hops once prior speech exists in the session (`_has_seen_speech == True`):
- Trigger `fluency_long_pause` when **`>= 2` pauses `>= 1,500 ms` occur within `30,000 ms`** (including immediately while a 2nd active pause crosses `1,500 ms`), **OR** **1 severe stall `>= 3,000 ms`** occurs.

### 6.3 Split Cooldowns & Least-Recently-Coached Rotation
- **Split cooldown buckets:**
  - `fluency_long_pause` (`fluency_pause`): `25,000 ms` cooldown (pauses can never starve fillers)
  - `fluency_filler_spike` / `fluency_repetition_burst` (`fluency_filler`): `15,000 ms` cooldown
  - `pace`, `steadiness`, `clarity`: `20,000 ms` per-dimension cooldown
- **Global TTS cooldown:** `6,000 ms` (`6.0 s`) after any TTS utterance finishes (`tts_end_ms`).
- **Least-recently-coached rotation:** Critical stalls (`>= 3,000 ms`) take top priority when off pause cooldown; otherwise, among all currently eligible off-cooldown buckets, the policy picks the bucket coached least recently (tie-breaking on initial `-1` state via `fluency_pause > fluency_filler > pace > steadiness > clarity`) so two simultaneous failing dimensions rotate fairly instead of starving.

### 6.4 Concise Coaching Cue Templates (4–7 Words)
| Reason Code | Dimension | Severity | Spoken TTS Cue |
|---|---|---|---|
| `fluency_long_pause` | `fluency` | `warning` / `critical` (`>=3.0s`) | `"Keep going. What happened next?"` |
| `fluency_filler_spike` | `fluency` | `warning` | `"Drop the fillers. Pause silently instead."` |
| `fluency_repetition_burst` | `fluency` | `warning` | `"Say it once, then move on."` |
| `pace_too_fast` | `pace` | `warning` | `"Slow down. Let each point land."` |
| `pace_too_slow` | `pace` | `warning` | `"Pick up the pace a little."` |
| `steadiness_volume_drop` | `steadiness` | `warning` | `"Keep your voice up to the end."` |
| `steadiness_pitch_erratic` | `steadiness` | `warning` | `"Steady your voice."` |
| `clarity_low` | `clarity` | `warning` | `"Say each key word clearly."` |

### 6.5 Natural-Gap Delivery, Persistent SAPI5 Worker & Half-Duplex Echo Isolation
1. **Natural-Gap Gate & Rapid-Pace Override:** When a `FeedbackEvent` fires, it enters a 1-slot pending queue (`max_ttl_ms = 8,000`). Normal cues speak once VAD observes `>= 350 ms` continuous silence; if pending `pace_too_fast` waits `>= 3,500 ms` during nonstop rapid speech, a `>= 150 ms` micro-gap or `>= 4,000 ms` soft override delivers it instead of silently expiring at TTL.
2. **Persistent Worker & Echo Gate:** `WindowsSapiTTSBackend` keeps one persistent PowerShell `SpeechSynthesizer` stdin/stdout process warm (`< 50 ms` steady-state dispatch, auto-respawn on crash/`10 s` timeout), paired with `HalfDuplexEchoGate` (`400 ms` tail guard + `12,000 ms` auto-recovery watchdog).

### 6.6 `outputs/audio_features.json` Compatibility Contract
Every significant acoustic/fluency event emitted by `audio/feedback/` is also appendable as an `AudioFeatureExport` list matching `ai/fusion.py`:
```json
[
  { "t_ms": 12400, "type": "long_pause", "value": 1650, "source": "audio" },
  { "t_ms": 14800, "type": "rms_drop", "value": -9.4, "source": "audio" }
]
```

---

## 7. Offline `.wav` Evaluation Harness (`audio/eval/run_eval.py`)

### 7.1 CLI Contract
```bash
python -m audio.eval.run_eval \
  --manifest audio/eval/fixtures/manifest.template.json \
  --fixtures-dir audio/eval/fixtures \
  --output outputs/audio_eval_report.json \
  --whisper-model tiny.en \
  --max-rtf 0.50
```

| Flag | Default | Description |
|---|---|---|
| `--manifest` | `audio/eval/fixtures/manifest.template.json` | Fixture manifest with ground-truth timestamps, WPM, fillers, pauses, and alert expectations |
| `--fixtures-dir` | `audio/eval/fixtures` | Directory resolving relative `.wav` filenames |
| `--output` | `outputs/audio_eval_report.json` | JSON report with per-fixture metrics and pass/fail gate checks |
| `--whisper-model` | `None` (`tiny.en` CPU / `small.en` CUDA) | `faster-whisper` English model override |
| `--device` | `auto` | Compute device tiering (`auto`, `cpu`, or `cuda`) |
| `--vad-backend` | `auto` | VAD backend (`auto`, `silero`, or `energy`) |
| `--max-rtf` | `0.50` | Hard CPU Real-Time Factor ceiling (`wall_compute_s / audio_duration_s`) |
| `--fail-fast` | `False` | Abort immediately on first fixture gate failure |

- **Exit Codes:** `0` = all acceptance gates passed; `1` = one or more acceptance gates failed; `2` = missing/invalid `.wav` format (must be `16,000 Hz`, mono, `16-bit` PCM, `10–30 s`).
- **Determinism:** Runs offline `.wav` replay through the exact same `features -> analyzer -> feedback` pipeline with TTS audio output mocked/silent (preserving simulated half-duplex gate timing).

### 7.2 Hard Acceptance Gates
| Metric / Gate | Pass Requirement |
|---|---|
| CPU Real-Time Factor (`RTF`) | `< 0.50` (`wall_time_s / audio_duration_s`) |
| Stage 1A DSP Telemetry Latency | `< 500 ms` |
| Stage 2 Analysis Compute Latency | `< 50 ms` per hop |
| WPM Error vs. Reference (`baseline_steady`, `rushed_pace`) | `<= 12.0 WPM` absolute error |
| Filler Detection Precision (`filler_heavy`) | `>= 0.85` |
| Filler Detection Recall (`filler_heavy`) | `>= 0.80` |
| Grammatical `"so"` False Positives (`"so that"`, `"so fast"`) | `0` |
| Pause Start/Duration Error (`long_pauses`) | `<= 250 ms` tolerance |
| `baseline_steady.wav` False-Positive Alerts | `0` alerts |
| `silence_noise.wav` False-Positive Alerts & Whisper Hallucinations | `0` alerts and `0` transcribed words |
| Time-to-First-Alert (`ttfa_spoken_ms`) Ceilings | `long_pauses <= 2,000 ms`, `unsteady_voice <= 10,500 ms`, `filler_heavy <= 12,000 ms`, `rushed_pace <= 12,500 ms` |
| Dual-Fault Cue Diversity | Both failing dimensions receive `>= 1` cue; no cue `> 60%` of delivered alerts |
