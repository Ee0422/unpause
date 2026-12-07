"use client";

export interface VoicePreset {
  id: string;
  label: string;
  accent: string;
  engine: "kokoro" | "browser";
}

export const DEFAULT_VOICE_ID = "claire";

export const VOICE_PRESETS: VoicePreset[] = [
  { id: "claire", label: "Claire · Warm", accent: "US", engine: "kokoro" },
  { id: "michael", label: "Michael · Calm", accent: "US", engine: "kokoro" },
  { id: "emma", label: "Emma · Clear", accent: "UK", engine: "kokoro" },
  { id: "george", label: "George · Crisp", accent: "UK", engine: "kokoro" },
  { id: "device", label: "Device voice", accent: "System", engine: "browser" },
];

function downsampleTo16kInt16(input: Float32Array, inputRate: number): Int16Array {
  const targetRate = 16000;
  if (inputRate <= 0 || input.length === 0) return new Int16Array(0);
  if (inputRate === targetRate) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i++) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }

  const ratio = inputRate / targetRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Int16Array(outLen);
  if (ratio > 1) {
    // Box-filter averaging prevents aliasing on consonants when downsampling 48k/44.1k -> 16k.
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(input.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j++) {
        sum += input[j];
      }
      const avg = sum / (end - start);
      const clamped = Math.max(-1, Math.min(1, avg));
      out[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    }
    return out;
  }

  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx0 = Math.floor(pos);
    const idx1 = Math.min(idx0 + 1, input.length - 1);
    const frac = pos - idx0;
    const sample = input[idx0] * (1 - frac) + input[idx1] * frac;
    const clamped = Math.max(-1, Math.min(1, sample));
    out[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
  }
  return out;
}

export class BrowserMicStreamer {
  private static readonly CHUNK_SAMPLES = 3072; // 192 ms (6 x 32ms frames) at 16 kHz
  private static readonly MAX_QUEUE_CHUNKS = 64;
  private static readonly MAX_BATCH_CHUNKS = 8;

  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private processorNode: ScriptProcessorNode | null = null;
  private gainNode: GainNode | null = null;
  private pending: number[] = [];
  private sendQueue: Array<{ samples: Int16Array; gated: boolean }> = [];
  private sending = false;
  private runToken = 0;
  private sessionId = "local";
  private active = false;
  private ttsPlaying = false;
  private tailUntilMs = 0;
  private onLevel?: (level: number) => void;

  setTtsPlaying(playing: boolean) {
    if (playing) {
      this.ttsPlaying = true;
      this.tailUntilMs = Date.now() + 350;
    } else {
      this.ttsPlaying = false;
      this.tailUntilMs = Date.now() + 650;
    }
  }

  private listening = false;

  /**
   * Open or close the floor. While closed (interviewer asking, feedback, between turns),
   * silence is streamed instead of mic audio so the backend clock keeps ticking but
   * nothing the candidate says counts toward an answer.
   */
  setListening(next: boolean) {
    this.listening = next;
  }

  private isGated(): boolean {
    return !this.listening || this.ttsPlaying || Date.now() < this.tailUntilMs;
  }

  async start(opts: {
    deviceId?: string;
    sessionId: string;
    onLevel?: (level: number) => void;
  }): Promise<void> {
    this.stop();
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone capture is unavailable in this browser.");
    }

    const baseAudio: MediaTrackConstraints = {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    };
    const constraints: MediaStreamConstraints = {
      video: false,
      audio: opts.deviceId ? { ...baseAudio, deviceId: { ideal: opts.deviceId } } : baseAudio,
    };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    if (ctx.state === "suspended") {
      await ctx.resume().catch(() => { });
    }

    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const zeroGain = ctx.createGain();
    zeroGain.gain.value = 0;

    this.stream = stream;
    this.audioCtx = ctx;
    this.sourceNode = src;
    this.processorNode = proc;
    this.gainNode = zeroGain;
    this.pending = [];
    this.sendQueue = [];
    this.sending = false;
    this.runToken += 1;
    const myToken = this.runToken;
    this.sessionId = opts.sessionId;
    this.active = true;
    this.onLevel = opts.onLevel;

    proc.onaudioprocess = (ev) => {
      if (!this.active) return;
      const input = ev.inputBuffer.getChannelData(0);
      const gated = this.isGated();

      if (this.onLevel) {
        if (gated) {
          this.onLevel(0);
        } else {
          let sumSq = 0;
          for (let i = 0; i < input.length; i++) {
            sumSq += input[i] * input[i];
          }
          const rms = Math.sqrt(sumSq / Math.max(1, input.length));
          this.onLevel(Math.min(1, rms * 8));
        }
      }

      const pcm = downsampleTo16kInt16(input, ctx.sampleRate);
      if (gated) {
        for (let i = 0; i < pcm.length; i++) {
          this.pending.push(0);
        }
      } else {
        for (let i = 0; i < pcm.length; i++) {
          this.pending.push(pcm[i]);
        }
      }

      while (this.pending.length >= BrowserMicStreamer.CHUNK_SAMPLES) {
        const chunkSamples = new Int16Array(this.pending.splice(0, BrowserMicStreamer.CHUNK_SAMPLES));
        if (this.sendQueue.length >= BrowserMicStreamer.MAX_QUEUE_CHUNKS) {
          this.sendQueue.shift();
        }
        this.sendQueue.push({ samples: chunkSamples, gated });
      }
      if (this.sendQueue.length > 0) {
        void this.drainQueue(myToken);
      }
    };

    src.connect(proc);
    proc.connect(zeroGain);
    zeroGain.connect(ctx.destination);
  }

  private async drainQueue(token: number): Promise<void> {
    if (this.sending) return;
    this.sending = true;
    try {
      while (this.active && token === this.runToken && this.sendQueue.length > 0) {
        const first = this.sendQueue[0];
        const batchGated = first.gated;
        const batch: Int16Array[] = [];
        let totalSamples = 0;
        while (
          this.sendQueue.length > 0 &&
          batch.length < BrowserMicStreamer.MAX_BATCH_CHUNKS &&
          this.sendQueue[0].gated === batchGated
        ) {
          const item = this.sendQueue.shift()!;
          batch.push(item.samples);
          totalSamples += item.samples.length;
        }
        let merged: Int16Array;
        if (batch.length === 1) {
          merged = batch[0];
        } else {
          merged = new Int16Array(totalSamples);
          let offset = 0;
          for (const part of batch) {
            merged.set(part, offset);
            offset += part.length;
          }
        }
        const res = await fetch("/api/video-coach/audio-chunk", {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Session-Id": this.sessionId,
            "X-TTS-Playing": batchGated ? "1" : "0",
          },
          body: merged.buffer as ArrayBuffer,
        }).catch(() => null);
        if (res && res.status === 429) {
          await new Promise((resolve) => setTimeout(resolve, 400));
        }
      }
    } finally {
      this.sending = false;
      if (this.active && token === this.runToken && this.sendQueue.length > 0) {
        void this.drainQueue(token);
      }
    }
  }

  stop() {
    this.active = false;
    this.runToken += 1;
    this.ttsPlaying = false;
    this.listening = false;
    this.pending = [];
    this.sendQueue = [];
    this.sending = false;
    this.onLevel?.(0);
    try {
      this.processorNode?.disconnect();
    } catch { }
    try {
      this.sourceNode?.disconnect();
    } catch { }
    try {
      this.gainNode?.disconnect();
    } catch { }
    try {
      this.stream?.getTracks().forEach((t) => t.stop());
    } catch { }
    try {
      this.audioCtx?.close();
    } catch { }
    this.processorNode = null;
    this.sourceNode = null;
    this.gainNode = null;
    this.stream = null;
    this.audioCtx = null;
  }
}

export interface SpeechProgress {
  text: string;
  phase: "loading" | "speaking" | "done";
  speaking: boolean;
  progress: number;
  charIndex: number | null;
  segmentStart: number;
  segmentEnd: number;
  segmentProgress: number;
}

export interface TtsSentenceSegment {
  text: string;
  start: number;
  end: number;
}

const ABBREV_ENDINGS = [
  "e.g.",
  "i.e.",
  "mr.",
  "mrs.",
  "ms.",
  "dr.",
  "prof.",
  "vs.",
  "etc.",
  "fig.",
  "no.",
  "approx.",
];

export function splitTtsSentences(text: string, minSplitChars = 110): TtsSentenceSegment[] {
  const cleaned = (text || "").replace(/\s+/g, " ").trim();
  if (!cleaned) return [];
  if (cleaned.length <= minSplitChars) {
    return [{ text: cleaned, start: 0, end: cleaned.length }];
  }

  const segments: TtsSentenceSegment[] = [];
  let start = 0;
  const n = cleaned.length;
  let i = 0;
  while (i < n) {
    const ch = cleaned[i];
    if (ch === "." || ch === "!" || ch === "?") {
      if (
        ch === "." &&
        i > 0 &&
        i + 1 < n &&
        /\d/.test(cleaned[i - 1]) &&
        /\d/.test(cleaned[i + 1])
      ) {
        i += 1;
        continue;
      }
      let j = i + 1;
      while (j < n && `"'”’)`.includes(cleaned[j])) {
        j += 1;
      }
      if (j < n && /\s/.test(cleaned[j])) {
        const candidate = cleaned.slice(start, j).trim();
        const lowerTail = candidate.toLowerCase().replace(/["'”’)]+$/, "");
        if (ch === "." && ABBREV_ENDINGS.some((abbr) => lowerTail.endsWith(abbr))) {
          i = j + 1;
          continue;
        }
        if (candidate) {
          segments.push({ text: candidate, start, end: j });
        }
        while (j < n && /\s/.test(cleaned[j])) {
          j += 1;
        }
        start = j;
        i = j;
        continue;
      }
    }
    i += 1;
  }

  const tail = cleaned.slice(start).trim();
  if (tail) {
    if (segments.length > 0 && tail.length < 12) {
      const prev = segments[segments.length - 1];
      prev.text = `${prev.text} ${tail}`.trim();
      prev.end = cleaned.length;
    } else {
      segments.push({ text: tail, start, end: cleaned.length });
    }
  }
  return segments.length > 0 ? segments : [{ text: cleaned, start: 0, end: cleaned.length }];
}

const SILENT_WAV_DATA_URI =
  "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";

export class UnifiedSpeechPlayer {
  private static readonly MAX_PREFETCH_CACHE = 16;

  private sharedAudio: HTMLAudioElement | null = null;
  private unlocked = false;
  private currentUrl: string | null = null;
  private abortCtrl: AbortController | null = null;
  private playSeq = 0;
  private playing = false;
  private settleCurrent: (() => void) | null = null;
  private onPlayingChange?: (playing: boolean) => void;
  private onProgress?: (state: SpeechProgress) => void;
  private progressTimer: ReturnType<typeof setInterval> | null = null;
  private rafId: number | null = null;
  private currentText = "";
  private blobCache = new Map<string, Promise<Blob | null>>();

  constructor(
    onPlayingChange?: (playing: boolean) => void,
    onProgress?: (state: SpeechProgress) => void
  ) {
    this.onPlayingChange = onPlayingChange;
    this.onProgress = onProgress;
  }

  private cacheKey(text: string, voiceId: string): string {
    return `${voiceId}|${text.replace(/\s+/g, " ").trim()}`;
  }

  private putCache(key: string, promise: Promise<Blob | null>): void {
    if (this.blobCache.size >= UnifiedSpeechPlayer.MAX_PREFETCH_CACHE) {
      const oldest = this.blobCache.keys().next().value;
      if (oldest !== undefined) {
        this.blobCache.delete(oldest);
      }
    }
    const tracked = promise
      .then((blob) => {
        if (!blob && this.blobCache.get(key) === tracked) {
          this.blobCache.delete(key);
        }
        return blob;
      })
      .catch(() => {
        if (this.blobCache.get(key) === tracked) {
          this.blobCache.delete(key);
        }
        return null;
      });
    this.blobCache.set(key, tracked);
  }

  /** Pre-synthesizes and caches Kokoro WAV audio in the background so playback starts immediately. */
  prefetch(text: string, voiceId: string, sessionId: string): Promise<boolean> {
    if (typeof window === "undefined" || voiceId === "device") {
      return Promise.resolve(false);
    }
    const cleaned = text.replace(/\s+/g, " ").trim();
    if (!cleaned) return Promise.resolve(false);
    const key = this.cacheKey(cleaned, voiceId);
    const existing = this.blobCache.get(key);
    if (existing) {
      return existing.then((blob) => Boolean(blob && blob.size > 0));
    }

    const req = fetch("/api/video-coach/tts", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Session-Id": sessionId,
      },
      body: JSON.stringify({ text: cleaned, voice: voiceId }),
    })
      .then(async (res) => {
        const ctype = (res.headers.get("content-type") || "").toLowerCase();
        if (!res.ok || !ctype.startsWith("audio/")) return null;
        const blob = await res.blob();
        return blob.size > 0 ? blob : null;
      })
      .catch(() => null);

    this.putCache(key, req);
    return (this.blobCache.get(key) ?? req).then((blob) => Boolean(blob && blob.size > 0));
  }

  private clearProgressTimer() {
    if (this.progressTimer !== null) {
      clearInterval(this.progressTimer);
      this.progressTimer = null;
    }
    if (this.rafId !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private emitProgress(
    phase: SpeechProgress["phase"],
    speaking: boolean,
    progress: number,
    charIndex: number | null = null,
    segmentStart = 0,
    segmentEnd = this.currentText.length,
    segmentProgress = progress
  ) {
    if (!this.onProgress || !this.currentText) return;
    const clamp = (v: number) => Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));
    this.onProgress({
      text: this.currentText,
      phase,
      speaking,
      progress: clamp(progress),
      charIndex,
      segmentStart,
      segmentEnd,
      segmentProgress: clamp(segmentProgress),
    });
  }

  get isPlaying(): boolean {
    return this.playing;
  }

  private setPlaying(next: boolean) {
    if (this.playing !== next) {
      this.playing = next;
      this.onPlayingChange?.(next);
    }
  }

  /** Must be called synchronously from a click gesture so delayed async feedback audio isn't blocked. */
  unlock() {
    if (typeof window === "undefined") return;
    try {
      if (!this.sharedAudio) {
        this.sharedAudio = new Audio();
      }
      if (!this.unlocked && !this.playing) {
        const el = this.sharedAudio;
        el.muted = true;
        el.src = SILENT_WAV_DATA_URI;
        const p = el.play();
        if (p && typeof p.then === "function") {
          p.then(() => {
            if (!this.playing && this.sharedAudio === el) {
              el.pause();
              el.muted = false;
            }
            this.unlocked = true;
          }).catch(() => { });
        } else {
          el.muted = false;
          this.unlocked = true;
        }
      }
    } catch { }
  }

  stop() {
    this.playSeq += 1;
    this.clearProgressTimer();
    const wasPlaying = this.playing;
    // Settle any in-flight speak() promise so callers awaiting it are never left hanging.
    const settle = this.settleCurrent;
    this.settleCurrent = null;
    settle?.();
    if (this.abortCtrl) {
      try {
        this.abortCtrl.abort();
      } catch { }
      this.abortCtrl = null;
    }
    if (this.sharedAudio) {
      try {
        this.sharedAudio.onended = null;
        this.sharedAudio.onerror = null;
        this.sharedAudio.pause();
        this.sharedAudio.removeAttribute("src");
        this.sharedAudio.load();
      } catch { }
    }
    if (this.currentUrl) {
      try {
        URL.revokeObjectURL(this.currentUrl);
      } catch { }
      this.currentUrl = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch { }
    }
    if (wasPlaying && this.currentText) {
      this.emitProgress("done", false, 1, null, 0, this.currentText.length, 1);
    }
    this.setPlaying(false);
  }

  private speakViaBrowser(text: string, seq: number, charOffset = 0): Promise<void> {
    return new Promise((resolve) => {
      if (typeof window === "undefined" || !("speechSynthesis" in window)) {
        resolve();
        return;
      }
      try {
        window.speechSynthesis.cancel();
        const fullLen = Math.max(1, this.currentText.length);
        this.emitProgress("speaking", true, charOffset / fullLen, charOffset, charOffset, fullLen, 0);

        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = 1.02;
        const voices = window.speechSynthesis.getVoices();
        const engVoice =
          voices.find((v) => /en[-_](us|gb)/i.test(v.lang) && /natural|aria|jenny|guy|google/i.test(v.name)) ||
          voices.find((v) => /^en/i.test(v.lang));
        if (engVoice) utter.voice = engVoice;

        let settled = false;
        let sawBoundary = false;
        const startedAt = Date.now();
        const estMs = Math.max(1600, text.length * 62);

        const finish = () => {
          if (settled) return;
          settled = true;
          this.clearProgressTimer();
          if (this.playSeq === seq) {
            this.emitProgress("done", false, 1, this.currentText.length, 0, fullLen, 1);
            this.setPlaying(false);
          }
          resolve();
        };

        utter.onboundary = (ev) => {
          if (this.playSeq !== seq) return;
          sawBoundary = true;
          const idx = charOffset + (typeof ev.charIndex === "number" ? ev.charIndex : 0);
          const segRatio = (typeof ev.charIndex === "number" ? ev.charIndex : 0) / Math.max(1, text.length);
          this.emitProgress("speaking", true, idx / fullLen, idx, charOffset, fullLen, segRatio);
        };
        utter.onend = finish;
        utter.onerror = finish;

        this.clearProgressTimer();
        this.progressTimer = setInterval(() => {
          if (this.playSeq !== seq || sawBoundary) return;
          const segRatio = Math.min(0.95, (Date.now() - startedAt) / estMs);
          const overall = (charOffset + segRatio * text.length) / fullLen;
          this.emitProgress("speaking", true, overall, null, charOffset, fullLen, segRatio);
        }, 65);

        window.speechSynthesis.speak(utter);
        // Safety timeout in case a browser forgets to fire onend.
        setTimeout(finish, Math.min(25000, Math.max(4000, text.length * 110)));
      } catch {
        this.clearProgressTimer();
        if (this.playSeq === seq) {
          this.emitProgress("done", false, 1, null, 0, this.currentText.length, 1);
          this.setPlaying(false);
        }
        resolve();
      }
    });
  }

  private async fetchKokoroBlob(
    text: string,
    voiceId: string,
    sessionId: string,
    signal: AbortSignal
  ): Promise<Blob | null> {
    const key = this.cacheKey(text, voiceId);
    const cached = this.blobCache.get(key);
    if (cached) {
      const hit = await cached;
      if (signal.aborted) return null;
      if (hit && hit.size > 0) return hit;
    }

    const res = await fetch("/api/video-coach/tts", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Session-Id": sessionId,
      },
      body: JSON.stringify({ text, voice: voiceId }),
      signal,
    });
    const ctype = (res.headers.get("content-type") || "").toLowerCase();
    if (!res.ok || !ctype.startsWith("audio/")) {
      return null;
    }
    const blob = await res.blob();
    if (blob.size > 0) {
      this.putCache(key, Promise.resolve(blob));
      return blob;
    }
    return null;
  }

  private playKokoroBlob(
    blob: Blob,
    seq: number,
    seg: TtsSentenceSegment,
    fullLen: number,
    isFinal: boolean
  ): Promise<boolean> {
    return new Promise((resolve) => {
      if (this.playSeq !== seq) {
        resolve(false);
        return;
      }

      const url = URL.createObjectURL(blob);
      this.currentUrl = url;
      if (!this.sharedAudio) {
        this.sharedAudio = new Audio();
      }
      const audio = this.sharedAudio;
      audio.muted = false;
      audio.volume = 1;
      audio.src = url;

      let done = false;
      let startedSpeaking = false;

      const finish = (ok: boolean) => {
        if (done) return;
        done = true;
        this.clearProgressTimer();
        this.settleCurrent = null;
        audio.onplaying = null;
        audio.onended = null;
        audio.onerror = null;
        if (this.currentUrl === url) {
          URL.revokeObjectURL(url);
          this.currentUrl = null;
        }
        if (ok && isFinal && this.playSeq === seq) {
          this.emitProgress("done", false, 1, null, 0, fullLen, 1);
          this.setPlaying(false);
        }
        resolve(ok);
      };

      this.settleCurrent = () => {
        finish(false);
      };

      const startProgressLoop = () => {
        if (done || this.playSeq !== seq) return;
        startedSpeaking = true;
        const step = () => {
          if (done || this.playSeq !== seq) return;
          const dur = audio.duration;
          const cur = audio.currentTime;
          if (startedSpeaking || cur > 0) {
            const segRatio =
              dur > 0 && Number.isFinite(dur) ? Math.min(1, cur / dur) : 0;
            const overall =
              fullLen > 0
                ? (seg.start + segRatio * (seg.end - seg.start)) / fullLen
                : segRatio;
            this.emitProgress("speaking", true, overall, null, seg.start, seg.end, segRatio);
          }
          if (typeof requestAnimationFrame === "function") {
            this.rafId = requestAnimationFrame(step);
          }
        };
        if (typeof requestAnimationFrame === "function") {
          this.rafId = requestAnimationFrame(step);
        } else {
          this.progressTimer = setInterval(step, 50);
        }
      };

      audio.onplaying = () => {
        startedSpeaking = true;
      };
      audio.onended = () => finish(true);
      audio.onerror = () => finish(false);

      this.clearProgressTimer();
      startProgressLoop();
      audio.play().catch(() => {
        finish(false);
      });
    });
  }

  async speak(
    text: string,
    voiceId: string,
    sessionId: string,
    opts?: { interrupt?: boolean; pipelineSentences?: boolean }
  ): Promise<void> {
    const cleaned = text.replace(/\s+/g, " ").trim();
    if (!cleaned) return;

    const interrupt = opts?.interrupt ?? true;
    if (!interrupt && this.playing) {
      return;
    }

    this.stop();
    const seq = this.playSeq;
    this.currentText = cleaned;
    this.setPlaying(true);

    if (voiceId === "device") {
      await this.speakViaBrowser(cleaned, seq, 0);
      return;
    }

    const ctrl = new AbortController();
    this.abortCtrl = ctrl;
    const fullLen = cleaned.length;
    this.emitProgress("loading", true, 0, null, 0, fullLen, 0);

    try {
      const segments: TtsSentenceSegment[] = opts?.pipelineSentences
        ? splitTtsSentences(cleaned)
        : [{ text: cleaned, start: 0, end: fullLen }];

      let nextBlobPromise: Promise<Blob | null> | null = this.fetchKokoroBlob(
        segments[0].text,
        voiceId,
        sessionId,
        ctrl.signal
      );

      for (let i = 0; i < segments.length; i++) {
        if (this.playSeq !== seq) return;
        const seg = segments[i];
        const blob = nextBlobPromise ? await nextBlobPromise : null;
        if (this.playSeq !== seq) return;

        // Prefetch the next sentence in parallel while playing the current one.
        nextBlobPromise =
          i + 1 < segments.length
            ? this.fetchKokoroBlob(segments[i + 1].text, voiceId, sessionId, ctrl.signal).catch(
              () => null
            )
            : null;

        if (!blob) {
          await this.speakViaBrowser(cleaned.slice(seg.start), seq, seg.start);
          return;
        }

        const playedOk = await this.playKokoroBlob(
          blob,
          seq,
          seg,
          fullLen,
          i === segments.length - 1
        );
        if (this.playSeq !== seq) return;
        if (!playedOk) {
          await this.speakViaBrowser(cleaned.slice(seg.start), seq, seg.start);
          return;
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (this.playSeq === seq) {
        await this.speakViaBrowser(cleaned, seq, 0);
      }
    } finally {
      if (this.abortCtrl === ctrl) {
        this.abortCtrl = null;
      }
    }
  }
}
