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

  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private processorNode: ScriptProcessorNode | null = null;
  private gainNode: GainNode | null = null;
  private pending: number[] = [];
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
      this.tailUntilMs = Date.now() + 350;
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
      await ctx.resume().catch(() => {});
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
        fetch("/api/video-coach/audio-chunk", {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Session-Id": opts.sessionId,
            "X-TTS-Playing": gated ? "1" : "0",
          },
          body: chunkSamples.buffer,
        }).catch(() => {});
      }
    };

    src.connect(proc);
    proc.connect(zeroGain);
    zeroGain.connect(ctx.destination);
  }

  stop() {
    this.active = false;
    this.ttsPlaying = false;
    this.listening = false;
    this.pending = [];
    this.onLevel?.(0);
    try {
      this.processorNode?.disconnect();
    } catch {}
    try {
      this.sourceNode?.disconnect();
    } catch {}
    try {
      this.gainNode?.disconnect();
    } catch {}
    try {
      this.stream?.getTracks().forEach((t) => t.stop());
    } catch {}
    try {
      this.audioCtx?.close();
    } catch {}
    this.processorNode = null;
    this.sourceNode = null;
    this.gainNode = null;
    this.stream = null;
    this.audioCtx = null;
  }
}

const SILENT_WAV_DATA_URI =
  "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";

export class UnifiedSpeechPlayer {
  private sharedAudio: HTMLAudioElement | null = null;
  private unlocked = false;
  private currentUrl: string | null = null;
  private abortCtrl: AbortController | null = null;
  private playSeq = 0;
  private playing = false;
  private settleCurrent: (() => void) | null = null;
  private onPlayingChange?: (playing: boolean) => void;

  constructor(onPlayingChange?: (playing: boolean) => void) {
    this.onPlayingChange = onPlayingChange;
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
          }).catch(() => {});
        } else {
          el.muted = false;
          this.unlocked = true;
        }
      }
    } catch {}
  }

  stop() {
    this.playSeq += 1;
    // Settle any in-flight speak() promise so callers awaiting it are never left hanging.
    const settle = this.settleCurrent;
    this.settleCurrent = null;
    settle?.();
    if (this.abortCtrl) {
      try {
        this.abortCtrl.abort();
      } catch {}
      this.abortCtrl = null;
    }
    if (this.sharedAudio) {
      try {
        this.sharedAudio.onended = null;
        this.sharedAudio.onerror = null;
        this.sharedAudio.pause();
        this.sharedAudio.removeAttribute("src");
        this.sharedAudio.load();
      } catch {}
    }
    if (this.currentUrl) {
      try {
        URL.revokeObjectURL(this.currentUrl);
      } catch {}
      this.currentUrl = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {}
    }
    this.setPlaying(false);
  }

  private speakViaBrowser(text: string, seq: number): Promise<void> {
    return new Promise((resolve) => {
      if (typeof window === "undefined" || !("speechSynthesis" in window)) {
        resolve();
        return;
      }
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = 1.02;
        const voices = window.speechSynthesis.getVoices();
        const engVoice =
          voices.find((v) => /en[-_](us|gb)/i.test(v.lang) && /natural|aria|jenny|guy|google/i.test(v.name)) ||
          voices.find((v) => /^en/i.test(v.lang));
        if (engVoice) utter.voice = engVoice;

        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          if (this.playSeq === seq) {
            this.setPlaying(false);
          }
          resolve();
        };

        utter.onend = finish;
        utter.onerror = finish;
        window.speechSynthesis.speak(utter);
        // Safety timeout in case a browser forgets to fire onend.
        setTimeout(finish, Math.min(25000, Math.max(4000, text.length * 110)));
      } catch {
        if (this.playSeq === seq) {
          this.setPlaying(false);
        }
        resolve();
      }
    });
  }

  async speak(
    text: string,
    voiceId: string,
    sessionId: string,
    opts?: { interrupt?: boolean }
  ): Promise<void> {
    const cleaned = text.trim();
    if (!cleaned) return;

    const interrupt = opts?.interrupt ?? true;
    if (!interrupt && this.playing) {
      return;
    }

    this.stop();
    const seq = this.playSeq;
    this.setPlaying(true);

    if (voiceId === "device") {
      await this.speakViaBrowser(cleaned, seq);
      return;
    }

    const ctrl = new AbortController();
    this.abortCtrl = ctrl;

    try {
      const res = await fetch("/api/video-coach/tts", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionId,
        },
        body: JSON.stringify({ text: cleaned, voice: voiceId }),
        signal: ctrl.signal,
      });

      if (this.playSeq !== seq) return;

      const ctype = (res.headers.get("content-type") || "").toLowerCase();
      if (res.ok && ctype.startsWith("audio/")) {
        const blob = await res.blob();
        if (this.playSeq !== seq || blob.size === 0) return;

        const url = URL.createObjectURL(blob);
        this.currentUrl = url;
        if (!this.sharedAudio) {
          this.sharedAudio = new Audio();
        }
        const audio = this.sharedAudio;
        audio.muted = false;
        audio.volume = 1;
        audio.src = url;

        await new Promise<void>((resolve) => {
          let done = false;
          this.settleCurrent = () => {
            done = true;
            resolve();
          };
          const cleanup = () => {
            if (done) return;
            done = true;
            this.settleCurrent = null;
            audio.onended = null;
            audio.onerror = null;
            if (this.currentUrl === url) {
              URL.revokeObjectURL(url);
              this.currentUrl = null;
            }
            if (this.playSeq === seq) {
              this.setPlaying(false);
            }
            resolve();
          };
          audio.onended = cleanup;
          audio.onerror = cleanup;
          audio.play().catch(async () => {
            cleanup();
            if (this.playSeq === seq) {
              this.setPlaying(true);
              await this.speakViaBrowser(cleaned, seq);
            }
          });
        });
        return;
      }

      await this.speakViaBrowser(cleaned, seq);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (this.playSeq === seq) {
        await this.speakViaBrowser(cleaned, seq);
      }
    } finally {
      if (this.abortCtrl === ctrl) {
        this.abortCtrl = null;
      }
    }
  }
}
