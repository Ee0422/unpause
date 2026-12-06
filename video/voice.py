"""Voice monitor: real-time voice tone/speed analysis for confidence rating.

Implements the detection layer from the core-architecture PDF (audio side):
- RMS energy envelope (weak voice / fading tails)
- pause detection (long silences, dense micro-pauses)
- speech-rate proxy (RMS peak crossings per second = syllable-ish rhythm)

Zero-cost local DSP (WebAudio-equivalent), emits `{t_ms, type, value,
source: "voice"}` events that flow into the same analysis/feedback pipeline.
"""
import time
from collections import deque

import numpy as np

try:
    import sounddevice as sd
    SD_AVAILABLE = True
except Exception:
    SD_AVAILABLE = False


class VoiceMonitor:
    SAMPLE_RATE = 16000
    BLOCK_MS = 100                 # process 100 ms blocks
    BASELINE_WINDOW_S = 20.0       # same cold-start window as the video module
    EMA_ALPHA = 0.10
    PAUSE_RMS = 0.015              # below this block RMS = silence
    PAUSE_MIN_S = 0.8              # a silence longer than this = pause event
    PACE_MIN = 1.5                 # peaks/sec below this = too slow
    PACE_MAX = 5.0                 # peaks/sec above this = rushing
    PEAK_REFRACTORY_S = 0.15       # min gap between syllabic peaks
    PEAK_STALE_S = 0.18            # candidate older than this w/o new max = peak
    # block-index versions (BLOCK_MS blocks): refractory 2 blocks (~200ms),
    # stale 3 blocks, window 40 blocks (4 s) for pace
    PEAK_REFRACTORY_BLOCKS = 1     # min 1 block (~100ms) between peaks
    PEAK_STALE_BLOCKS = 2          # no new max within 2 blocks = peak committed
    PACE_WINDOW_BLOCKS = 40

    def __init__(self):
        self.available = SD_AVAILABLE
        self.stream = None
        self.energy_baseline = None
        self.calibrated = False
        self.energy_samples = deque()
        self.reset()

    def reset(self):
        self.rms_ema = None
        self.voiced = False
        self.silence_since = None
        self.pause_events = deque(maxlen=20)   # (t_s, duration_s)
        self.peak_blocks = deque(maxlen=200)   # block indices of syllabic peaks
        self.last_peak_block = -100
        self.block_idx = 0
        self.candidate_peak = 0.0
        self.candidate_block = 0
        self.peak_mode = "rising"
        self.trough_val = None
        self.t0 = time.time()

    # ---- audio callback -------------------------------------------------
    def _callback(self, indata, frames, time_info, status):
        mono = indata[:, 0].astype(np.float32)
        rms = float(np.sqrt(np.mean(mono ** 2)))
        now = time.time() - self.t0

        # baseline during first 20 s of low-pressure talking
        if not self.calibrated:
            self.energy_samples.append(rms)
            if now >= self.BASELINE_WINDOW_S and len(self.energy_samples) > 50:
                self.energy_baseline = float(np.mean(self.energy_samples)) or 1e-4
                self.calibrated = True
            return

        # smoothed energy
        self.rms_ema = ((1 - self.EMA_ALPHA) * self.rms_ema + self.EMA_ALPHA * rms
                        if self.rms_ema is not None else rms)

        # syllable-rhythm proxy: syllables show as energy swells. Cycle:
        # RISING (track max) -> on decline, commit one peak -> ARMING
        # (wait for a local min) -> back to RISING. One peak per swell.
        self.block_idx += 1
        mode = getattr(self, "peak_mode", "rising")
        if rms > self.PAUSE_RMS * 2:
            if mode == "rising":
                if rms > getattr(self, "candidate_peak", 0.0):
                    self.candidate_peak = rms
                    self.candidate_block = self.block_idx
                elif rms < self.candidate_peak * 0.9:
                    # clear decline: commit this swell's peak
                    self.peak_blocks.append(self.candidate_block)
                    self.last_peak_block = self.candidate_block
                    self.peak_mode = "arming"
                    self.candidate_peak = 0.0
                    self.trough_val = rms
                elif (self.block_idx - self.candidate_block > self.PEAK_STALE_BLOCKS
                      and rms < self.candidate_peak * 0.98):
                    # flat crest for too long: commit and watch for the trough
                    self.peak_blocks.append(self.candidate_block)
                    self.last_peak_block = self.candidate_block
                    self.peak_mode = "arming"
                    self.candidate_peak = 0.0
            else:  # arming: wait for the trough, then resume rising
                if self.trough_val is None or rms < self.trough_val:
                    self.trough_val = rms
                if rms > self.trough_val * 1.15:
                    # trough passed (energy rising again)
                    self.peak_mode = "rising"
                    self.candidate_peak = rms
                    self.candidate_block = self.block_idx
                    self.trough_val = None
        else:
            # silence: close any open swell and go straight to rising
            if getattr(self, "candidate_peak", 0.0) > 0.0:
                self.peak_blocks.append(self.candidate_block)
                self.last_peak_block = self.candidate_block
                self.candidate_peak = 0.0
            self.peak_mode = "rising"
            self.trough_val = None

        # pause detection
        if rms < self.PAUSE_RMS:
            if self.silence_since is None:
                self.silence_since = now
            self.voiced = False
        else:
            if self.silence_since is not None:
                dur = now - self.silence_since
                if dur >= self.PAUSE_MIN_S:
                    self.pause_events.append((now, dur))
                self.silence_since = None
            self.voiced = True

    # ---- lifecycle -------------------------------------------------------
    def start(self):
        if not self.available:
            return False
        try:
            self.stream = sd.InputStream(
                samplerate=self.SAMPLE_RATE, channels=1, blocksize=int(self.SAMPLE_RATE * self.BLOCK_MS / 1000),
                callback=self._callback)
            self.stream.start()
            return True
        except Exception as e:
            print("Voice monitor unavailable (%s); confidence will use face-only." % e)
            self.available = False
            return False

    def stop(self):
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    # ---- analysis --------------------------------------------------------
    def state(self):
        """Current voice metrics dict (None if unavailable)."""
        if not self.available:
            return None
        now = time.time() - self.t0
        # recent speech rate: peaks in the last 4 s of voiced activity
        # (block-index based: works regardless of callback wall-clock timing)
        recent_blocks = [b for b in self.peak_blocks
                         if self.block_idx - b <= self.PACE_WINDOW_BLOCKS]
        pace = len(recent_blocks) / (self.PACE_WINDOW_BLOCKS * self.BLOCK_MS / 1000.0)
        energy = self.rms_ema if self.rms_ema is not None else 0.0
        energy_ratio = (energy / self.energy_baseline) if self.energy_baseline else None
        recent_pauses = [(t, d) for t, d in self.pause_events if now - t < 10.0]
        last_pause = recent_pauses[-1][1] if recent_pauses else 0.0
        return {
            "energy": round(energy, 4),
            "energy_ratio": round(energy_ratio, 2) if energy_ratio is not None else None,
            "pace_peaks_per_s": round(pace, 2),
            "recent_pauses_10s": len(recent_pauses),
            "last_pause_s": round(last_pause, 2),
            "voiced": self.voiced,
            "calibrating": not self.calibrated,
        }
