"""Real-time English audio coaching pipeline (`python -m audio.main`).

Wires Stage 1 (`capture -> vad/dsp/stt/disfluency`) -> Stage 2 (`analyzer`) ->
Stage 3 (`feedback/policy + echo_gate + tts`) and exports `outputs/audio_features.json`.
"""

from __future__ import annotations

import argparse
import logging
import queue
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from audio.analyzer.metrics import RollingAnalyzer
from audio.analyzer.scorer import AudioFeatureExporter, compute_session_score, write_audio_features_json
from audio.capture.mic import AudioSource, LiveMicSource, list_input_devices
from audio.capture.replay import WavReplaySource
from audio.features.dsp import AcousticFeatureExtractor
from audio.features.stt import ChunkedEnglishSTT, DevicePreference
from audio.features.vad import VadBackendName, VoiceActivityDetector
from audio.feedback.echo_gate import HalfDuplexEchoGate
from audio.feedback.policy import CoachingPolicy
from audio.feedback.tts import MockTTSBackend, PiperTTSBackend, TTSBackend, WindowsSapiTTSBackend
from audio.schemas import AcousticFeatures, AudioFrame, DimensionMetrics, FeedbackEvent, SessionScore

logger = logging.getLogger(__name__)


def _fmt_ts(ms: int) -> str:
    total_s = max(0.0, ms / 1000.0)
    mins = int(total_s // 60)
    secs = total_s - mins * 60
    return f"{mins:02d}:{secs:04.1f}"


class AudioCoachPipeline:
    """Real-time 3-stage English audio coaching orchestrator."""

    def __init__(
        self,
        *,
        vad_backend: VadBackendName = "auto",
        whisper_model: str | None = None,
        device: DevicePreference | str = "auto",
        window_ms: int = 8000,
        tts_backend: TTSBackend | None = None,
        echo_gate: HalfDuplexEchoGate | None = None,
        stt: ChunkedEnglishSTT | None = None,
        async_stt: bool = True,
        stt_queue_maxsize: int = 256,
        quiet: bool = False,
    ) -> None:
        self.window_ms = int(window_ms)
        self.echo_gate = echo_gate if echo_gate is not None else HalfDuplexEchoGate(tail_guard_ms=400)
        self.tts: TTSBackend = (
            tts_backend if tts_backend is not None else MockTTSBackend(echo_gate=self.echo_gate)
        )
        self.vad = VoiceActivityDetector(backend=vad_backend)
        self.extractor = AcousticFeatureExtractor(vad=self.vad, window_ms=self.window_ms)
        self.stt = (
            stt
            if stt is not None
            else ChunkedEnglishSTT(
                model_size=whisper_model,
                device=device,
                window_ms=self.window_ms,
            )
        )
        self.analyzer = RollingAnalyzer(window_ms=self.window_ms)
        self.exporter = AudioFeatureExporter()
        self.policy = CoachingPolicy()

        self.async_stt = bool(async_stt)
        self.quiet = bool(quiet)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._active_source: AudioSource | None = None
        self._stt_queue: queue.Queue[tuple[AudioFrame, AcousticFeatures, float] | None] = queue.Queue(
            maxsize=max(16, int(stt_queue_maxsize))
        )
        self._stt_thread: threading.Thread | None = None

        self._voiced_rms_win: deque[tuple[int, float]] = deque()
        self._gated_tts_frames: deque[tuple[int, int]] = deque()
        self._last_feats: AcousticFeatures | None = None
        self._latest_frame_t_ms = 0
        self._end_t_ms = 0
        self._total_frames = 0
        self._gated_frames = 0
        self._stt_dropped_frames = 0
        self._stt_worker_errors = 0
        self._last_diag_alert_tuple = (0, 0, 0, 0, 0, 0, 0, 0, 0)
        self._metrics_history: list[DimensionMetrics] = []

    @property
    def is_worker_alive(self) -> bool:
        return self._stt_thread is not None and self._stt_thread.is_alive()

    @property
    def gated_frames(self) -> int:
        return self._gated_frames

    @property
    def stt_dropped_frames(self) -> int:
        return self._stt_dropped_frames

    @property
    def stt_worker_errors(self) -> int:
        return self._stt_worker_errors

    @property
    def metrics_history(self) -> tuple[DimensionMetrics, ...]:
        with self._lock:
            return tuple(self._metrics_history)

    def current_stream_ms(self) -> int:
        return self._latest_frame_t_ms

    def request_stop(self) -> None:
        self._stop_event.set()
        if self._active_source is not None:
            self._active_source.stop()

    def _gated_ms_in_window(self, start_ms: int, end_ms: int) -> int:
        total = 0
        for t, dur in self._gated_tts_frames:
            overlap = min(end_ms, t + dur) - max(start_ms, t)
            if overlap > 0:
                total += overlap
        return total

    def _collect_diagnostics(self, source: AudioSource | None = None) -> dict[str, int]:
        src = source if source is not None else self._active_source
        return {
            "watchdog_recoveries": int(getattr(self.echo_gate, "watchdog_recoveries", 0)),
            "stt_buffer_resets": int(getattr(self.stt, "buffer_resets", 0)),
            "stt_clamped_word_timestamps": int(getattr(self.stt, "clamped_word_timestamps", 0)),
            "stt_skipped_silent_hops": int(getattr(self.stt, "skipped_silent_hops", 0)),
            "stt_skipped_short_slices": int(getattr(self.stt, "skipped_short_slices", 0)),
            "stt_decode_errors": int(getattr(self.stt, "decode_errors", 0)),
            "stt_dropped_frames": int(self._stt_dropped_frames),
            "stt_worker_errors": int(self._stt_worker_errors),
            "vad_state_resets": int(getattr(self.vad, "state_resets", 0)),
            "tts_errors": int(getattr(self.tts, "tts_errors", 0)),
            "tts_timeouts": int(getattr(self.tts, "tts_timeouts", 0)),
            "mic_dropped_frames": int(src.dropped_frames) if src is not None else 0,
            "mic_status_warnings": int(getattr(src, "status_warnings", 0)) if src is not None else 0,
            "mic_starvation_events": int(getattr(src, "starvation_events", 0)) if src is not None else 0,
        }

    def _maybe_log_diagnostics(self, source: AudioSource | None = None) -> None:
        diag = self._collect_diagnostics(source=source)
        cur = (
            diag["watchdog_recoveries"],
            diag["stt_buffer_resets"],
            diag["stt_dropped_frames"],
            diag["stt_worker_errors"],
            diag["vad_state_resets"],
            diag["stt_decode_errors"],
            diag["tts_errors"],
            diag["mic_status_warnings"],
            diag["mic_starvation_events"],
        )
        if cur != self._last_diag_alert_tuple:
            self._last_diag_alert_tuple = cur
            self._log(
                f"[DIAG] watchdog={diag['watchdog_recoveries']} "
                f"buf_resets={diag['stt_buffer_resets']} "
                f"dropped_stt={diag['stt_dropped_frames']} "
                f"stt_err={diag['stt_worker_errors']} "
                f"silent_hops={diag['stt_skipped_silent_hops']} "
                f"vad_resets={diag['vad_state_resets']}"
            )

    def _log(self, msg: str) -> None:
        if not self.quiet:
            print(msg, flush=True)

    def _handle_hop(
        self,
        t_ms: int,
        feats: AcousticFeatures,
        tw: Any,
        mean_rms: float,
    ) -> None:
        with self._lock:
            gated_ms = self._gated_ms_in_window(tw.window_start_ms, tw.window_end_ms)
            dm = self.analyzer.evaluate(
                t_ms=tw.window_end_ms,
                acoustic=feats,
                transcript=tw,
                recent_pauses=self.extractor.pauses,
                voiced_rms_mean_dbfs=mean_rms,
                gated_tts_ms=gated_ms,
            )
            self._metrics_history.append(dm)
            self.exporter.record_pauses(self.extractor.pauses)
            self.exporter.record_transcript(tw)
            self.exporter.record_hop(dm)
            self.policy.on_hop(
                metrics=dm,
                recent_pauses=self.extractor.pauses,
                active_pause_ms=feats.active_pause_ms,
            )
            score = compute_session_score(
                t_ms=dm.t_ms,
                duration_ms=max(dm.t_ms, 1),
                metrics_history=self._metrics_history,
                alerts=self.policy.delivered_events,
            )

        self._log(
            f"[{_fmt_ts(dm.t_ms)}] WPM={dm.wpm:5.1f} | Fillers={tw.filler_count} | "
            f"PitchStd={dm.pitch_std_semitones:4.2f}st | RmsDrop={dm.rms_drop_db:4.1f}dB | "
            f"Score={score.overall_score_0_100:5.1f}"
        )
        self._maybe_log_diagnostics()

    def _process_stt_item(self, frame: AudioFrame, feats: AcousticFeatures, mean_rms: float) -> None:
        tw = self.stt.push_frame(frame, is_speech=feats.is_speech)
        if tw is not None:
            self._handle_hop(t_ms=tw.window_end_ms, feats=feats, tw=tw, mean_rms=mean_rms)

    def _stt_worker_loop(self) -> None:
        while True:
            item = self._stt_queue.get()
            try:
                if item is None:
                    break
                frame, feats, mean_rms = item
                try:
                    self._process_stt_item(frame, feats, mean_rms)
                except Exception as exc:
                    self._stt_worker_errors += 1
                    logger.warning(
                        "AudioCoachPipeline STT worker recovered from error #%d at %d ms: %s",
                        self._stt_worker_errors,
                        frame.t_ms,
                        exc,
                        exc_info=True,
                    )
            finally:
                self._stt_queue.task_done()

    def _deliver_if_ready(self, delivered: FeedbackEvent | None) -> None:
        if delivered is not None:
            spoken_ms = delivered.spoken_at_ms if delivered.spoken_at_ms is not None else delivered.t_ms
            self._log(
                f">>> [COACH @ {_fmt_ts(spoken_ms)}] [{delivered.dimension}] {delivered.cue_text}"
            )

    def run(
        self,
        source: AudioSource,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run the 3-stage pipeline over an AudioSource until stopped or exhausted."""
        self._stop_event.clear()
        self._active_source = source
        self._voiced_rms_win.clear()
        self._gated_tts_frames.clear()
        self._last_feats = None
        self._latest_frame_t_ms = 0
        self._end_t_ms = 0
        self._total_frames = 0
        self._gated_frames = 0
        self._stt_dropped_frames = 0
        self._stt_worker_errors = 0
        self._last_diag_alert_tuple = (0, 0, 0, 0, 0, 0, 0, 0, 0)
        with self._lock:
            self._metrics_history.clear()

        if self.async_stt:
            self._stt_thread = threading.Thread(
                target=self._stt_worker_loop,
                name="unpause-stt-worker",
                daemon=True,
            )
            self._stt_thread.start()

        t_wall_start = time.perf_counter()
        last_dsp_tick_ms = -250
        try:
            for frame in source.frames():
                if self._stop_event.is_set():
                    break

                self._total_frames += 1
                self._latest_frame_t_ms = frame.t_ms
                self._end_t_ms = frame.t_ms + frame.duration_ms

                if self.echo_gate.is_mic_muted(frame.t_ms):
                    self._gated_frames += 1
                    gated_frame = AudioFrame(
                        frame_index=frame.frame_index,
                        t_ms=frame.t_ms,
                        duration_ms=frame.duration_ms,
                        sample_rate_hz=frame.sample_rate_hz,
                        channels=frame.channels,
                        pcm_s16le=b"\x00" * len(frame.pcm_s16le),
                        is_gated_tts=True,
                    )
                    feats = self.extractor.process_frame(gated_frame)
                    self._last_feats = feats
                    with self._lock:
                        self._gated_tts_frames.append((frame.t_ms, frame.duration_ms))
                        prune_before = frame.t_ms - max(self.window_ms * 3, 30000)
                        while self._gated_tts_frames and self._gated_tts_frames[0][0] < prune_before:
                            self._gated_tts_frames.popleft()
                        # Reset natural-gap silence timer during TTS playback + tail guard.
                        self.policy.on_vad_frame(
                            t_ms=frame.t_ms,
                            is_speech=True,
                            frame_duration_ms=frame.duration_ms,
                            tts=None,
                        )
                    continue

                feats = self.extractor.process_frame(frame)
                self._last_feats = feats

                if feats.is_speech:
                    self._voiced_rms_win.append((frame.t_ms, feats.rms_dbfs))
                cutoff = frame.t_ms - self.window_ms
                while self._voiced_rms_win and self._voiced_rms_win[0][0] < cutoff:
                    self._voiced_rms_win.popleft()

                mean_rms = (
                    sum(v for _, v in self._voiced_rms_win) / len(self._voiced_rms_win)
                    if self._voiced_rms_win
                    else feats.rms_dbfs
                )

                with self._lock:
                    self.exporter.record_pauses(self.extractor.pauses)
                    if (frame.t_ms - last_dsp_tick_ms) >= 250:
                        last_dsp_tick_ms = frame.t_ms
                        self.policy.on_dsp_tick(
                            t_ms=frame.t_ms,
                            acoustic=feats,
                            recent_pauses=self.extractor.pauses,
                            voiced_rms_mean_dbfs=mean_rms,
                        )
                    delivered = self.policy.on_vad_frame(
                        t_ms=frame.t_ms,
                        is_speech=feats.is_speech,
                        frame_duration_ms=frame.duration_ms,
                        tts=self.tts,
                    )
                self._deliver_if_ready(delivered)

                if self.async_stt:
                    try:
                        self._stt_queue.put_nowait((frame, feats, mean_rms))
                    except queue.Full:
                        self._stt_dropped_frames += 1
                else:
                    self._process_stt_item(frame, feats, mean_rms)
        finally:
            source.stop()
            if self.async_stt and self._stt_thread is not None:
                while True:
                    try:
                        self._stt_queue.put_nowait(None)
                        break
                    except queue.Full:
                        try:
                            self._stt_queue.get_nowait()
                            self._stt_queue.task_done()
                            self._stt_dropped_frames += 1
                        except queue.Empty:
                            break
                join_timeout_s = 10.0 if self._stop_event.is_set() else 60.0
                self._stt_thread.join(timeout=join_timeout_s)
                if not self._stt_thread.is_alive():
                    self._stt_thread = None

            # Flush trailing STT words & any pending end-of-utterance cue.
            if self._end_t_ms > 0 and self._last_feats is not None and self._stt_thread is None:
                final_tw = self.stt.flush(self._end_t_ms)
                mean_rms = (
                    sum(v for _, v in self._voiced_rms_win) / len(self._voiced_rms_win)
                    if self._voiced_rms_win
                    else self._last_feats.rms_dbfs
                )
                with self._lock:
                    if not self._metrics_history or (self._end_t_ms - self._metrics_history[-1].t_ms) >= 500:
                        gated_ms = self._gated_ms_in_window(final_tw.window_start_ms, final_tw.window_end_ms)
                        dm = self.analyzer.evaluate(
                            t_ms=self._end_t_ms,
                            acoustic=self._last_feats,
                            transcript=final_tw,
                            recent_pauses=self.extractor.pauses,
                            voiced_rms_mean_dbfs=mean_rms,
                            gated_tts_ms=gated_ms,
                        )
                        self._metrics_history.append(dm)
                        self.exporter.record_hop(dm)
                        self.policy.on_hop(
                            metrics=dm,
                            recent_pauses=self.extractor.pauses,
                            active_pause_ms=self._last_feats.active_pause_ms,
                        )
                    self.exporter.record_pauses(self.extractor.pauses)
                    self.exporter.record_transcript(final_tw)
                    flushed = self.policy.flush(t_ms=self._end_t_ms, tts=self.tts)
                self._deliver_if_ready(flushed)

            self.tts.stop()
            self._active_source = None

        wall_s = time.perf_counter() - t_wall_start
        audio_s = max(self._end_t_ms / 1000.0, 1e-6)
        avg_rtf = wall_s / audio_s

        with self._lock:
            alerts = list(self.policy.delivered_events)
            score: SessionScore = compute_session_score(
                t_ms=self._end_t_ms,
                duration_ms=self._end_t_ms,
                metrics_history=self._metrics_history,
                alerts=alerts,
            )
            exports = list(self.exporter.events)

        written_path: str | None = None
        if output_path is not None:
            dest = write_audio_features_json(output_path, exports)
            written_path = str(dest)

        self._maybe_log_diagnostics(source=source)
        diagnostics = self._collect_diagnostics(source=source)
        dropped_total = source.dropped_frames + self._stt_dropped_frames
        return {
            "duration_ms": self._end_t_ms,
            "total_frames": self._total_frames,
            "gated_frames": self._gated_frames,
            "dropped_frames": dropped_total,
            "mic_dropped_frames": source.dropped_frames,
            "stt_dropped_frames": self._stt_dropped_frames,
            "stt_worker_errors": self._stt_worker_errors,
            "avg_rtf": round(avg_rtf, 4),
            "session_score": score.to_dict(),
            "alerts": [a.to_dict() for a in alerts],
            "exported_events_count": len(exports),
            "output_path": written_path,
            "word_count": len(self.stt.all_words),
            "pauses_count": len(self.extractor.pauses),
            "resolved_device": self.stt.resolved_device,
            "resolved_whisper_model": self.stt.resolved_model_size,
            "diagnostics": diagnostics,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time English speaking coach (Collection -> Analysis -> TTS Feedback)."
    )
    parser.add_argument(
        "--mode",
        choices=["live", "replay"],
        default="live",
        help="Input source mode: live microphone or offline .wav replay (default: live).",
    )
    parser.add_argument(
        "--wav",
        default=None,
        help="Path to 16 kHz mono 16-bit PCM .wav file (required when --mode replay).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Whisper compute device tiering: auto (CUDA small.en -> CPU tiny.en fallback), cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--mic-device",
        type=int,
        default=None,
        help="Optional sounddevice microphone input device index.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available microphone input devices and exit.",
    )
    parser.add_argument(
        "--tts",
        choices=["sapi", "mock", "piper"],
        default=None,
        help="TTS backend (default: sapi in live mode, mock in replay mode).",
    )
    parser.add_argument(
        "--piper-model",
        default=None,
        help="Path to Piper .onnx voice model (used when --tts piper).",
    )
    parser.add_argument(
        "--whisper-model",
        default=None,
        help="faster-whisper English model size (default: tiny.en on CPU, small.en on CUDA).",
    )
    parser.add_argument(
        "--vad-backend",
        choices=["auto", "silero", "energy"],
        default="auto",
        help="VAD backend (default: auto).",
    )
    parser.add_argument(
        "--output",
        default="outputs/audio_features.json",
        help="Destination JSON path compatible with ai/fusion.py (default: outputs/audio_features.json).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional auto-stop duration in seconds.",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Pace .wav replay in real time and run async STT worker thread.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-hop terminal telemetry lines.",
    )
    return parser.parse_args(argv)


def _build_tts(
    tts_choice: str,
    echo_gate: HalfDuplexEchoGate,
    clock_ms_fn: Any,
    piper_model: str | None,
) -> TTSBackend:
    if tts_choice == "mock":
        return MockTTSBackend(echo_gate=echo_gate)
    if tts_choice == "sapi":
        return WindowsSapiTTSBackend(echo_gate=echo_gate, clock_ms_fn=clock_ms_fn)
    if tts_choice == "piper":
        if not piper_model:
            raise ValueError("--piper-model is required when --tts piper")
        return PiperTTSBackend(model_path=piper_model, echo_gate=echo_gate)
    raise ValueError(f"Unsupported TTS backend: {tts_choice!r}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_devices:
        devices = list_input_devices()
        print("Available audio input devices:")
        for dev in devices:
            print(
                f"  [{dev['index']}] {dev['name']} "
                f"(inputs={dev['max_input_channels']}, default_sr={dev['default_samplerate']})"
            )
        return 0

    if args.mode == "replay" and not args.wav:
        print("ERROR: --wav <path> is required when --mode replay", file=sys.stderr)
        return 2

    tts_choice = args.tts or ("sapi" if args.mode == "live" else "mock")
    async_stt = (args.mode == "live") or bool(args.realtime)

    echo_gate = HalfDuplexEchoGate(tail_guard_ms=400)
    pipeline = AudioCoachPipeline(
        vad_backend=args.vad_backend,
        whisper_model=args.whisper_model,
        device=args.device,
        echo_gate=echo_gate,
        async_stt=async_stt,
        quiet=args.quiet,
    )
    try:
        pipeline.tts = _build_tts(
            tts_choice=tts_choice,
            echo_gate=echo_gate,
            clock_ms_fn=pipeline.current_stream_ms,
            piper_model=args.piper_model,
        )
    except Exception as exc:
        print(f"ERROR: Failed to initialize TTS backend '{tts_choice}': {exc}", file=sys.stderr)
        return 2

    if args.mode == "live":
        source: AudioSource = LiveMicSource(device=args.mic_device, duration_s=args.duration)
        if not args.quiet:
            print(
                f"Starting live English audio coach (device={pipeline.stt.resolved_device}, "
                f"model={pipeline.stt.resolved_model_size}, tts={tts_choice}). "
                "Press Ctrl+C to stop.",
                flush=True,
            )
    else:
        try:
            source = WavReplaySource(
                wav_path=args.wav,
                realtime=args.realtime,
                duration_s=args.duration,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: Invalid replay WAV: {exc}", file=sys.stderr)
            return 2

    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_sigint(signum: int, frame: Any) -> None:
        if not args.quiet:
            print("\nStopping audio coach cleanly...", flush=True)
        pipeline.request_stop()

    signal.signal(signal.SIGINT, _on_sigint)
    try:
        summary = pipeline.run(source=source, output_path=args.output)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    sc = summary["session_score"]
    if not args.quiet:
        print("\n=== SESSION SUMMARY ===")
        print(
            f"Duration: {summary['duration_ms'] / 1000.0:.1f}s | "
            f"Overall Score: {sc['overall_score_0_100']:.1f}/100 "
            f"(Fluency={sc['fluency_score_0_100']:.1f}, Pace={sc['pace_score_0_100']:.1f}, "
            f"Steadiness={sc['steadiness_score_0_100']:.1f}, Clarity={sc['clarity_score_0_100']:.1f})"
        )
        print(
            f"Alerts Fired: {sc['total_alerts_triggered']} | "
            f"Frames Dropped: {summary['dropped_frames']} | "
            f"Frames Gated (TTS): {summary['gated_frames']} | "
            f"Avg RTF: {summary['avg_rtf']:.3f}"
        )
        print(
            f"Exported {summary['exported_events_count']} event(s) -> {summary['output_path']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
