"""Offline deterministic .wav evaluation harness for Stage 1 (`audio/eval/run_eval.py`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any

from audio.analyzer.metrics import RollingAnalyzer
from audio.analyzer.scorer import compute_session_score
from audio.features.disfluency import detect_disfluencies, normalize_token
from audio.features.dsp import AcousticFeatureExtractor
from audio.features.stt import ChunkedEnglishSTT, DevicePreference, resolve_stt_runtime
from audio.features.vad import VadBackendName, VoiceActivityDetector
from audio.feedback.echo_gate import HalfDuplexEchoGate
from audio.feedback.policy import CoachingPolicy
from audio.feedback.tts import MockTTSBackend
from audio.schemas import AcousticFeatures, AudioFrame, DimensionMetrics, DisfluencyHit, FeedbackEvent

SAMPLE_RATE_HZ = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
DEFAULT_FRAME_MS = 32
DEFAULT_EVAL_WINDOW_MS = 8000

FAULT_ONSET_MS: dict[str, int] = {
    "rushed_pace": 240,
    "filler_heavy": 240,
    "long_pauses": 16000,
    "unsteady_voice": 1000,
}

DEFAULT_TTFA_CEILINGS_MS: dict[str, int] = {
    "rushed_pace": 12500,
    "filler_heavy": 12000,
    "long_pauses": 2000,
    "unsteady_voice": 10500,
}


def load_wav_frames(wav_path: Path, frame_ms: int = DEFAULT_FRAME_MS) -> tuple[list[AudioFrame], int]:
    """Read a 16 kHz mono 16-bit PCM .wav file and slice it into 32 ms AudioFrames."""
    if not wav_path.exists():
        raise FileNotFoundError(f"WAV fixture not found: {wav_path}")

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != SAMPLE_RATE_HZ:
            raise ValueError(
                f"{wav_path}: sample rate must be {SAMPLE_RATE_HZ} Hz, got {wf.getframerate()} Hz"
            )
        if wf.getnchannels() != CHANNELS:
            raise ValueError(
                f"{wav_path}: channels must be {CHANNELS} (mono), got {wf.getnchannels()}"
            )
        if wf.getsampwidth() != SAMPLE_WIDTH_BYTES:
            raise ValueError(
                f"{wav_path}: sample width must be {SAMPLE_WIDTH_BYTES} bytes (int16), got {wf.getsampwidth()}"
            )
        n_frames = wf.getnframes()
        raw_pcm = wf.readframes(n_frames)

    duration_ms = int(round(n_frames * 1000.0 / SAMPLE_RATE_HZ))
    samples_per_chunk = round(SAMPLE_RATE_HZ * frame_ms / 1000.0)
    bytes_per_chunk = samples_per_chunk * CHANNELS * SAMPLE_WIDTH_BYTES

    frames: list[AudioFrame] = []
    offset = 0
    idx = 0
    while offset < len(raw_pcm):
        chunk = raw_pcm[offset : offset + bytes_per_chunk]
        if len(chunk) < bytes_per_chunk:
            chunk = chunk + b"\x00" * (bytes_per_chunk - len(chunk))
        frames.append(
            AudioFrame(
                frame_index=idx,
                t_ms=idx * frame_ms,
                duration_ms=frame_ms,
                sample_rate_hz=SAMPLE_RATE_HZ,
                channels=CHANNELS,
                pcm_s16le=chunk,
                is_gated_tts=False,
            )
        )
        idx += 1
        offset += bytes_per_chunk

    return frames, duration_ms


def _filler_matches(exp_norm: str, det_norm: str) -> bool:
    if exp_norm == det_norm:
        return True
    uh_group = {"uh", "uhh", "er", "erm"}
    um_group = {"um", "umm"}
    if exp_norm in uh_group and det_norm in uh_group:
        return True
    if exp_norm in um_group and det_norm in um_group:
        return True
    return False


def _match_fillers(
    detected_hits: tuple[DisfluencyHit, ...],
    expected_fillers: list[dict[str, Any]],
    control_non_fillers: list[dict[str, Any]],
    tolerance_ms: int = 600,
) -> tuple[float | None, float | None, int]:
    filler_hits = [h for h in detected_hits if h.kind in ("filler", "contextual_so")]

    # Count grammatical 'so' false positives against control phrases.
    grammatical_so_fp = 0
    for ctrl in control_non_fillers:
        ctrl_tok = normalize_token(str(ctrl.get("text", "")).split()[0])
        ctrl_t = int(ctrl.get("t_ms", 0))
        if ctrl_tok != "so":
            continue
        for hit in filler_hits:
            if hit.text == "so" and abs(hit.t_ms - ctrl_t) <= tolerance_ms:
                grammatical_so_fp += 1
                break

    if not expected_fillers:
        return None, None, grammatical_so_fp

    matched_detected: set[int] = set()
    tp = 0
    for exp in expected_fillers:
        exp_text = normalize_token(str(exp.get("text", "")))
        exp_t = int(exp.get("t_ms", 0))
        best_idx: int | None = None
        best_dist = tolerance_ms + 1
        for i, hit in enumerate(filler_hits):
            if i in matched_detected:
                continue
            if _filler_matches(exp_text, normalize_token(hit.text)):
                dist = abs(hit.t_ms - exp_t)
                if dist <= tolerance_ms and dist < best_dist:
                    best_dist = dist
                    best_idx = i
        if best_idx is not None:
            matched_detected.add(best_idx)
            tp += 1

    precision = float(tp / len(filler_hits)) if filler_hits else (1.0 if not expected_fillers else 0.0)
    recall = float(tp / len(expected_fillers))
    return precision, recall, grammatical_so_fp


def _match_pauses(
    detected_pauses: list[dict[str, int]],
    expected_pauses: list[dict[str, Any]],
    start_tol_ms: int,
    dur_tol_ms: int,
) -> tuple[float | None, int, int]:
    if not expected_pauses:
        return None, 0, 0

    max_assoc_window_ms = max(start_tol_ms * 3, 750)
    candidates: list[tuple[int, int, int, int, int]] = []
    for ei, exp in enumerate(expected_pauses):
        exp_start = int(exp["start_ms"])
        exp_dur = int(exp["duration_ms"])
        for di, det in enumerate(detected_pauses):
            s_err = abs(det["start_ms"] - exp_start)
            if s_err > max_assoc_window_ms:
                continue
            d_err = abs(det["duration_ms"] - exp_dur)
            candidates.append((s_err + d_err, ei, di, s_err, d_err))

    candidates.sort(key=lambda item: item[0])
    matched_exp: set[int] = set()
    matched_det: set[int] = set()
    hits = 0
    max_start_err = 0
    max_dur_err = 0

    for _, ei, di, s_err, d_err in candidates:
        if ei in matched_exp or di in matched_det:
            continue
        matched_exp.add(ei)
        matched_det.add(di)
        max_start_err = max(max_start_err, s_err)
        max_dur_err = max(max_dur_err, d_err)
        if s_err <= start_tol_ms and d_err <= dur_tol_ms:
            hits += 1

    return float(hits / len(expected_pauses)), max_start_err, max_dur_err


def evaluate_fixture(
    fixture: dict[str, Any],
    wav_path: Path,
    gates: dict[str, Any],
    whisper_model: str | None = None,
    device: DevicePreference | str = "auto",
    hop_ms: int | None = None,
    vad_backend: VadBackendName = "auto",
    max_rtf: float = 0.50,
    stage: str = "all",
    stt_instance: ChunkedEnglishSTT | None = None,
    shared_model: Any | None = None,
) -> dict[str, Any]:
    """Stream one .wav fixture through Stage 1 (and Stage 2/3 if stage=='all') and evaluate gates."""
    window_ms = int(gates.get("rolling_window_ms", DEFAULT_EVAL_WINDOW_MS))
    frames, duration_ms = load_wav_frames(wav_path, frame_ms=DEFAULT_FRAME_MS)
    vad = VoiceActivityDetector(backend=vad_backend)
    extractor = AcousticFeatureExtractor(vad=vad, window_ms=window_ms)
    if stt_instance is not None:
        stt = stt_instance
    else:
        stt = ChunkedEnglishSTT(
            model_size=whisper_model,
            device=device,
            window_ms=window_ms,
            hop_ms=hop_ms,
            model=shared_model,
        )

    run_stage_2_3 = stage == "all"
    analyzer = RollingAnalyzer(window_ms=window_ms) if run_stage_2_3 else None
    echo_gate = HalfDuplexEchoGate(tail_guard_ms=400) if run_stage_2_3 else None
    tts = MockTTSBackend(echo_gate=echo_gate) if run_stage_2_3 else None
    policy = CoachingPolicy() if run_stage_2_3 else None

    acoustic_history: list[AcousticFeatures] = []
    metrics_history: list[DimensionMetrics] = []
    voiced_rms_win: deque[tuple[int, float]] = deque()
    gated_tts_frames: deque[tuple[int, int]] = deque()
    first_speech_ms: int | None = None
    last_speech_ms: int | None = None
    last_dsp_tick_ms = -250

    def _gated_ms_in_win(start_ms: int, end_ms: int) -> int:
        total = 0
        for t, dur in gated_tts_frames:
            ov = min(end_ms, t + dur) - max(start_ms, t)
            if ov > 0:
                total += ov
        return total

    t_wall_start = time.perf_counter()
    for frame in frames:
        if run_stage_2_3 and echo_gate is not None and echo_gate.is_mic_muted(frame.t_ms):
            gated_tts_frames.append((frame.t_ms, frame.duration_ms))
            prune_before = frame.t_ms - max(window_ms * 3, 30000)
            while gated_tts_frames and gated_tts_frames[0][0] < prune_before:
                gated_tts_frames.popleft()
        feats = extractor.process_frame(frame)
        acoustic_history.append(feats)
        if feats.is_speech:
            if first_speech_ms is None:
                first_speech_ms = frame.t_ms
            last_speech_ms = frame.t_ms + frame.duration_ms
            voiced_rms_win.append((frame.t_ms, feats.rms_dbfs))

        cutoff = frame.t_ms - window_ms
        while voiced_rms_win and voiced_rms_win[0][0] < cutoff:
            voiced_rms_win.popleft()

        if run_stage_2_3 and policy is not None:
            if (frame.t_ms - last_dsp_tick_ms) >= 250:
                last_dsp_tick_ms = frame.t_ms
                mean_rms = (
                    sum(v for _, v in voiced_rms_win) / len(voiced_rms_win)
                    if voiced_rms_win
                    else feats.rms_dbfs
                )
                policy.on_dsp_tick(
                    t_ms=frame.t_ms,
                    acoustic=feats,
                    recent_pauses=extractor.pauses,
                    voiced_rms_mean_dbfs=mean_rms,
                )
            policy.on_vad_frame(
                t_ms=frame.t_ms,
                is_speech=feats.is_speech,
                frame_duration_ms=frame.duration_ms,
                tts=tts,
            )

        tw = stt.push_frame(frame, is_speech=feats.is_speech)
        if run_stage_2_3 and tw is not None and analyzer is not None and policy is not None:
            mean_rms = (
                sum(v for _, v in voiced_rms_win) / len(voiced_rms_win)
                if voiced_rms_win
                else feats.rms_dbfs
            )
            dm = analyzer.evaluate(
                t_ms=tw.window_end_ms,
                acoustic=feats,
                transcript=tw,
                recent_pauses=extractor.pauses,
                voiced_rms_mean_dbfs=mean_rms,
                gated_tts_ms=_gated_ms_in_win(tw.window_start_ms, tw.window_end_ms),
            )
            metrics_history.append(dm)
            policy.on_hop(
                metrics=dm,
                recent_pauses=extractor.pauses,
                active_pause_ms=feats.active_pause_ms,
            )

    end_t_ms = frames[-1].t_ms + frames[-1].duration_ms if frames else 0
    final_tw = stt.flush(end_t_ms)
    if run_stage_2_3 and analyzer is not None and policy is not None and acoustic_history:
        last_feats = acoustic_history[-1]
        if not metrics_history or (end_t_ms - metrics_history[-1].t_ms) >= 500:
            mean_rms = (
                sum(v for _, v in voiced_rms_win) / len(voiced_rms_win)
                if voiced_rms_win
                else last_feats.rms_dbfs
            )
            dm = analyzer.evaluate(
                t_ms=end_t_ms,
                acoustic=last_feats,
                transcript=final_tw,
                recent_pauses=extractor.pauses,
                voiced_rms_mean_dbfs=mean_rms,
                gated_tts_ms=_gated_ms_in_win(final_tw.window_start_ms, final_tw.window_end_ms),
            )
            metrics_history.append(dm)
            policy.on_hop(
                metrics=dm,
                recent_pauses=extractor.pauses,
                active_pause_ms=last_feats.active_pause_ms,
            )
        policy.flush(t_ms=end_t_ms, tts=tts)

    wall_s = time.perf_counter() - t_wall_start

    audio_s = max(duration_ms / 1000.0, 1e-6)
    rtf = wall_s / audio_s
    dsp_times = extractor.compute_times_ms
    mean_dsp_ms = float(sum(dsp_times) / len(dsp_times)) if dsp_times else 0.0
    max_dsp_ms = float(max(dsp_times)) if dsp_times else 0.0

    all_words = stt.all_words
    word_count = len(all_words)
    speech_origin_ms = first_speech_ms if first_speech_ms is not None else (all_words[0].start_ms if all_words else 0)
    speech_end_ms = last_speech_ms if last_speech_ms is not None else (all_words[-1].end_ms if all_words else duration_ms)
    active_span_s = max((speech_end_ms - speech_origin_ms) / 1000.0, 1.0)
    measured_wpm = (word_count / active_span_s) * 60.0 if word_count > 0 else 0.0

    ref_wpm = float(fixture.get("reference_wpm", 0.0) or 0.0)
    wpm_abs_error = abs(measured_wpm - ref_wpm) if ref_wpm > 0.0 else None

    detected_pauses = [
        {"start_ms": p.start_ms, "end_ms": p.end_ms, "duration_ms": p.duration_ms}
        for p in extractor.pauses
    ]
    expected_pauses = fixture.get("expected_pauses", [])
    pause_recall, max_pause_start_err, max_pause_dur_err = _match_pauses(
        detected_pauses=detected_pauses,
        expected_pauses=expected_pauses,
        start_tol_ms=int(gates.get("pause_timestamp_tolerance_ms", 250)),
        dur_tol_ms=int(gates.get("pause_duration_tolerance_ms", 250)),
    )

    disfluencies = detect_disfluencies(all_words, utterance_start_ms=speech_origin_ms)
    filler_precision, filler_recall, grammatical_so_fp = _match_fillers(
        detected_hits=disfluencies,
        expected_fillers=fixture.get("expected_fillers", []),
        control_non_fillers=fixture.get("control_non_fillers", []),
    )

    max_pitch_std = max((f.pitch_std_semitones for f in acoustic_history), default=0.0)
    max_rms_drop = max((f.rms_drop_db for f in acoustic_history), default=0.0)

    failures: list[str] = []
    if rtf > max_rtf:
        failures.append(f"rtf={rtf:.3f} > {max_rtf:.2f}")
    max_dsp_gate = float(gates.get("max_dsp_telemetry_latency_ms", 500))
    if max_dsp_ms > max_dsp_gate:
        failures.append(f"max_dsp_ms={max_dsp_ms:.1f} > {max_dsp_gate}")

    if wpm_abs_error is not None:
        wpm_tol = float(gates.get("wpm_abs_error_max", 12.0))
        if wpm_abs_error > wpm_tol:
            failures.append(f"wpm_abs_error={wpm_abs_error:.1f} > {wpm_tol}")

    if filler_precision is not None:
        p_min = float(gates.get("filler_precision_min", 0.85))
        r_min = float(gates.get("filler_recall_min", 0.80))
        if filler_precision < p_min:
            failures.append(f"filler_precision={filler_precision:.2f} < {p_min}")
        if filler_recall is not None and filler_recall < r_min:
            failures.append(f"filler_recall={filler_recall:.2f} < {r_min}")

    so_fp_max = int(gates.get("grammatical_so_false_positive_max", 0))
    if grammatical_so_fp > so_fp_max:
        failures.append(f"grammatical_so_fp={grammatical_so_fp} > {so_fp_max}")

    if expected_pauses:
        if pause_recall is not None and pause_recall < 1.0:
            failures.append(f"pause_recall={pause_recall:.2f} < 1.0")
        p_tol = int(gates.get("pause_timestamp_tolerance_ms", 250))
        d_tol = int(gates.get("pause_duration_tolerance_ms", 250))
        if max_pause_start_err > p_tol:
            failures.append(f"pause_start_err={max_pause_start_err}ms > {p_tol}ms")
        if max_pause_dur_err > d_tol:
            failures.append(f"pause_dur_err={max_pause_dur_err}ms > {d_tol}ms")

    max_halluc = fixture.get("max_whisper_hallucinations")
    if max_halluc is not None and word_count > int(max_halluc):
        failures.append(f"word_count={word_count} > {max_halluc}")

    alert_failures: list[str] = []
    mean_analysis_ms = 0.0
    max_analysis_ms = 0.0
    alerts: list[FeedbackEvent] = []
    alert_dims: list[str] = []
    overall_score: float | None = None
    ttfa_candidate_ms: int | None = None
    ttfa_spoken_ms: int | None = None

    if run_stage_2_3 and analyzer is not None and policy is not None:
        a_times = analyzer.compute_times_ms
        mean_analysis_ms = float(sum(a_times) / len(a_times)) if a_times else 0.0
        max_analysis_ms = float(max(a_times)) if a_times else 0.0
        alerts = list(policy.delivered_events)
        alert_dims = sorted({a.dimension for a in alerts})
        score_obj = compute_session_score(end_t_ms, duration_ms, metrics_history, alerts)
        overall_score = score_obj.overall_score_0_100

        max_analysis_gate = float(gates.get("max_analysis_latency_ms", 50))
        if max_analysis_ms > max_analysis_gate:
            alert_failures.append(f"max_analysis_ms={max_analysis_ms:.2f} > {max_analysis_gate}")

        min_alerts = fixture.get("min_alerts")
        max_alerts = fixture.get("max_alerts")
        if min_alerts is not None and len(alerts) < int(min_alerts):
            alert_failures.append(f"alerts={len(alerts)} < min_alerts={min_alerts}")
        if max_alerts is not None and len(alerts) > int(max_alerts):
            alert_failures.append(f"alerts={len(alerts)} > max_alerts={max_alerts}")

        expected_dims = list(fixture.get("expected_alert_dimensions", []))
        for dim in expected_dims:
            if dim not in alert_dims:
                alert_failures.append(f"missing_alert_dim={dim} (got={alert_dims})")

        fx_id = str(fixture.get("id", ""))
        if fx_id in FAULT_ONSET_MS and expected_dims:
            onset_ms = int(fixture.get("fault_onset_ms", FAULT_ONSET_MS[fx_id]))
            matched = [a for a in alerts if a.dimension in expected_dims]
            if matched:
                first_ev = matched[0]
                ttfa_candidate_ms = max(0, int(first_ev.t_ms) - onset_ms)
                spoken_t = int(first_ev.spoken_at_ms if first_ev.spoken_at_ms is not None else first_ev.t_ms)
                ttfa_spoken_ms = max(0, spoken_t - onset_ms)
                ttfa_ceiling = int(
                    fixture.get("max_ttfa_ms", gates.get("max_ttfa_ms_by_fixture", {}).get(fx_id, DEFAULT_TTFA_CEILINGS_MS[fx_id]))
                )
                if ttfa_spoken_ms > ttfa_ceiling:
                    alert_failures.append(f"ttfa_spoken_ms={ttfa_spoken_ms} > {ttfa_ceiling}")

    stage1_passed = len(failures) == 0
    alert_gate_passed = len(alert_failures) == 0 if run_stage_2_3 else True
    all_failures = failures + alert_failures

    return {
        "id": fixture["id"],
        "filename": fixture["filename"],
        "duration_ms": duration_ms,
        "vad_backend": vad.backend_name,
        "whisper_model": stt.model_size,
        "device": stt.resolved_device,
        "whisper_decode_calls": stt.decode_calls,
        "word_count": word_count,
        "measured_wpm": round(measured_wpm, 2),
        "reference_wpm": ref_wpm,
        "wpm_abs_error": round(wpm_abs_error, 2) if wpm_abs_error is not None else None,
        "filler_precision": round(filler_precision, 3) if filler_precision is not None else None,
        "filler_recall": round(filler_recall, 3) if filler_recall is not None else None,
        "grammatical_so_fp": grammatical_so_fp,
        "detected_pauses": detected_pauses,
        "pause_recall": pause_recall,
        "max_pause_start_error_ms": max_pause_start_err,
        "max_pause_duration_error_ms": max_pause_dur_err,
        "max_pitch_std_semitones": round(max_pitch_std, 3),
        "max_rms_drop_db": round(max_rms_drop, 3),
        "mean_dsp_ms": round(mean_dsp_ms, 3),
        "max_dsp_ms": round(max_dsp_ms, 3),
        "mean_analysis_ms": round(mean_analysis_ms, 3),
        "max_analysis_ms": round(max_analysis_ms, 3),
        "ttfa_candidate_ms": ttfa_candidate_ms,
        "ttfa_spoken_ms": ttfa_spoken_ms,
        "rtf": round(rtf, 4),
        "alerts": [a.to_dict() for a in alerts],
        "alert_count": len(alerts),
        "alert_dimensions": alert_dims,
        "expected_alert_dimensions": list(fixture.get("expected_alert_dimensions", [])),
        "overall_score_0_100": overall_score,
        "stage2_3_alert_gates": "evaluated" if run_stage_2_3 else "pending_stage_2_3",
        "stage1_passed": stage1_passed,
        "alert_gate_passed": alert_gate_passed,
        "passed": stage1_passed and alert_gate_passed,
        "failures": all_failures,
        "alert_failures": alert_failures,
    }


def _format_table(results: list[dict[str, Any]]) -> str:
    header = (
        f"{'Fixture':<16} | {'Dur(s)':>6} | {'WPM':>6} | {'Fill P/R':>9} | "
        f"{'SoFP':>4} | {'PauseErr':>8} | {'DSP(ms)':>8} | {'RTF':>6} | {'Status'}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        dur_s = f"{r['duration_ms'] / 1000.0:.1f}"
        wpm = f"{r['measured_wpm']:.1f}"
        if r["filler_precision"] is not None and r["filler_recall"] is not None:
            fill_pr = f"{r['filler_precision']:.2f}/{r['filler_recall']:.2f}"
        else:
            fill_pr = "n/a"
        pause_err = (
            f"{max(r['max_pause_start_error_ms'], r['max_pause_duration_error_ms'])}ms"
            if r["pause_recall"] is not None
            else "n/a"
        )
        dsp_str = f"{r['mean_dsp_ms']:.2f}"
        rtf_str = f"{r['rtf']:.3f}"
        status = "PASS" if r["stage1_passed"] else f"FAIL ({'; '.join(r['failures'])})"
        lines.append(
            f"{r['id']:<16} | {dur_s:>6} | {wpm:>6} | {fill_pr:>9} | "
            f"{r['grammatical_so_fp']:>4} | {pause_err:>8} | {dsp_str:>8} | {rtf_str:>6} | {status}"
        )
    return "\n".join(lines)


def _format_alert_matrix(results: list[dict[str, Any]]) -> str:
    header = (
        f"{'Fixture':<16} | {'Alerts':>6} | {'Alert Dims':<14} | {'Expected Dims':<14} | "
        f"{'TTFA(ms)':>10} | {'Anal(ms)':>8} | {'RTF':>6} | {'Score':>5} | {'Alert Gate'}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        got_dims = ",".join(r["alert_dimensions"]) if r["alert_dimensions"] else "none"
        exp_dims = ",".join(r["expected_alert_dimensions"]) if r["expected_alert_dimensions"] else "none"
        ttfa_s = r.get("ttfa_spoken_ms")
        ttfa_c = r.get("ttfa_candidate_ms")
        ttfa_str = f"{ttfa_c}/{ttfa_s}" if ttfa_s is not None else "n/a"
        anal_str = f"{r['max_analysis_ms']:.2f}"
        rtf_str = f"{r['rtf']:.3f}"
        score_str = f"{r['overall_score_0_100']:.1f}" if r["overall_score_0_100"] is not None else "n/a"
        reasons = "; ".join(a["reason_code"] for a in r["alerts"])
        if r["alert_gate_passed"]:
            gate_str = f"PASS ({reasons})" if reasons else "PASS"
        else:
            gate_str = f"FAIL ({'; '.join(r['alert_failures'])})"
        lines.append(
            f"{r['id']:<16} | {r['alert_count']:>6} | {got_dims:<14} | {exp_dims:<14} | "
            f"{ttfa_str:>10} | {anal_str:>8} | {rtf_str:>6} | {score_str:>5} | {gate_str}"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 offline .wav evaluation against manifest acceptance gates."
    )
    parser.add_argument(
        "--manifest",
        default="audio/eval/fixtures/manifest.template.json",
        help="Path to fixture manifest JSON.",
    )
    parser.add_argument(
        "--fixtures-dir",
        default="audio/eval/fixtures",
        help="Directory containing 16 kHz mono PCM .wav fixtures.",
    )
    parser.add_argument(
        "--output",
        default="outputs/audio_eval_report.json",
        help="Destination JSON report path.",
    )
    parser.add_argument(
        "--whisper-model",
        default=None,
        help="faster-whisper English model size (default: tiny.en on CPU, small.en on CUDA).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device tiering: auto, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--vad-backend",
        choices=["auto", "silero", "energy"],
        default="auto",
        help="VAD backend to evaluate (default: auto).",
    )
    parser.add_argument(
        "--max-rtf",
        type=float,
        default=0.50,
        help="Hard CPU Real-Time Factor ceiling (default: 0.50).",
    )
    parser.add_argument(
        "--stage",
        choices=["1", "all"],
        default="all",
        help="Pipeline stages to evaluate: '1' (features only) or 'all' (Stages 1->2->3).",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort on first fixture gate failure.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"ERROR: Manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: Failed to parse manifest {manifest_path}: {exc}", file=sys.stderr)
        return 2

    gates = manifest.get("acceptance_gates", {})
    fixtures = manifest.get("fixtures", [])
    fixtures_dir = Path(args.fixtures_dir)

    shared_model = None
    resolved_device = "cpu"
    resolved_model = args.whisper_model or "tiny.en"
    resolved_hop_ms = 2000
    if fixtures:
        from faster_whisper import WhisperModel

        (
            resolved_device,
            resolved_model,
            resolved_ct,
            resolved_threads,
            resolved_hop_ms,
            shared_model,
        ) = resolve_stt_runtime(device=args.device, model_size=args.whisper_model)
        if shared_model is None:
            shared_model = WhisperModel(
                resolved_model,
                device=resolved_device,
                compute_type=resolved_ct,
                cpu_threads=resolved_threads,
            )

    results: list[dict[str, Any]] = []
    for fixture in fixtures:
        wav_path = fixtures_dir / fixture["filename"]
        try:
            res = evaluate_fixture(
                fixture=fixture,
                wav_path=wav_path,
                gates=gates,
                whisper_model=resolved_model,
                device=resolved_device,
                hop_ms=resolved_hop_ms,
                vad_backend=args.vad_backend,
                max_rtf=args.max_rtf,
                stage=args.stage,
                shared_model=shared_model,
            )
        except (FileNotFoundError, ValueError, wave.Error) as exc:
            print(f"ERROR: Invalid or missing WAV fixture '{wav_path}': {exc}", file=sys.stderr)
            return 2

        results.append(res)
        if args.fail_fast and not res["passed"]:
            break

    all_passed = all(r["passed"] for r in results)
    alert_matrix_passed = all(r["alert_gate_passed"] for r in results)
    report = {
        "manifest": str(manifest_path),
        "device": resolved_device,
        "whisper_model": resolved_model,
        "hop_ms": resolved_hop_ms,
        "vad_backend": args.vad_backend,
        "stage": args.stage,
        "max_rtf": args.max_rtf,
        "all_passed": all_passed,
        "alert_matrix_passed": alert_matrix_passed,
        "results": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== STAGE 1 FEATURE METRICS ===")
    print(_format_table(results))
    if args.stage == "all":
        print("\n=== END-TO-END ALERT MATRIX (STAGES 1 -> 2 -> 3) ===")
        print(_format_alert_matrix(results))
    print(
        f"\nReport written to {out_path} | alert_matrix_passed={alert_matrix_passed} | all_passed={all_passed}"
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
