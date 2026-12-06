"""Calibrated 3D gaze & personal-relative expression tracker for the web bridge.

Reads raw MediaPipe output (mp_result) directly without modifying video/.
Fixes two real-world issues observed during live testing:
1. 3D eye-contact detection (horizontal + vertical + off-frame) using
   MediaPipe eyeLook* blendshapes + head yaw/pitch relative to personal eye-line.
2. Fast personal resting expression calibration (>= 8 frames / ~3-5s) so a
   natural resting face is never falsely flagged as 100% distress.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np


def _clamp(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


def _trimmed_stats(values: list[float], default_mean: float, default_spread: float) -> tuple[float, float]:
    """Compute robust median + trimmed std (ignoring top 10% blinks/glitches)."""
    if not values:
        return default_mean, default_spread
    arr = np.sort(np.asarray(values, dtype=float))
    trim_n = max(1, int(len(arr) * 0.9))
    trimmed = arr[:trim_n]
    med = float(np.median(trimmed))
    spread = float(np.std(trimmed))
    return med, max(0.015, spread)


class CalibratedSignalTracker:
    """Personal-baseline 3D gaze and expression tracker with speaking-only gating."""

    MIN_CALIBRATION_FRAMES = 8

    # Gaze thresholds relative to calibrated personal eye-line
    YAW_DELTA_DEG = 12.0
    PITCH_DELTA_DEG = 11.0
    GAZE_X_DELTA = 0.16
    EYE_LOOK_SIDE_DELTA = 0.20
    EYE_LOOK_DOWN_DELTA = 0.22
    EYE_LOOK_UP_DELTA = 0.22
    EYE_LOOK_DOWN_ABS = 0.56
    EYE_LOOK_UP_ABS = 0.52

    GAZE_MIN_AWAY_S = 0.8
    OFF_FRAME_MIN_AWAY_S = 1.0

    # Expression smoothing & hysteresis
    STATE_EMA = 0.28
    DISTRESS_EMA = 0.35
    DRIFT_EMA = 0.005

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.calibrating = True
        self.adapted = False
        self.auto_calibrate_frames: int | None = None
        self.events: list[dict[str, Any]] = []
        self._samples: dict[str, list[float]] = {
            "yaw": [],
            "pitch": [],
            "gaze_x": [],
            "look_left": [],
            "look_right": [],
            "look_down": [],
            "look_up": [],
            "strain": [],
            "smile": [],
        }
        self.baseline: dict[str, float] = {
            "yaw": 0.0,
            "pitch": 0.0,
            "gaze_x": 0.0,
            "look_left": 0.10,
            "look_right": 0.10,
            "look_down": 0.22,
            "look_up": 0.10,
            "strain": 0.22,
            "smile": 0.08,
            "distress_on": 0.13,
            "escalate_at": 0.24,
            "smile_on": 0.16,
        }
        self._expr_ema = {"smile": 0.0, "distress": 0.0, "neutral": 1.0}
        self._expr_state = "neutral"
        self._away_since_ms: int | None = None
        self._away_dirs: list[str] = []
        self._away_yaws: list[float] = []
        self._away_pitches: list[float] = []
        self._last_gaze: dict[str, Any] | None = None
        self._last_expr: dict[str, Any] | None = None

    @staticmethod
    def extract_raw_metrics(mp_result: dict[str, Any] | None) -> dict[str, Any] | None:
        """Extract raw gaze + blendshape metrics from MediaPipeFaceDetector output."""
        if mp_result is None:
            return None

        bs = mp_result.get("blendshapes") or {}
        yaw = mp_result.get("head_yaw_deg")
        pitch = mp_result.get("head_pitch_deg")
        gaze_x = mp_result.get("gaze_x")

        # Note: frames from webcam/browser are mirrored horizontally.
        look_left = (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0)) * 0.5
        look_right = (bs.get("eyeLookInLeft", 0.0) + bs.get("eyeLookOutRight", 0.0)) * 0.5
        look_down = (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0)) * 0.5
        look_up = (bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0)) * 0.5

        smile = mp_result.get("smile")
        tension = mp_result.get("tension")
        brow = mp_result.get("brow_stress")
        strain = None
        if tension is not None:
            strain = max(tension, 0.55 * brow + 0.45 * tension) if brow is not None else tension

        return {
            "yaw": float(yaw) if yaw is not None else 0.0,
            "pitch": float(pitch) if pitch is not None else 0.0,
            "gaze_x": float(gaze_x) if gaze_x is not None else 0.0,
            "look_left": float(look_left),
            "look_right": float(look_right),
            "look_down": float(look_down),
            "look_up": float(look_up),
            "smile": float(smile) if smile is not None else None,
            "strain": float(strain) if strain is not None else None,
            "brow_stress": float(brow) if brow is not None else None,
            "pose_ok": bool(mp_result.get("pose_ok", True)),
        }

    def end_calibration(self) -> dict[str, Any]:
        """Finalize personal gaze & expression baseline from collected samples."""
        if not self.calibrating:
            return {"adapted": self.adapted, "frames": len(self._samples["strain"]), "baseline": dict(self.baseline)}

        n = len(self._samples["yaw"])
        if n >= self.MIN_CALIBRATION_FRAMES:
            for key in ("yaw", "pitch", "gaze_x", "look_left", "look_right", "look_down", "look_up"):
                med, _ = _trimmed_stats(self._samples[key], self.baseline[key], 0.02)
                self.baseline[key] = round(med, 4)

            rest_strain, strain_spread = _trimmed_stats(self._samples["strain"], 0.22, 0.03)
            rest_smile, smile_spread = _trimmed_stats(self._samples["smile"], 0.08, 0.03)
            distress_on = _clamp(max(0.11, 2.4 * strain_spread), 0.11, 0.24)
            escalate_at = _clamp(distress_on * 1.7, 0.22, 0.38)
            smile_on = _clamp(max(0.14, 2.2 * smile_spread), 0.14, 0.30)

            self.baseline.update(
                {
                    "strain": round(rest_strain, 4),
                    "smile": round(rest_smile, 4),
                    "distress_on": round(distress_on, 4),
                    "escalate_at": round(escalate_at, 4),
                    "smile_on": round(smile_on, 4),
                }
            )
            self.adapted = True
        else:
            self.adapted = False

        self.calibrating = False
        self._expr_ema = {"smile": 0.0, "distress": 0.0, "neutral": 1.0}
        self._expr_state = "neutral"
        self.events.append(
            {
                "t_ms": 0,
                "type": "calibration_complete",
                "value": {
                    "adapted": self.adapted,
                    "frames": n,
                    "baseline": dict(self.baseline),
                },
                "source": "video",
            }
        )
        return {"adapted": self.adapted, "frames": n, "baseline": dict(self.baseline)}

    def _classify_gaze(self, metrics: dict[str, Any] | None) -> dict[str, Any]:
        """Classify 3D eye contact relative to calibrated eye-line."""
        if metrics is None:
            return {
                "away": True,
                "direction": "off-frame",
                "gaze_x": None,
                "head_yaw_deg": None,
                "head_pitch_deg": None,
            }

        b = self.baseline
        dyaw = metrics["yaw"] - b["yaw"]
        dpitch = metrics["pitch"] - b["pitch"]
        dgx = metrics["gaze_x"] - b["gaze_x"]
        d_left = metrics["look_left"] - b["look_left"]
        d_right = metrics["look_right"] - b["look_right"]
        d_down = metrics["look_down"] - b["look_down"]
        d_up = metrics["look_up"] - b["look_up"]

        scores: dict[str, float] = {}
        if dyaw < -self.YAW_DELTA_DEG or d_left > self.EYE_LOOK_SIDE_DELTA or dgx < -self.GAZE_X_DELTA:
            scores["left"] = max(
                abs(dyaw) / self.YAW_DELTA_DEG,
                d_left / self.EYE_LOOK_SIDE_DELTA,
                abs(dgx) / self.GAZE_X_DELTA,
            )
        if dyaw > self.YAW_DELTA_DEG or d_right > self.EYE_LOOK_SIDE_DELTA or dgx > self.GAZE_X_DELTA:
            scores["right"] = max(
                abs(dyaw) / self.YAW_DELTA_DEG,
                d_right / self.EYE_LOOK_SIDE_DELTA,
                abs(dgx) / self.GAZE_X_DELTA,
            )
        if dpitch < -self.PITCH_DELTA_DEG or d_down > self.EYE_LOOK_DOWN_DELTA or metrics["look_down"] > self.EYE_LOOK_DOWN_ABS:
            scores["down"] = max(
                max(0.0, -dpitch) / self.PITCH_DELTA_DEG,
                d_down / self.EYE_LOOK_DOWN_DELTA,
                metrics["look_down"] / self.EYE_LOOK_DOWN_ABS,
            )
        if dpitch > self.PITCH_DELTA_DEG or d_up > self.EYE_LOOK_UP_DELTA or metrics["look_up"] > self.EYE_LOOK_UP_ABS:
            scores["up"] = max(
                max(0.0, dpitch) / self.PITCH_DELTA_DEG,
                d_up / self.EYE_LOOK_UP_DELTA,
                metrics["look_up"] / self.EYE_LOOK_UP_ABS,
            )

        away = bool(scores)
        direction = max(scores, key=scores.get) if scores else "center"

        return {
            "away": away,
            "direction": direction,
            "gaze_x": round(metrics["gaze_x"], 3),
            "head_yaw_deg": round(metrics["yaw"], 1),
            "head_pitch_deg": round(metrics["pitch"], 1),
            "yaw_delta": round(dyaw, 1),
            "pitch_delta": round(dpitch, 1),
            "look_down": round(metrics["look_down"], 3),
        }

    def _update_expression(self, metrics: dict[str, Any] | None) -> dict[str, Any]:
        """Update personal-relative 3-channel expression state with hysteresis."""
        if metrics is None or metrics["smile"] is None or metrics["strain"] is None:
            return {
                "state": self._expr_state,
                "smile": round(self._expr_ema["smile"], 3),
                "distress": round(self._expr_ema["distress"], 3),
                "neutral": round(self._expr_ema["neutral"], 3),
                "escalated": False,
                "pose_reliable": False,
                "adapted": self.adapted,
                "calibrating": self.calibrating,
                "engine": "mediapipe_calibrated",
            }

        if not metrics["pose_ok"]:
            return {
                "state": self._expr_state,
                "smile": None,
                "distress": None,
                "neutral": None,
                "escalated": False,
                "pose_reliable": False,
                "adapted": self.adapted,
                "calibrating": self.calibrating,
                "engine": "mediapipe_calibrated",
            }

        b = self.baseline
        smile_delta = max(0.0, metrics["smile"] - b["smile"])
        distress_delta = max(0.0, metrics["strain"] - b["strain"])

        s = self._expr_ema
        s["smile"] = (1 - self.STATE_EMA) * s["smile"] + self.STATE_EMA * smile_delta
        s["distress"] = (1 - self.DISTRESS_EMA) * s["distress"] + self.DISTRESS_EMA * distress_delta
        s["neutral"] = max(0.0, 1.0 - s["smile"] - s["distress"])

        smile_on = b["smile_on"]
        distress_on = b["distress_on"]
        escalate_at = b["escalate_at"]
        prev = self._expr_state

        if prev == "smile":
            if s["smile"] < smile_on * 0.6 and s["distress"] < distress_on * 0.6:
                state = "neutral"
            elif s["distress"] >= distress_on and s["distress"] >= s["smile"]:
                state = "distress"
            else:
                state = "smile"
        elif prev == "distress":
            if s["distress"] < distress_on * 0.6:
                state = "neutral" if s["smile"] < smile_on else "smile"
            else:
                state = "distress"
        else:
            if s["smile"] >= smile_on and s["smile"] > s["distress"]:
                state = "smile"
            elif s["distress"] >= distress_on:
                state = "distress"
            else:
                state = "neutral"

        self._expr_state = state
        escalated = s["distress"] >= escalate_at

        # Slowly absorb minor lighting/posture drift only during calm neutral moments.
        if not self.calibrating and self.adapted and state == "neutral":
            b["strain"] = (1 - self.DRIFT_EMA) * b["strain"] + self.DRIFT_EMA * metrics["strain"]
            b["smile"] = (1 - self.DRIFT_EMA) * b["smile"] + self.DRIFT_EMA * metrics["smile"]

        return {
            "state": state,
            "smile": round(s["smile"], 3),
            "distress": round(s["distress"], 3),
            "neutral": round(s["neutral"], 3),
            "escalated": bool(escalated),
            "pose_reliable": True,
            "adapted": self.adapted,
            "calibrating": self.calibrating,
            "engine": "mediapipe_calibrated",
        }

    def _flush_away_span(self, t_ms: int) -> None:
        """Emit a looking_away event if an active away span meets the minimum duration."""
        if self._away_since_ms is None:
            return
        dur_s = (t_ms - self._away_since_ms) / 1000.0
        dominant_dir = Counter(self._away_dirs).most_common(1)[0][0] if self._away_dirs else "away"
        min_s = self.OFF_FRAME_MIN_AWAY_S if dominant_dir == "off-frame" else self.GAZE_MIN_AWAY_S
        if dur_s >= min_s:
            avg_yaw = round(sum(self._away_yaws) / len(self._away_yaws), 1) if self._away_yaws else None
            avg_pitch = round(sum(self._away_pitches) / len(self._away_pitches), 1) if self._away_pitches else None
            self.events.append(
                {
                    "t_ms": int(t_ms),
                    "type": "looking_away",
                    "value": {
                        "duration_s": round(dur_s, 2),
                        "direction": dominant_dir,
                        "head_yaw_deg": avg_yaw,
                        "head_pitch_deg": avg_pitch,
                    },
                    "source": "video",
                }
            )
        self._away_since_ms = None
        self._away_dirs = []
        self._away_yaws = []
        self._away_pitches = []

    def observe(self, mp_result: dict[str, Any] | None, t_ms: int, observing: bool = True) -> dict[str, Any]:
        """Process one frame; record interview events only when not calibrating and observing=True."""
        metrics = self.extract_raw_metrics(mp_result)

        if self.calibrating:
            if metrics is not None:
                for key in ("yaw", "pitch", "gaze_x", "look_left", "look_right", "look_down", "look_up"):
                    self._samples[key].append(metrics[key])
                if metrics["smile"] is not None:
                    self._samples["smile"].append(metrics["smile"])
                if metrics["strain"] is not None:
                    self._samples["strain"].append(metrics["strain"])

            if (
                self.auto_calibrate_frames is not None
                and len(self._samples["yaw"]) >= self.auto_calibrate_frames
            ):
                self.end_calibration()
                # Fall through to active observation below once auto-calibrated.
            else:
                gaze = self._classify_gaze(metrics)
                gaze["calibrating"] = True
                gaze["away_duration_s"] = 0.0
                expr = {
                    "state": "neutral",
                    "smile": 0.0,
                    "distress": 0.0,
                    "neutral": 1.0,
                    "escalated": False,
                    "adapted": False,
                    "calibrating": True,
                    "engine": "mediapipe_calibrated",
                }
                self._last_gaze = gaze
                self._last_expr = expr
                return {
                    "calibrating": True,
                    "adapted": False,
                    "samples": len(self._samples["yaw"]),
                    "face_detected": metrics is not None,
                    "gaze": gaze,
                    "expression": expr,
                }

        gaze = self._classify_gaze(metrics)
        expr = self._update_expression(metrics)

        if not observing:
            self._away_since_ms = None
            self._away_dirs = []
            self._away_yaws = []
            self._away_pitches = []
            gaze["calibrating"] = False
            gaze["away_duration_s"] = 0.0
            self._last_gaze = gaze
            self._last_expr = expr
            return {
                "calibrating": False,
                "adapted": self.adapted,
                "samples": len(self._samples["yaw"]),
                "face_detected": metrics is not None,
                "gaze": gaze,
                "expression": expr,
            }

        if gaze["away"]:
            if self._away_since_ms is None:
                self._away_since_ms = int(t_ms)
            self._away_dirs.append(gaze["direction"])
            if gaze.get("head_yaw_deg") is not None:
                self._away_yaws.append(float(gaze["head_yaw_deg"]))
            if gaze.get("head_pitch_deg") is not None:
                self._away_pitches.append(float(gaze["head_pitch_deg"]))
            away_dur_s = round((int(t_ms) - self._away_since_ms) / 1000.0, 2)
        else:
            self._flush_away_span(int(t_ms))
            away_dur_s = 0.0

        gaze["calibrating"] = False
        gaze["away_duration_s"] = away_dur_s
        gaze["engine"] = "mediapipe_calibrated"

        self.events.append({"t_ms": int(t_ms), "type": "gaze_state", "value": dict(gaze), "source": "video"})
        self.events.append({"t_ms": int(t_ms), "type": "expression_state", "value": dict(expr), "source": "video"})

        self._last_gaze = gaze
        self._last_expr = expr
        return {
            "calibrating": False,
            "adapted": self.adapted,
            "samples": len(self._samples["yaw"]),
            "face_detected": metrics is not None,
            "gaze": gaze,
            "expression": expr,
        }

    def finalize(self, t_ms: int) -> None:
        """Close any trailing off-camera gaze span at session end."""
        if not self.calibrating:
            self._flush_away_span(int(t_ms))
