"""Real-time video interview coach.

Usage:
    python video/main.py                 # camera
    python video/main.py --input path\to\video.mp4
    python video/main.py --outfit-only   # single-shot outfit check + rating report

Output:
    outputs/video_features.json  list of {t_ms, type, value, source: "video"} events
    outputs/video_feedback.json  coaching tips + rating report (charisma/confidence/...)
"""
import argparse
import io
import json
import os
import sys

# Windows console (cp1252) can't render em-dashes/Unicode in coaching tips
# — prints show '???'. Force UTF-8 stdout.
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from detectors import (BASELINE_WINDOW_S, Baseline, VideoPipeline)
from coach import FeedbackEngine, RatingAggregator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "outputs")

CALIBRATE_PROMPT = (
    "Calibration: hold your natural look for %d seconds...\n" % BASELINE_WINDOW_S
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=0, help="camera index (0) or video file path")
    ap.add_argument("--outfit-only", action="store_true",
                    help="grab one frame, rate outfit, exit")
    ap.add_argument("--no-window", action="store_true", help="headless run")
    ap.add_argument("--no-voice", action="store_true",
                    help="disable microphone monitoring")
    ap.add_argument("--display-size", type=int, default=1080,
                    help="target display height in px (window is upscaled to fit)")
    ap.add_argument("--calibration-seconds", type=float, default=BASELINE_WINDOW_S)
    return ap.parse_args()


def open_capture(src):
    try:
        src_i = int(src)
    except (TypeError, ValueError):
        src_i = src
    cap = cv2.VideoCapture(src_i)
    if not cap.isOpened():
        print("Error: could not open input:", src)
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    return cap


def largest_face(cascade, gray):
    faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


# ---------------------------------------------------------------------------
# HUD text rendering. Uses a real TrueType font (Segoe UI / Arial) via PIL
# when available — far more readable and professional than OpenCV's tiny
# Hershey bitmap font. Falls back to a larger Hershey size if PIL is missing.
# ---------------------------------------------------------------------------
from PIL import Image, ImageDraw, ImageFont

_font_cache = {}

def _get_font(size):
    if size in _font_cache:
        return _font_cache[size]
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ]
    font = None
    for path in candidates:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    _font_cache[size] = font
    return font

def draw_text(frame, text, xy, size=18, color=(255, 255, 255), bold=False):
    """Draw anti-aliased TrueType text onto a BGR OpenCV frame."""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    path = None
    f = _get_font(size)
    # bold variant if available
    if bold:
        for p in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"):
            if os.path.exists(p):
                try:
                    f = ImageFont.truetype(p, size)
                    break
                except Exception:
                    pass
    draw.text(xy, text, font=f, fill=color)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def draw_state_bars(frame, x, y, state):
    """Smile / Distress / Neutral bars with the active state highlighted."""
    colors = {"smile": (80, 200, 80), "distress": (60, 60, 230), "neutral": (180, 180, 180)}
    order = ["smile", "distress", "neutral"]
    for i, name in enumerate(order):
        yy = y + i * 24
        val = state.get(name, 0.0) if state else 0.0
        val = 0.0 if val is None else float(val)
        active = state is not None and state.get("state") == name
        color = colors[name] if active else (120, 120, 120)
        bar_w = int(val * 100)
        cv2.rectangle(frame, (x + 78, yy - 7), (x + 78 + bar_w, yy + 4), color, -1)
        if name == "distress" and state is not None and state.get("escalated"):
            cv2.rectangle(frame, (x + 78, yy - 9), (x + 78 + bar_w + 2, yy + 6),
                          (0, 0, 255), 2)
        label = name.capitalize() + (" *" if active else "")
        frame = draw_text(frame, label, (x + 6, yy - 8), size=12,
                          color=(255, 255, 255) if active else (200, 200, 200))
    return frame


def draw_hud(frame, pipeline, coach, calibrating, face, outfit, modes=None,
             outfit_countdown=None):
    overlay = frame.copy()
    if modes is not None and modes.minimal:
        # distraction-free: only status + expression bars + nudge banner
        cv2.rectangle(overlay, (0, 0), (200, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        status = "CALIBRATING" if calibrating else "LIVE (minimal - M for full)"
        frame = draw_text(frame, status, (8, 8), size=14,
                          color=(0, 200, 255) if calibrating else (80, 255, 120), bold=True)
        latest = {}
        for e in pipeline.events[-40:]:
            latest[e["type"]] = e["value"]
        frame = draw_state_bars(frame, 0, 36, latest.get("expression_state"))
        if coach.nudges:
            n = coach.nudges[-1]
            bh = 34
            by = frame.shape[0] - bh - 8
            color = (60, 60, 230) if n["severity"] >= 0.6 else (60, 140, 80)
            cv2.rectangle(frame, (0, by), (frame.shape[1], by + bh), color, -1)
            frame = draw_text(frame, n["message"][:70], (10, by + 7), size=14,
                              color=(255, 255, 255), bold=True)
        return frame

    latest = {}
    for e in pipeline.events[-40:]:
        latest[e["type"]] = e["value"]
    es = latest.get("expression_state", {})
    distressed = es.get("state") == "distress"
    escalated = bool(es.get("escalated"))
    lines = []
    if modes is None or modes.expression:
        if "expression_professionalism" in latest:
            v = latest["expression_professionalism"]
            lines.append(("Expr: %+.2f" % v["score"], (255, 255, 255)))
    if modes is None or modes.gaze:
        if "gaze_state" in latest:
            g = latest["gaze_state"]
            yaw = g.get("head_yaw_deg")
            lines.append(("Gaze: %s%s" % ("AWAY" if g["away"] else "OK",
                                          " %+.0f°" % yaw if yaw is not None else ""),
                          (255, 255, 255) if not g["away"] else (60, 160, 255)))
    if modes is None or modes.distress:
        if "distress_level" in latest:
            v = latest["distress_level"]
            lines.append(("Distress: %s" % v["z"], (255, 255, 255)))
    if modes is None or modes.voice:
        if "voice_state" in latest:
            v = latest["voice_state"]
            lines.append(("Voice: %s  %.1f/s  p%s"
                          % (v.get("energy_ratio"), v.get("pace_peaks_per_s") or 0,
                             v.get("recent_pauses_10s")), (255, 255, 255)))
    if modes is None or modes.outfit:
        in_focus = isinstance(outfit_countdown, int) and outfit_countdown > 0
        if outfit:
            g = (outfit.get("garment") or {})
            if g.get("label"):
                lines.append(("Wearing: %s" % g["label"], (120, 220, 120)))
            if in_focus:
                # full outfit breakdown, shown only during the 10 s window.
                # Values are bolded white; good readings green, warnings orange.
                OK, WARN = (120, 220, 120), (255, 170, 90)
                cm, fm = outfit["color_match"], outfit.get("formality", 0)
                lines.append(("Outfit color  %d/100" % cm,
                              OK if cm >= 70 else WARN))
                lines.append(("Formality    %d/100" % fm,
                              OK if 55 <= fm < 88 else WARN))
                lines.append(("Aura         %s" % outfit["aura"]["label"].title(),
                              (220, 220, 220)))
                gm = outfit.get("grooming") or {}
                if gm.get("hair_tidy") is not None:
                    lines.append(("Hair         %s" % ("tidy" if gm["hair_tidy"] else "messy"),
                                  OK if gm["hair_tidy"] else WARN))
                if gm.get("shine_ratio") is not None:
                    lines.append(("Shine        %d%%" % round(gm["shine_ratio"] * 100),
                                  OK if gm["shine_ratio"] <= 0.10 else WARN))
                if gm.get("skin_evenness") is not None:
                    ev = int(gm["skin_evenness"] * 100)
                    lines.append(("Skin even    %d%%" % ev,
                                  OK if ev >= 55 else WARN))
            else:
                # window over: collapse to a one-line summary
                lines.append(("Outfit: %d  %s" % (outfit["color_match"],
                                                  outfit["aura"]["label"].title()),
                              (255, 255, 255)))
        if modes is not None and modes.outfit:
            if outfit_countdown == "checking":
                lines.append(("Outfit: capturing...", (120, 220, 255)))
            elif in_focus:
                lines.append(("Facial tips paused (outfit focus)",
                              (170, 170, 170)))
            else:
                lines.append(("Press 4 = outfit check", (170, 170, 170)))

    # panel size grows with actual content so nothing overflows the box
    # outfit-focus mode: hide the smile/distress/neutral bars (outfit focus),
    # and draw the outfit detail lines larger for readability
    in_focus = isinstance(outfit_countdown, int) and outfit_countdown > 0
    y0 = 38
    n_lines = len(lines)
    detail_line_h = 26 if (modes is not None and modes.outfit and in_focus) else 20
    detail_size = 16 if (modes is not None and modes.outfit and in_focus) else 13
    bars_h = 0 if (modes is not None and modes.outfit and in_focus) else 3 * 24 + 8
    panel_h = y0 + n_lines * detail_line_h + 14 + bars_h
    panel_w = max(200, 14 + max((len(ln) for ln, _ in lines), default=10) * 8)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    status = "CALIBRATING" if calibrating else "LIVE"
    frame = draw_text(frame, status, (8, 8), size=16,
                      color=(0, 200, 255) if calibrating else (80, 255, 120), bold=True)
    for i, (ln, color) in enumerate(lines):
        frame = draw_text(frame, ln, (8, y0 + i * detail_line_h), size=detail_size,
                          color=color)
    # smile/distress/neutral bars: hidden during outfit focus (key-4 window)
    if bars_h:
        frame = draw_state_bars(frame, 0, y0 + n_lines * detail_line_h + 8,
                                latest.get("expression_state")
                                if (modes is None or modes.expression) else None)

    # mode switcher indicator (bottom-left, under the nudge banner area)
    if modes is not None:
        frame = draw_text(frame, modes.hud_line(), (8, frame.shape[0] - 58),
                          size=11, color=(180, 180, 180))

    # distress alarm: thick red border around the whole frame when escalated
    if (modes is None or modes.distress) and escalated and not calibrating:
        blink = (frame_count_hint() // 10) % 2 == 0
        edge = (0, 0, 255) if blink else (80, 80, 255)
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), edge, 16)
        msg = "!! DISTRESS HIGH - RELAX BROWS & JAW !!"
        frame = draw_text(frame, msg, (frame.shape[1] // 2 - 330, frame.shape[0] // 2 - 30),
                          size=34, color=(255, 60, 60), bold=True)
    elif (modes is None or modes.distress) and distressed and not calibrating:
        frame = draw_text(frame, "Distress detected - soften brow & jaw",
                          (frame.shape[1] // 2 - 240, frame.shape[0] // 2 - 20),
                          size=26, color=(120, 120, 255), bold=True)

    # real-time nudge banner: during the 10 s outfit-focus window, PIN the
    # highest-severity outfit tip (the switch-to-professional nudge when an
    # informal shirt is detected, severity 0.8-0.9) so it stays visible for
    # the full window; outside the window, show the newest tip
    if coach.nudges:
        in_outfit_window = (modes is not None and modes.outfit
                            and isinstance(outfit_countdown, int)
                            and outfit_countdown > 0)
        outfit_nudges = [n for n in coach.nudges if n["kind"].startswith("outfit")]
        if in_outfit_window and outfit_nudges:
            n = sorted(outfit_nudges, key=lambda x: (-x["severity"], -x["t_ms"]))[0]
        else:
            n = coach.nudges[-1]
        banner_h = 36
        banner_y = frame.shape[0] - banner_h - 8
        color = (60, 60, 230) if n["severity"] >= 0.6 else (60, 140, 80)
        cv2.rectangle(frame, (0, banner_y), (frame.shape[1], banner_y + banner_h), color, -1)
        msg = n["message"][:70]
        frame = draw_text(frame, msg, (10, banner_y + 8), size=14,
                          color=(255, 255, 255), bold=True)

    if face is not None:
        x, y, w, h = [int(v) for v in face]
        color = (0, 0, 255) if escalated else ((60, 60, 230) if distressed else (0, 255, 0))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3 if escalated else 2)
    return frame


_frame_count = [0]

def frame_count_hint():
    """Cheap frame parity for the alarm blink effect."""
    _frame_count[0] += 1
    return _frame_count[0]


class SessionModes:
    """Interactive feature switches (keys pressed in the video window).

    1 = expression coaching    2 = gaze tracking
    3 = distress alarm         4 = outfit check (press = one check, manual only)
    5 = voice/confidence       M = minimal HUD (distraction-free)
    """

    MODES = [
        ("1", "expression", "Expression"),
        ("2", "gaze", "Gaze"),
        ("3", "distress", "Distress"),
        ("5", "voice", "Voice"),
    ]

    def __init__(self, outfit_enabled, voice_enabled):
        self.expression = True
        self.gaze = True
        self.distress = True
        self.outfit = outfit_enabled  # False until 4 is pressed
        self.voice = voice_enabled
        self.minimal = False
        self.outfit_requested = False  # set by pressing 4 -> one check fires
        self.outfit_samples = []       # frames collected during a check
        self.outfit_collect_until = 0
        self.pending_events = []       # facial events buffered during outfit focus
        self._dirty = False

    def handle_key(self, key):
        """Returns True if the key toggled a mode (False = not a mode key)."""
        if key in (ord("m"), ord("M")):
            self.minimal = not self.minimal
            self._dirty = True
            return True
        if key == ord("4"):
            # outfit is manual-only: pressing 4 requests exactly one check
            self.outfit = True
            self.outfit_requested = True
            self._dirty = True
            return True
        for k, attr, _ in self.MODES:
            if key == ord(k):
                setattr(self, attr, not getattr(self, attr))
                self._dirty = True
                return True
        return False

    def status_line(self):
        parts = []
        for k, attr, label in self.MODES:
            mark = "ON " if getattr(self, attr) else "off"
            parts.append("[%s] %s %s" % (k, label, mark))
        parts.append("[4] Outfit %s (press 4 = check now)"
                     % ("ON" if self.outfit else "off"))
        parts.append("[M] Minimal %s" % ("ON " if self.minimal else "off"))
        return "  ".join(parts)

    def hud_line(self):
        parts = []
        for k, attr, label in self.MODES:
            mark = "+" if getattr(self, attr) else "-"
            parts.append("%s:%s" % (k, label[:4]))
        parts.append("4:Outfit" if self.outfit else "4:Off")
        parts.append("M:min" if self.minimal else "")
        return " | ".join(p for p in parts if p)


def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    from detectors import MediaPipeFaceDetector  # heavy import
    detector = None  # FER, lazily loaded only if MediaPipe is unavailable
    face_cascade = cv2.CascadeClassifier(
        os.path.join(os.path.dirname(cv2.__file__), "data", "haarcascade_frontalface_alt2.xml"))

    cap = open_capture(args.input)
    pipeline = VideoPipeline()
    coach_engine = FeedbackEngine()
    ratings = RatingAggregator()

    # voice monitor (mic) — only in live camera mode
    voice = None
    if isinstance(args.input, int) and not args.no_voice:
        from voice import VoiceMonitor
        voice = VoiceMonitor()
        if voice.start():
            print("Voice monitor active: confidence will use voice tone + speed.")
        else:
            voice = None

    if args.outfit_only:
        ok, frame = cap.read()
        if not ok:
            print("Error: could not read frame.")
            sys.exit(1)
        frame = cv2.flip(frame, 1) if isinstance(args.input, int) else frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = largest_face(face_cascade, gray)
        mp_result = None
        if pipeline.mp is not None:
            try:
                mp_result = pipeline.mp.detect(frame, 100)
            except Exception:
                mp_result = None
        outfit = pipeline.analyze_outfit(frame, face, mp_result=mp_result)
        if outfit:
            ratings.update("outfit_rating", outfit)
            for tip in coach_engine.outfit_feedback(outfit, 0):
                coach_engine.tips.append(tip)
        report = ratings.report()
        save_outputs(pipeline.events, coach_engine.tips, report, coach_engine.nudges)
        print(json.dumps(report, indent=2))
        print("\nOutfit coaching:")
        for tip in coach_engine.tips:
            mark = "+" if tip.get("positive") else "!"
            print("  [%s] %s\n      %s" % (mark, tip["feedback_payload"]["nudge"],
                                           tip["feedback_payload"]["tip"]))
        cap.release()
        return

    print(CALIBRATE_PROMPT)
    print("Mode keys (press in video window): 1 Expression  2 Gaze  3 Distress  "
          "4 Outfit  5 Voice  M Minimal  Q Quit\n")
    t0 = time.time()
    calibrating = True
    last_tips_check = 0
    last_state_print = 0
    frame_count = 0
    outfit_checked_at = -999
    last_outfit = None
    modes = SessionModes(outfit_enabled=True, voice_enabled=voice is not None)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1) if isinstance(args.input, int) else frame
            t_ms = int((time.time() - t0) * 1000)
            frame_count += 1

            if calibrating and (time.time() - t0) >= args.calibration_seconds:
                pipeline.end_calibration()
                calibrating = False
                print("Calibration complete. Live coaching active.\n")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face = largest_face(face_cascade, gray)

            # MediaPipe Face Landmarker (accurate path) every frame
            mp_result = None
            if pipeline.mp is not None:
                try:
                    mp_result = pipeline.mp.detect(frame, t_ms)
                except Exception:
                    mp_result = None

            # MediaPipe is more reliable than Haar in poor lighting; derive
            # a face box from its landmarks for outfit/grooming cropping
            if mp_result is not None:
                pts = mp_result["landmarks"]
                xs, ys = pts[:, 0], pts[:, 1]
                mp_face = (int(xs.min()), int(ys.min()),
                           int(xs.max() - xs.min()), int(ys.max() - ys.min()))
                face = mp_face

            emotion_scores = None  # FER only used when MediaPipe is unavailable
            if pipeline.mp is None:
                if detector is None:
                    from fer.fer import FER
                    detector = FER()
                if frame_count % 2 == 0:
                    try:
                        results = detector.detect_emotions(frame)
                        if results:
                            biggest = max(results, key=lambda r: r["box"][2])
                            emotion_scores = {k: float(v) for k, v in biggest["emotions"].items()}
                    except Exception:
                        emotion_scores = None
            pipeline.process_frame(frame, face, emotion_scores, t_ms, mp_result=mp_result)

            # outfit check is MANUAL-ONLY: pressing 4 starts a 5-frame
            # collection window (1.5 s); results are averaged for stability
            if modes.outfit_requested and calibrating is False:
                if face is not None and mp_result is not None:
                    modes.outfit_requested = False
                    modes.outfit_samples = [dict(frame=frame.copy(), face=face,
                                                 mp=mp_result)]
                    modes.outfit_collect_until = t_ms + 1500
                    print("Outfit check: collecting 5 frames... sit still")
                else:
                    modes.outfit_requested = False
                    print("Outfit check: no face detected - try again")

            # collection window active: grab more frames for the vote
            if modes.outfit_samples and t_ms <= modes.outfit_collect_until:
                if face is not None and mp_result is not None and \
                        len(modes.outfit_samples) < 5:
                    modes.outfit_samples.append(dict(frame=frame.copy(), face=face,
                                                     mp=mp_result))
                if len(modes.outfit_samples) >= 5 or t_ms > modes.outfit_collect_until:
                    samples = modes.outfit_samples
                    modes.outfit_samples = []
                    outfit_checked_at = t_ms
                    # majority vote over samples: pick the median-brightness
                    # sample as representative (avoids one glitchy frame)
                    reps = sorted(samples, key=lambda s: float(
                        cv2.cvtColor(s["frame"], cv2.COLOR_BGR2GRAY).mean()))
                    rep = reps[len(reps) // 2]
                    outfit = pipeline.analyze_outfit(rep["frame"], rep["face"],
                                                     mp_result=rep["mp"])
                    if outfit:
                        last_outfit = outfit
                        ratings.update("outfit_rating", outfit)
                        for tip in coach_engine.outfit_feedback(outfit, t_ms):
                            coach_engine.tips.append(tip)
                            # mirror on the instant-nudge banner so it's visible now
                            coach_engine._add_nudge(
                                t_ms, "outfit_" + tip["trigger"],
                                tip["feedback_payload"]["nudge"], tip.get("severity", 0.5))
                        g = outfit.get("garment") or {}
                        neck = outfit.get("casual") or {}
                        print("Outfit check done: garment=%s conf=%s | casual=%s "
                              "(neckline_skin=%s skin_ref=%s) | color=%d formality=%d"
                              % (g.get("label") or "unknown", g.get("confidence"),
                                 outfit.get("casual_detected"),
                                 neck.get("neckline_skin"), neck.get("skin_ref"),
                                 outfit["color_match"], outfit.get("formality")))
                    else:
                        print("Outfit check failed - no torso visible; "
                              "sit further back and press 4 again")

            # voice monitoring -> confidence rating (switch: 5)
            if modes.voice and voice is not None:
                vs = voice.state()
                if vs and not vs.get("calibrating"):
                    ratings.update("voice_state", vs)
                    pipeline.emit(t_ms, "voice_state", vs)

            # feed events to analysis + rating layers (gated by mode switches)
            # right after a manual outfit check (key 4): facial coaching muted
            # for 10 s so the outfit tips take focus - but the muted events
            # are BUFFERED and replayed when the window ends, so nothing is
            # lost, just delayed
            outfit_focus = modes.outfit and (t_ms - outfit_checked_at) < 10000 \
                and outfit_checked_at >= 0
            now_s = t_ms / 1000
            for e in pipeline.events[last_tips_check:]:
                if e["type"] in ("looking_away", "gaze_state") and not modes.gaze:
                    continue
                if e["type"] in ("distress_level", "distress_alarm") and not modes.distress:
                    continue
                if e["type"] == "voice_state" and not modes.voice:
                    continue
                ratings.update(e["type"], e["value"])
                if modes.expression and not outfit_focus:
                    coach_engine.process(e, now_s)
                    coach_engine.reinforce(e, now_s)
                elif modes.expression and outfit_focus:
                    # remember for replay after the outfit-focus window ends
                    modes.pending_events.append((e, now_s))
            last_tips_check = len(pipeline.events)

            # outfit-focus window just ended: replay buffered facial events
            if not outfit_focus and modes.pending_events \
                    and outfit_checked_at >= 0 \
                    and (t_ms - outfit_checked_at) >= 10000:
                for e, e_s in modes.pending_events:
                    coach_engine.process(e, e_s)
                    coach_engine.reinforce(e, e_s)
                if modes.pending_events:
                    print("Outfit focus over - %d buffered facial tips replayed"
                          % len(modes.pending_events))
                modes.pending_events = []

            # console line: current expression state (real-time awareness)
            for e in pipeline.events[last_state_print:]:
                if e["type"] == "expression_state":
                    v = e["value"]
                    if v.get("smile") is None:
                        print("t+%4.1fs  %-8s (face turned - readings unreliable)"
                              % (t_ms / 1000, v["state"]))
                    else:
                        print("t+%4.1fs  %-8s smile %.2f | distress %.2f | neutral %.2f"
                              % (t_ms / 1000, v["state"], v["smile"], v["distress"], v["neutral"]))
                    last_state_print = len(pipeline.events)
                    break

            # periodic autosave so a hard kill never loses the session
            if frame_count % 150 == 0:
                save_outputs(pipeline.events, coach_engine.tips, ratings.report(),
                             coach_engine.nudges)

            if not args.no_window:
                # outfit is manual (key 4). Show the "muted" window for 10 s
                # after a check so the user knows facial tips are paused
                outfit_in = None
                if modes.outfit_samples:
                    outfit_in = "checking"
                elif modes.outfit and outfit_checked_at >= 0:
                    remaining = int((outfit_checked_at + 10000 - t_ms) / 1000)
                    if remaining > 0:
                        outfit_in = remaining
                hud = draw_hud(frame, pipeline, coach_engine, calibrating, face,
                               last_outfit if modes.outfit else None,
                               modes=modes, outfit_countdown=outfit_in)
                # camera may be capped below screen size (e.g. 640x480):
                # upscale the display so the window is comfortably large
                disp_scale = max(1.0, args.display_size / max(hud.shape[:2]))
                if disp_scale > 1.0:
                    hud = cv2.resize(hud, None, fx=disp_scale, fy=disp_scale,
                                     interpolation=cv2.INTER_CUBIC)
                cv2.namedWindow("Interview Video Coach", cv2.WINDOW_AUTOSIZE)
                cv2.imshow("Interview Video Coach", hud)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if modes.handle_key(key):
                    print("Modes: %s" % modes.status_line())
    except KeyboardInterrupt:
        pass
    finally:
        if calibrating:
            pipeline.end_calibration()
        cap.release()
        cv2.destroyAllWindows()
        if voice is not None:
            voice.stop()

    report = ratings.report()
    save_outputs(pipeline.events, coach_engine.tips, report, coach_engine.nudges)
    print("\n=== Rating report ===")
    print(json.dumps(report, indent=2))
    print("\n%d events, %d coaching tips, %d instant nudges saved."
          % (len(pipeline.events), len(coach_engine.tips), len(coach_engine.nudges)))


def _json_default(o):
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError("Object of type %s is not JSON serializable" % type(o).__name__)


def save_outputs(events, tips, report, nudges=None):
    # atomic writes: a kill mid-save otherwise leaves truncated JSON
    for fname, payload in (
            ("video_features.json", events),
            ("video_feedback.json", {"tips": tips, "instant_nudges": nudges or [],
                                     "rating_report": report})):
        tmp = os.path.join(OUT_DIR, fname + ".tmp")
        final = os.path.join(OUT_DIR, fname)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)
        os.replace(tmp, final)


if __name__ == "__main__":
    main()
