"""Video signal detectors: gaze, head pose, expression, anxiety, outfit.

Detection layer only — cheap, local, millisecond-level, mirrors the audio
module's design from the core-architecture PDF (Detection -> Analysis ->
Feedback). Emits `{t_ms, type, value, source: "video"}` events.
"""
import os
import time
from collections import deque

import cv2
import numpy as np

CV_DATA = os.path.join(os.path.dirname(cv2.__file__), "data")
CASCADE_FACE = os.path.join(CV_DATA, "haarcascade_frontalface_alt2.xml")
CASCADE_EYE = os.path.join(CV_DATA, "haarcascade_eye.xml")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
FACE_LANDMARKER_TASK = os.path.join(MODEL_DIR, "face_landmarker.task")

# Expression -> professionalism contribution. Positive counts toward a
# professional impression; negative drains it.
EXPRESSION_POLARITY = {
    "happy": +1.0,      # warm, approachable
    "neutral": +0.4,    # composed, attentive
    "surprise": -0.2,   # mild, usually reactive not unprofessional
    "sad": -1.0,
    "angry": -1.2,
    "disgust": -1.2,
    "fear": -1.0,
}

GAZE_AWAY_THRESHOLD = 0.55   # fraction of frame width beyond face center = away
GAZE_MIN_EVENT_S = 0.8       # ignore glances shorter than this (anti-nuisance)
BLINK_RATE_WINDOW_S = 60.0
BASELINE_WINDOW_S = 20.0     # calibration window, mirrors the audio module
EMA_ALPHA = 0.10             # rolling baseline update rate after calibration


class Baseline:
    """20-second cold-start calibration + EMA rolling baseline (per PDF)."""

    def __init__(self):
        self.samples = {}       # key -> deque of values during calibration
        self.means = {}         # key -> baseline mean
        self.calibrated = False

    def observe(self, key, value):
        if value is None:
            return
        if not self.calibrated:
            self.samples.setdefault(key, deque()).append(value)
        elif key in self.means:
            m = self.means[key]
            self.means[key] = (1 - EMA_ALPHA) * m + EMA_ALPHA * value
        else:
            # key only appeared after calibration (e.g. face entered late)
            self.means[key] = value

    def finalize(self):
        for key, vals in self.samples.items():
            if vals:
                self.means[key] = sum(vals) / len(vals)
        self.calibrated = True

    def mean(self, key, default):
        return self.means.get(key, default)

    def z(self, key, value):
        m = self.means.get(key)
        if m is None or value is None:
            return None
        return value - m  # signed deviation from personal baseline


class GazeDetector:
    """Pupil-centroid gaze + head-pose proxy from Haar eye boxes.

    Looks for both eyes inside the face box; horizontal pupil offset from the
    eye-box center estimates looking left/right, head box position estimates
    turning away entirely.
    """

    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(CASCADE_FACE)
        self.eye_cascade = cv2.CascadeClassifier(CASCADE_EYE)

    def detect(self, gray, face):
        fx, fy, fw, fh = face
        roi_gray = gray[fy:fy + fh, fx:fx + fw]
        if roi_gray.size == 0:
            return None
        eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.15, 6,
                                                 minSize=(int(fw * 0.12), int(fw * 0.12)))
        eyes = sorted(eyes, key=lambda e: -e[2] * e[3])[:2]
        if len(eyes) < 2:
            return {"gaze_x": None, "head_yaw": None, "eyes_visible": len(eyes)}

        eye_centers = []
        for ex, ey, ew, eh in eyes:
            eye_gray = roi_gray[ey:ey + eh, ex:ex + ew]
            # darkest region = pupil; centroid of bottom-half darkness
            blur = cv2.GaussianBlur(eye_gray, (3, 3), 0)
            _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY_INV)
            m = cv2.moments(thresh)
            if m["m00"] > 0:
                cx = m["m10"] / m["m00"]
                eye_centers.append((ex + cx) / ew - 0.5)  # -0.5..0.5 within eye box

        gaze_x = float(np.mean(eye_centers)) if eye_centers else None

        # head yaw proxy: face-center offset from frame center, normalized
        frame_cx = gray.shape[1] / 2
        head_yaw = ((fx + fw / 2) - frame_cx) / gray.shape[1]

        return {"gaze_x": gaze_x, "head_yaw": head_yaw, "eyes_visible": len(eyes)}


class OutfitAnalyzer:
    """Static outfit color harmony + aura scoring from the torso region.

    Color matching: pairs of dominant torso colors score better when hue gap
    is small (analogous) or very large with one neutral (complementary), and
    worse in the muddy middle. Aura: saturation/brightness mix maps to a
    perceived-energy label (calm / balanced / bold).
    Garment detection: DeepFashion2 ONNX model (primary) finds the actual
    shirt; ImageNet classifier (garments.py) as secondary.
    """

    NEUTRAL_SAT_MAX = 40      # below this SV saturation, color is "neutral"
    HUE_ANALOG_MAX = 25       # hue gap (deg) treated as analogous harmony
    HUE_COMPLEMENT_MIN = 150  # hue gap treated as complementary harmony

    # DeepFashion2 upper-body names -> (casual_key, display_label)
    DF2_GARMENTS = {
        "short sleeve top": ("tshirt", "t-shirt"),
        "long sleeve top": ("shirt", "long-sleeve shirt"),
        "short sleeve outwear": ("outwear", "jacket"),
        "long sleeve outwear": ("outwear", "blazer/coat"),
        "vest": ("vest", "vest/waistcoat"),
        "sling top": ("tank", "sling/tank top"),
    }
    PROFESSIONAL_KEYS = {"shirt", "outwear", "vest"}

    def __init__(self):
        self.garments = None
        try:
            from garment_detect import GarmentClassifier
            self.garments = GarmentClassifier(conf=0.15)
        except Exception as e:
            print("Garment detector unavailable (%s); neckline heuristic "
                  "only." % str(e)[:80])

    def analyze_torso(self, bgr_frame, face):
        fh = face[3]
        h, w = bgr_frame.shape[:2]
        # torso = region below the face box. Geometry varies wildly with
        # webcam framing and face size (close-up webcams leave almost no
        # torso in frame), so: compute the ideal crop, then fall back to
        # progressively larger regions (bottom half of frame) if the ideal
        # one is too small to analyze.
        result = None
        best_torso = None
        for scale_top, scale_bottom in ((1.4, 4.2), (1.0, 3.0), (0.2, 2.2)):
            y0 = min(face[1] + int(fh * scale_top), h - 1)
            y1 = min(face[1] + int(fh * scale_bottom), h)
            x0 = max(face[0] - fh, 0)
            x1 = min(face[0] + face[2] + fh, w)
            if y1 - y0 >= 60 and x1 - x0 >= 60:
                best_torso = bgr_frame[y0:y1, x0:x1]
                result = self.analyze_bgr(best_torso)
                if result:
                    break
        if result is None:
            # last resort: bottom half of the frame below the face midpoint
            mid = min(face[1] + fh // 2 + 40, max(0, h - 60))
            best_torso = bgr_frame[mid:h, :]
            if best_torso.size:
                result = self.analyze_bgr(best_torso)
        if result is None:
            return None
        # garment detection: DeepFashion2 model on the FULL frame (finds the
        # shirt even when partially visible at the frame edge), with ImageNet
        # classifier as fallback
        garment_info = None
        if self.garments is not None and face is not None:
            try:
                gkey, gconf, glabel, meta = self.garments.classify_torso(
                    bgr_frame, face)
                if gkey:
                    garment_info = {"garment": gkey, "confidence": round(gconf, 3),
                                    "label": glabel, "source": meta.get("source")}
            except Exception:
                garment_info = None
        neckline = self._detect_casual(bgr_frame, face)

        # Professional-rule: DeepFashion2 garment names -> casual/professional
        neck_casual = neckline["casual"] if neckline else None
        gkey = (garment_info or {}).get("garment")
        professional = {"long sleeve top", "short sleeve outwear",
                        "long sleeve outwear", "vest"}
        casual_names = {"short sleeve top", "sling top"}
        if gkey in professional:
            casual = False
        elif gkey in casual_names:
            casual = True
        elif neckline is not None:
            casual = neck_casual
        else:
            casual = None  # unknown: neither model nor neckline could judge

        result["garment"] = garment_info
        result["casual"] = neckline  # keep raw neckline data for debugging
        result["casual_detected"] = casual
        return result

    def _face_skin_reference(self, bgr_frame, face):
        """Sample the face box's skin tone histogram — personal + lighting
        adaptive reference (works for any skin tone and webcam color cast).
        Returns (h_center, s_center, v_center) or None."""
        fx, fy, fw, fh = face
        h, w = bgr_frame.shape[:2]
        # central face region (cheeks/forehead), safely inside the box
        x0 = max(fx + int(fw * 0.25), 0)
        x1 = min(fx + int(fw * 0.75), w)
        y0 = max(fy + int(fh * 0.25), 0)
        y1 = min(fy + int(fh * 0.75), h)
        if y1 - y0 < 8 or x1 - x0 < 8:
            return None
        face_roi = bgr_frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
        # keep plausible skin pixels: skin always has SOME saturation (a fully
        # gray/desaturated pixel is background/hair, not skin)
        mask = (ss > 15) & (ss < 200) & (vv > 40)
        if mask.sum() < 50:
            # face is uniform gray/背景 desaturated = no skin info: bail out
            return None
        if mask.sum() < 50:
            return None
        return (float(np.median(hh[mask])), float(np.median(ss[mask])),
                float(np.median(vv[mask])))

    def _detect_casual(self, bgr_frame, face):
        """T-shirt / casual detection: skin exposure at the neckline.

        Skin reference is sampled from YOUR face (hue/sat/val medians), so
        the neckline mask adapts to any skin tone and lighting instead of
        using a fixed skin-color range that fails on real cameras.
        """
        ref = self._face_skin_reference(bgr_frame, face)
        if ref is None:
            return None
        fh_ref, fs_ref, fv_ref = ref
        fx, fy, fw, fh = face
        h, w = bgr_frame.shape[:2]
        # tight neckline strip: starts just below the face box (chin) down to
        # the upper chest - where a t-shirt's skin V shows and a collar covers.
        # Requires at least fh*0.3 of usable rows below the chin; a close-up
        # framing that crops the chest returns None (unknown), not a guess.
        y0 = min(fy + fh + int(fh * 0.05), h - 1)
        y1 = min(fy + fh + int(fh * 0.65), h)
        x0 = max(fx + int(fw * 0.15), 0)
        x1 = min(fx + int(fw * 0.85), w)
        if y1 - y0 < max(8, int(fh * 0.3)) or x1 - x0 < 8:
            return None
        strip = bgr_frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        h_, s_, v_ = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
        # match pixels to YOUR face skin tone (hue is the strong discriminator;
        # tight sat tolerance separates skin from similarly-hued fabrics)
        hue_diff = np.minimum(np.abs(h_ - fh_ref), 180 - np.abs(h_ - fh_ref))
        skin = ((hue_diff < 10) & (np.abs(s_ - fs_ref) < 30)
                & (np.abs(v_ - fv_ref) < 50)).mean()
        skin_frac = float(skin)
        return {
            "neckline_skin": round(skin_frac, 3),
            "skin_ref": {"h": round(fh_ref, 1), "s": round(fs_ref, 1),
                         "v": round(fv_ref, 1)},
            # open-neck V (t-shirt/low-cut top) shows as a skin wedge below
            # the chin; a collared shirt keeps this low
            "casual": bool(skin_frac > 0.18),
        }

    def analyze_bgr(self, torso):
        hsv = cv2.cvtColor(cv2.resize(torso, (120, 120)), cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
        sat_mean, val_mean = float(s.mean()), float(v.mean())

        # dominant non-neutral hues via histogram peaks
        mask = (s > self.NEUTRAL_SAT_MAX) & (v > 50)
        hues = h[mask]
        if hues.size > 200:
            hist = np.bincount(hues, minlength=180)
            # smooth then take top peaks
            kernel = np.ones(7) / 7
            smooth = np.convolve(hist, kernel, mode="same")
            peaks = []
            order = np.argsort(smooth)[::-1]
            for idx in order:
                if smooth[idx] < smooth.max() * 0.25:
                    break
                if all(min(abs(idx - p), 180 - abs(idx - p)) > 20 for p in peaks):
                    peaks.append(int(idx))
                if len(peaks) >= 3:
                    break
        else:
            peaks = []

        color_score = self._harmony(peaks)
        formality = self._formality(sat_mean, val_mean, peaks, float(1 - hues.size / max(h.size, 1)))
        aura = self._aura(sat_mean, val_mean)
        return {
            "dominant_hues": peaks,
            "neutral_share": float(1 - hues.size / max(h.size, 1)),
            "saturation_mean": round(sat_mean, 1),
            "brightness_mean": round(val_mean, 1),
            "color_match": color_score,
            "formality": formality,
            "aura": aura,
        }

    def _formality(self, sat, val, peaks, neutral_share):
        """Formality 0-100: business palettes are muted, mid-to-dark value,
        low-to-mid chroma, mostly neutral. Loud saturated colors deduct."""
        score = 60.0
        # muted palette = formal
        if sat < 50:
            score += 15
        elif sat > 110:
            score -= 15
        # darker/mid value reads more formal than bright casual
        if 60 <= val <= 150:
            score += 12
        elif val > 200:
            score -= 5
        # mostly neutral = business standard
        if neutral_share > 0.75:
            score += 10
        elif neutral_share < 0.3 and len(peaks) >= 2:
            score -= 10  # many competing colors = casual
        # navy/dark-blue and charcoal are the most formal hues
        if any(100 <= p <= 130 for p in peaks) or not peaks:
            score += 8
        return int(max(0, min(100, score)))

    def _harmony(self, peaks):
        if len(peaks) == 0:
            return 78  # all-neutral outfit: safe, tidy, slightly plain
        gaps = []
        for i in range(len(peaks)):
            for j in range(i + 1, len(peaks)):
                d = abs(peaks[i] - peaks[j])
                gaps.append(min(d, 180 - d))
        score = 70.0
        for g in gaps:
            if g <= self.HUE_ANALOG_MAX:
                score += 8
            elif g >= self.HUE_COMPLEMENT_MIN:
                score += 6
            else:
                score -= 18  # muddy middle: hues clash without complementing
        # two saturated colors in the muddy middle is the classic clash
        if len(peaks) == 2 and all(self.HUE_ANALOG_MAX < g < self.HUE_COMPLEMENT_MIN for g in gaps):
            score -= 15
        return int(max(0, min(100, score)))

    def _aura(self, sat, val):
        if sat < 40 and val > 120:
            return {"label": "composed", "score": 80}
        if sat >= 90 and val >= 100:
            return {"label": "bold", "score": 88}
        if val < 80:
            return {"label": "understated", "score": 65}
        return {"label": "balanced", "score": 82}


class GroomingAnalyzer:
    """Haircut/makeup/tidiness signals from the head+torso regions.

    Heuristics on MediaPipe landmarks:
    - hair: coverage/edge density above the forehead line → unkempt detection
    - face: skin-region variance (uneven patches vs even makeup/grooming),
      shine detection (specular highlights)
    - outfit: texture uniformity in torso (wrinkles = high edge variance)
    """

    def __init__(self, mp_detector):
        self.mp = mp_detector

    def analyze(self, bgr_frame, mp_result):
        if mp_result is None or self.mp is None:
            return None
        pts = mp_result["landmarks"]
        h, w = bgr_frame.shape[:2]
        out = {}

        # --- hair / forehead tidiness: region above forehead (landmark 10 = top)
        top = pts[10]
        x0 = int(max(0, top[0] - 60)); x1 = int(min(w, top[0] + 60))
        y0 = int(max(0, top[1] - 45)); y1 = int(max(0, top[1] - 5))
        hair_roi = bgr_frame[y0:y1, x0:x1] if y1 > y0 and x1 > x0 else None
        if hair_roi is not None and hair_roi.size:
            g = cv2.cvtColor(cv2.resize(hair_roi, (60, 40)), cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(g, 60, 120)
            density = float(edges.mean()) / 255.0
            out["hair_edge_density"] = round(density, 3)
            # very low density = thin/messy patch; very high = chaotic strands
            out["hair_tidy"] = bool(0.02 < density < 0.20)

        # --- face evenness (makeup/grooming): cheek region variance
        cheek = pts[50]  # left-ish cheek landmark
        cx, cy = int(cheek[0]), int(cheek[1])
        fx0, fx1 = max(0, cx - 25), min(w, cx + 25)
        fy0, fy1 = max(0, cy - 25), min(h, cy + 25)
        face_roi = bgr_frame[fy0:fy1, fx0:fx1]
        if face_roi.size:
            g = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY).astype(float)
            out["skin_evenness"] = round(float(1.0 - min(1.0, g.std() / 60.0)), 3)
            # shine: bright specular pixels in T-zone (forehead)
            fh_top = pts[10]
            tx, ty = int(fh_top[0]), int(fh_top[1]) + 10
            t_roi = bgr_frame[max(0, ty - 15):ty + 15, max(0, tx - 30):tx + 30]
            if t_roi.size:
                tg = cv2.cvtColor(t_roi, cv2.COLOR_BGR2GRAY)
                out["shine_ratio"] = round(float((tg > 235).mean()), 3)

        return out


class MediaPipeFaceDetector:
    """MediaPipe Face Landmarker: 478 landmarks + 52 blendshapes + head pose.

    Much more accurate than Haar+pupil-centroid: iris landmarks give true gaze
    direction, the facial transformation matrix gives real yaw/pitch, and
    blendshapes give fine-grained expression signals. The tension channel
    is surfaced as ANGER (brow lower + sneer + clenched mouth cluster).
    """

    # blendshape names we care about, grouped by signal.
    # The "tension" cluster is surfaced as DISTRESS: brow-lower + nose-sneer +
    # clenched-jaw reads on camera as strain/stress showing on the face.
    BS_POSITIVE = ["mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight"]
    BS_TENSION = ["browDownLeft", "browDownRight", "noseSneerLeft", "noseSneerRight",
                  "mouthPressLeft", "mouthPressRight", "mouthTightenerLeft",
                  "mouthTightenerRight", "jawForward", "eyeSquintLeft", "eyeSquintRight"]
    BS_DISTRESS = ["browInnerUp", "mouthFrownLeft", "mouthFrownRight", "eyeWideLeft",
                   "eyeWideRight"]
    IRIS_RIGHT = 468   # right iris center landmark
    IRIS_LEFT = 473    # left iris center landmark

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self.mp = mp  # module ref needed in detect() for mp.Image
        base = mp_python.BaseOptions(model_asset_path=FACE_LANDMARKER_TASK)
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        self._ts_ms = None

    def detect(self, bgr_frame, t_ms):
        """Returns dict or None. t_ms must be monotonically increasing."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, int(t_ms))
        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        h, w = bgr_frame.shape[:2]
        pts = np.array([(lm.x * w, lm.y * h) for lm in lms])

        out = {"landmarks": pts}

        # --- head pose from the facial transformation matrix ---
        if result.facial_transformation_matrixes:
            m = np.array(result.facial_transformation_matrixes[0])
            # rotation part -> yaw (around Y), pitch (around X)
            rot = m[:3, :3]
            pitch = np.degrees(np.arcsin(max(-1.0, min(1.0, -rot[2, 1]))))
            yaw = np.degrees(np.arctan2(rot[2, 0], rot[2, 2]))
            out["head_yaw_deg"] = float(yaw)
            out["head_pitch_deg"] = float(pitch)

        # --- gaze from iris vs eye-corner landmarks ---
        # right eye corners ~33/133, left eye ~362/263
        def iris_offset(iris_idx, l_corner, r_corner):
            iris = pts[iris_idx]
            lc, rc = pts[l_corner], pts[r_corner]
            span = rc[0] - lc[0]
            if abs(span) < 1:
                return None
            return float((iris[0] - (lc[0] + rc[0]) / 2) / (span / 2))  # -1..1

        right = iris_offset(self.IRIS_RIGHT, 33, 133)
        left = iris_offset(self.IRIS_LEFT, 362, 263)
        vals = [v for v in (right, left) if v is not None]
        out["gaze_x"] = float(np.mean(vals)) if vals else None

        # --- blendshapes ---
        bs = {}
        if result.face_blendshapes:
            bs = {c.category_name: c.score for c in result.face_blendshapes[0]}
        out["blendshapes"] = bs

        if bs:
            # smile = MOUTH ONLY. cheekSquint is NOT a smile signal: it fires
            # with frowns/squints and made furrowed brows read as "smile".
            smile_raw = max(bs.get("mouthSmileLeft", 0.0), bs.get("mouthSmileRight", 0.0))
            smile_up = max(bs.get("mouthUpperUpLeft", 0.0),
                           bs.get("mouthUpperUpRight", 0.0))
            smile_raw = max(smile_raw, smile_up * 0.5)
            # suppress smile when negative channels dominate: a furrowed
            # grimace raises small mouth-curve blendshapes that looked like
            # smiles. A real smile never co-occurs with a strong brow frown.
            frown = max(bs.get("browDownLeft", 0.0), bs.get("browDownRight", 0.0))
            frown_v = bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0)
            sneer = (bs.get("noseSneerLeft", 0.0) + bs.get("noseSneerRight", 0.0)) * 0.5
            suppress = max(frown * 1.2, frown_v * 0.9, sneer * 1.0)
            smile_raw = max(0.0, smile_raw - suppress)
            # brow stress: max of either brow (worried raise or knitted frown)
            brow_stress = max(bs.get("browInnerUp", 0.0),
                              max(bs.get("browDownLeft", 0.0), bs.get("browDownRight", 0.0)))
            strain_group = np.mean([bs.get(n, 0.0) for n in self.BS_TENSION])
            distress_other = np.mean([bs.get(n, 0.0) for n in self.BS_DISTRESS
                                      if n != "browInnerUp"])
            tension = strain_group
            # distress = brow-dominant + direct frown/sneer contributions
            distress = 0.45 * brow_stress + 0.30 * frown_v + 0.25 * max(sneer, distress_other)
            out["smile"] = float(smile_raw)
            out["tension"] = float(tension)
            out["distress_bs"] = float(distress)
            out["brow_stress"] = float(brow_stress)
            # face quality gate: yaw/pitch beyond this degrades blendshape
            # reliability (foreshortened face) — consumer sets a flag
            yaw = out.get("head_yaw_deg", 0.0)
            pitch = out.get("head_pitch_deg", 0.0)
            out["pose_ok"] = bool(abs(yaw) < 25 and abs(pitch) < 25)
        else:
            out["smile"] = out["tension"] = out["distress_bs"] = out["brow_stress"] = None
            out["pose_ok"] = False
        return out


class VideoPipeline:
    """Runs all detectors, applies baseline calibration, emits events."""

    def __init__(self):
        self.gaze = GazeDetector()
        self.outfit = OutfitAnalyzer()
        self.grooming = None  # needs MediaPipe landmarks, set after mp init
        self.baseline = Baseline()
        self.blink_times = deque()
        self.away_since = None
        self.events = []
        self.mp = None
        self.rest_samples = {"smile": [], "distress": [], "brow": []}
        self.personal = None  # adaptive thresholds, set after calibration
        try:
            self.mp = MediaPipeFaceDetector()
            self.grooming = GroomingAnalyzer(self.mp)
        except Exception as e:
            print("MediaPipe unavailable (%s); falling back to Haar/FER pipeline." % e)

    GAZE_AWAY_GAZE_X = 0.55     # iris offset fraction (old Haar path)
    GAZE_AWAY_MP = 0.45         # iris offset threshold for MediaPipe path
    YAW_AWAY_DEG = 18.0         # head yaw beyond this = turned away

    # expression state smoothing + channel thresholds
    STATE_EMA = 0.25            # higher = more responsive, lower = smoother
    DISTRESS_EMA = 0.45         # distress reacts fast: brow stress shows immediately
    SMILE_ON = 0.22             # default smile threshold (replaced by personal)
    TENSION_ON = 0.15           # default distress threshold (replaced by personal)
    DISTRESS_ESCALATE = 0.26    # high distress: triggers the loud red alarm
    NEUTRAL_BAND = 0.12         # both channels below this = neutral
    BS_BASE = 0.08              # blendshapes idle above 0 even at rest; subtract
    # adaptive thresholds: personal ON = resting mean + k * resting spread,
    # clamped to a sane absolute range so extremes can't break the logic
    ADAPT_K = 2.2
    SMILE_ON_RANGE = (0.12, 0.35)
    DISTRESS_ON_RANGE = (0.09, 0.22)
    ESCALATE_FACTOR = 1.8       # escalate level = personal ON threshold * this

    # ---- event helpers -------------------------------------------------
    def emit(self, t_ms, etype, value):
        self.events.append({"t_ms": int(t_ms), "type": etype,
                            "value": value, "source": "video"})

    # ---- per-frame processing ------------------------------------------
    def process_frame(self, frame, face, emotion_scores, t_ms, mp_result=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        calibrating = not self.baseline.calibrated

        # ---- MediaPipe path: blendshape-based expression + true gaze/head pose
        if mp_result is not None:
            bs_score = mp_result.get("smile")
            tension = mp_result.get("tension")
            distress_bs = mp_result.get("distress_bs")

            # ---- explicit 3-channel expression state (EMA-smoothed) ----
            # distress channel = clenched/strained cluster + weighted brow
            # stress, so knitted/raised brows push it up quickly
            # Frames with extreme head pose are gated: blendshapes from a
            # foreshortened face are unreliable and would fake distress.
            pose_ok = mp_result.get("pose_ok", True)
            if bs_score is not None and tension is not None and pose_ok:
                if calibrating or not self.personal:
                    # fixed idle subtraction before personal stats exist;
                    # once adapted, the resting mean itself absorbs the idle
                    # offset, so no fixed subtraction (avoids double-counting)
                    smile_adj = max(0.0, bs_score - self.BS_BASE)
                    brow = mp_result.get("brow_stress")
                    if brow is not None:
                        strain = max(tension, 0.55 * brow + 0.45 * tension)
                    else:
                        strain = tension
                    distress_adj = max(0.0, strain - self.BS_BASE)
                else:
                    # personal-relative: how far above YOUR resting level
                    rest = self.personal
                    smile_adj = max(0.0, bs_score - rest.get("rest_smile", self.BS_BASE))
                    brow = mp_result.get("brow_stress")
                    if brow is not None:
                        strain = max(tension, 0.55 * brow + 0.45 * tension)
                    else:
                        strain = tension
                    distress_adj = max(0.0, strain - max(rest.get("rest_distress", 0.0),
                                                         self.BS_BASE * 0.5))
                    # rolling rest update (post-calibration): slowly absorbs
                    # lighting/model drift so a neutral face can't creep into
                    # distress territory over a long session
                    self.rest_samples.setdefault("smile", deque(maxlen=600)) \
                        .append(bs_score)
                    self.rest_samples.setdefault("distress", deque(maxlen=600)) \
                        .append(strain)

                if calibrating:
                    # collect resting-face distribution for adaptive thresholds
                    self.rest_samples["smile"].append(smile_adj)
                    self.rest_samples["distress"].append(distress_adj)
                    if brow is not None:
                        self.rest_samples["brow"].append(brow)

                if not hasattr(self, "expr_state"):
                    self.expr_state = {"smile": smile_adj, "distress": distress_adj,
                                       "neutral": max(0.0, 1 - smile_adj - distress_adj)}
                else:
                    s = self.expr_state
                    s["smile"] = (1 - self.STATE_EMA) * s["smile"] + self.STATE_EMA * smile_adj
                    s["distress"] = (1 - self.DISTRESS_EMA) * s["distress"] + self.DISTRESS_EMA * distress_adj
                    s["neutral"] = max(0.0, 1 - s["smile"] - s["distress"])

                s = self.expr_state
                th = self.personal or {}
                smile_on = th.get("smile_on", self.SMILE_ON)
                distress_on = th.get("distress_on", self.TENSION_ON)
                escalate_at = th.get("escalate_at", self.DISTRESS_ESCALATE)
                prev = getattr(self, "expr_state_name", "neutral")
                # hysteresis + negative-expr priority: distress wins ties
                # (a grimace raises both channels slightly; misreporting
                # distress as smile is worse than the reverse)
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
                else:  # neutral
                    if s["smile"] >= smile_on and s["smile"] > s["distress"]:
                        state = "smile"
                    elif s["distress"] >= distress_on:
                        state = "distress"
                    else:
                        state = "neutral"
                self.expr_state_name = state
                escalated = s["distress"] >= escalate_at

                self.emit(t_ms, "expression_state",
                          {"state": state,
                           "smile": round(float(s["smile"]), 3),
                           "distress": round(float(s["distress"]), 3),
                           "neutral": round(float(s["neutral"]), 3),
                           "escalated": bool(escalated),
                           "brow_stress": round(float(brow), 3) if brow is not None else None,
                           "calibrating": calibrating, "engine": "mediapipe"})

                # loud alarm when distress crosses the escalation line
                if escalated and not getattr(self, "_distress_alarm_on", False):
                    self._distress_alarm_on = True
                    self.emit(t_ms, "distress_alarm",
                              {"distress": round(float(s["distress"]), 3),
                               "brow_stress": round(float(brow), 3) if brow is not None else None,
                               "message": "Distress high — relax your brows and jaw now"})
                elif not escalated and getattr(self, "_distress_alarm_on", False):
                    self._distress_alarm_on = False

            elif bs_score is not None and not pose_ok:
                # face too turned: keep last smoothed state, mark reliability
                self.emit(t_ms, "expression_state",
                          {"state": getattr(self, "expr_state_name", "neutral"),
                           "smile": None, "distress": None, "neutral": None,
                           "escalated": False, "brow_stress": None,
                           "pose_reliable": False,
                           "calibrating": calibrating, "engine": "mediapipe"})

            if bs_score is not None and tension is not None:
                # professionalism: smile earns, distress drains (scale ~ -1..1)
                prof = bs_score * 1.2 - tension * 1.0
                self.baseline.observe("expression_prof", prof)
                dev = self.baseline.z("expression_prof", prof)
                self.emit(t_ms, "expression_professionalism",
                          {"score": round(float(prof), 3),
                           "z": round(float(dev), 3) if dev is not None else None,
                           "smile": round(mp_result["smile"], 3),
                           "distress": round(mp_result["tension"], 3),
                           "top": "smile" if prof > 0 else "distress",
                           "calibrating": calibrating, "engine": "mediapipe"})

            if distress_bs is not None:
                self.baseline.observe("distress", distress_bs)
                dev = self.baseline.z("distress", distress_bs)
                self.emit(t_ms, "distress_level",
                          {"raw": round(float(distress_bs), 3),
                           "z": round(float(dev), 3) if dev is not None else None,
                           "calibrating": calibrating, "engine": "mediapipe"})

            # gaze: iris offset + real head yaw
            gx = mp_result.get("gaze_x")
            yaw = mp_result.get("head_yaw_deg")
            yaw_dev = None
            if yaw is not None:
                self.baseline.observe("head_yaw_deg", yaw)
                yaw_dev = self.baseline.z("head_yaw_deg", yaw)
            away = bool((gx is not None and abs(gx) > self.GAZE_AWAY_MP) or
                        (yaw is not None and abs(yaw) > self.YAW_AWAY_DEG))
            if away and self.away_since is None:
                self.away_since = t_ms
            elif not away and self.away_since is not None:
                dur = (t_ms - self.away_since) / 1000
                if dur >= GAZE_MIN_EVENT_S:
                    self.emit(t_ms, "looking_away",
                              {"duration_s": round(dur, 2),
                               "direction": "left" if (gx or 0) < 0 else "right",
                               "gaze_x": gx,
                               "head_yaw_deg": yaw,
                               "head_yaw_dev": yaw_dev})
                self.away_since = None
            self.emit(t_ms, "gaze_state",
                      {"away": away, "gaze_x": round(gx, 3) if gx is not None else None,
                       "head_yaw_deg": round(yaw, 1) if yaw is not None else None,
                       "head_yaw_dev": round(float(yaw_dev), 3) if yaw_dev is not None else None,
                       "calibrating": calibrating, "engine": "mediapipe"})
            return calibrating

        # ---- legacy Haar/FER path (fallback) ----
        # expression professionalism
        if emotion_scores:
            prof = sum(EXPRESSION_POLARITY.get(e, 0) * s
                       for e, s in emotion_scores.items())
            self.baseline.observe("expression_prof", prof)
            dev = self.baseline.z("expression_prof", prof)
            self.emit(t_ms, "expression_professionalism",
                      {"score": round(prof, 3), "z": round(dev, 3) if dev is not None else None,
                       "top": max(emotion_scores, key=emotion_scores.get),
                       "calibrating": calibrating})

        # gaze / looking away
        gaze = self.gaze.detect(gray, face) if face is not None else None
        if gaze:
            self.baseline.observe("head_yaw", gaze["head_yaw"])
            yaw_dev = self.baseline.z("head_yaw", gaze["head_yaw"])
            gx = gaze["gaze_x"]
            away = bool((gx is not None and abs(gx) > GAZE_AWAY_THRESHOLD) or
                        (yaw_dev is not None and abs(yaw_dev) > 0.12))
            if away and self.away_since is None:
                self.away_since = t_ms
            elif not away and self.away_since is not None:
                dur = (t_ms - self.away_since) / 1000
                if dur >= GAZE_MIN_EVENT_S:
                    self.emit(t_ms, "looking_away",
                              {"duration_s": round(dur, 2),
                               "direction": "left" if (gx or 0) < 0 else "right",
                               "gaze_x": gx, "head_yaw_dev": yaw_dev})
                self.away_since = None
            self.emit(t_ms, "gaze_state",
                      {"away": away, "gaze_x": gx,
                       "head_yaw_dev": round(yaw_dev, 3) if yaw_dev is not None else None,
                       "calibrating": calibrating})

        # anxiety composite: away-time share + expression distress proxy
        if emotion_scores:
            distress = emotion_scores.get("fear", 0) + emotion_scores.get("angry", 0) \
                + emotion_scores.get("sad", 0)
            self.baseline.observe("distress", distress)
            dev = self.baseline.z("distress", distress)
            self.emit(t_ms, "distress_level",
                      {"raw": round(distress, 3),
                       "z": round(dev, 3) if dev is not None else None,
                       "calibrating": calibrating})

        return calibrating

    def end_calibration(self):
        if not self.baseline.calibrated:
            self.baseline.finalize()
        # adaptive personal thresholds from the resting-face distribution
        # (same idea as the audio module's Z-score baseline: everyone's
        # resting face idles at a different level, so fixed cutoffs misfire)
        rest = {k: np.array(v) for k, v in self.rest_samples.items() if v}
        personal = {}
        if rest.get("smile") is not None and len(rest["smile"]) >= 30:
            for key, lo_hi in (("smile_on", self.SMILE_ON_RANGE),
                               ("distress_on", self.DISTRESS_ON_RANGE)):
                channel = "smile" if key == "smile_on" else "distress"
                vals = rest[channel]
                # robust spread: trimmed std (drop top 10% to ignore blinks/glitches)
                sorted_v = np.sort(vals)
                trimmed = sorted_v[: int(len(sorted_v) * 0.9)]
                spread = float(np.std(trimmed)) or 0.01
                resting_mean = float(np.mean(trimmed))
                th = resting_mean + self.ADAPT_K * spread
                personal[key] = round(float(min(max(th, lo_hi[0]), lo_hi[1])), 3)
                personal["rest_" + channel] = round(resting_mean, 3)
            personal["escalate_at"] = round(
                min(personal["distress_on"] * self.ESCALATE_FACTOR,
                    self.DISTRESS_ON_RANGE[1] * 1.6), 3)
            personal["adapted"] = True
        else:
            personal = {"adapted": False}
        self.personal = personal
        self.emit(0, "calibration_complete",
                  {"baselines": {k: round(v, 3) for k, v in self.baseline.means.items()},
                   "personal_thresholds": personal})

    def analyze_outfit(self, frame, face, mp_result=None):
        result = self.outfit.analyze_torso(frame, face) if face is not None else None
        if result and self.grooming is not None and mp_result is not None:
            grooming = self.grooming.analyze(frame, mp_result)
            if grooming:
                result["grooming"] = grooming
        if result:
            self.emit(int(time.time() * 1000), "outfit_rating", result)
        return result
