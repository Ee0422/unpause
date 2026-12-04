"""Garment classifier: YOLOv8n-cls (ImageNet) over multiple torso crops.

The user's chest is often partially visible; classifying several bands
(neckline-to-waist strips at different heights/widths) and voting across
them detects the shirt even when only partially in frame.
"""
import os

from ultralytics import YOLO

_MODEL_PATH = "yolov8n-cls.pt"

# ImageNet garment classes -> our garment vocabulary
GARMENT_MAP = {
    "jersey": "tshirt",            # jersey = pullover/T-shirt-like knit
    "sweatshirt": "sweatshirt",
    "cardigan": "cardigan",        # open-front, formal-ish
    "suit": "suit",
    "Windsor_tie": "tie",          # strong formality signal
    "gown": "formal",
    "academic_gown": "formal",
    "abaya": "formal",
    "maillot_(tank_suit)": "tank",
    "cloak": "outerwear",
    "poncho": "outerwear",
    "kimono": "formal",
    "jean": "denim",
    "apron": "apron",
    "miniskirt": "casual_bottom",
    "bathing_cap": None,
    "wool": None,
    "maillot_(tights)": None,
}

# garment -> is it professional interview attire?
PROFESSIONAL_GARMENTS = {"suit", "tie", "formal", "cardigan", "blazer"}
CASUAL_GARMENTS = {"tshirt", "tank", "sweatshirt", "denim", "casual_bottom"}

GARMENT_LABELS = {
    "suit": "suit/blazer",
    "tie": "shirt with tie",
    "formal": "formal wear",
    "cardigan": "cardigan",
    "blazer": "blazer",
    "sweatshirt": "sweatshirt",
    "tshirt": "t-shirt/jersey top",
    "tank": "tank top",
    "outerwear": "outerwear",
    "denim": "denim",
    "apron": "apron",
    "casual_bottom": "casual wear",
}


class GarmentClassifier:
    def __init__(self, model_path=None):
        path = model_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), _MODEL_PATH)
        if not os.path.exists(path):
            path = _MODEL_PATH  # ultralytics default download location
        self.model = YOLO(path)

    def _votes_for(self, crop):
        """Garment votes for one crop, or None."""
        r = self.model.predict(crop, verbose=False)[0]
        votes = {}
        for idx in r.probs.top5:
            name = r.names[idx]
            score = float(r.probs.data[idx])
            garment = GARMENT_MAP.get(name)
            if garment:
                votes[garment] = votes.get(garment, 0.0) + score
        return votes or None

    def classify_multi(self, bgr_frame, face):
        """Classify the shirt from multiple partially-overlapping torso bands.

        Bands: below-chin strips at 3 depths and 2 widths -> 6 crops, plus the
        full torso crop. Each crop's top-5 votes are summed. Returns
        (garment_key, confidence, label, crops_used) or (None, 0, None, 0).
        Partially-visible shirts still land enough garment pixels in at
        least one band to be detected.
        """
        fx, fy, fw, fh = face
        h, w = bgr_frame.shape[:2]
        chin = fy + fh
        crops = []
        for top, bottom in ((0.05, 0.55), (0.3, 0.9), (0.5, 1.3)):
            for wfrac in (0.7, 1.2):
                y0 = min(chin + int(fh * top), h - 1)
                y1 = min(chin + int(fh * bottom), h)
                cx = fx + fw // 2
                half = int(fw * wfrac / 2)
                x0 = max(cx - half, 0)
                x1 = min(cx + half, w)
                if y1 - y0 >= 40 and x1 - x0 >= 40:
                    crops.append(bgr_frame[y0:y1, x0:x1])
        # full best-effort torso too
        y0 = min(chin + int(fh * 0.1), h - 1)
        y1 = min(chin + int(fh * 1.6), h)
        x0 = max(fx - fh // 2, 0)
        x1 = min(fx + fw + fh // 2, w)
        if y1 - y0 >= 40 and x1 - x0 >= 40:
            crops.append(bgr_frame[y0:y1, x0:x1])

        votes = {}
        used = 0
        for crop in crops:
            v = self._votes_for(crop)
            if v:
                used += 1
                for k, s in v.items():
                    votes[k] = votes.get(k, 0.0) + s
        if not votes:
            return (None, 0.0, None, 0)
        best = max(votes, key=votes.get)
        return (best, round(votes[best], 3),
                GARMENT_LABELS.get(best, best), used)

    def classify(self, torso_bgr):
        """Single-crop classify (kept for compatibility)."""
        v = self._votes_for(torso_bgr)
        if not v:
            return (None, 0.0, None)
        best = max(v, key=v.get)
        return (best, round(v[best], 3), GARMENT_LABELS.get(best, best))
