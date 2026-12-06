"""Garment detection: DeepFashion2 ONNX model (primary) + ImageNet classifier
(garments.py) as secondary signal. Detects the actual shirt being worn -
including partially visible shirts at the frame edge.
"""
import os

import cv2

from shirt_detector import ShirtDetector, DF2_CLASSES

_MODEL_PATH = "deepfashion2.onnx"


class GarmentClassifier:
    """Unified interface: classify_torso(frame, face) ->
    (garment_key, confidence, label, source)."""

    def __init__(self, conf=0.15):
        self.detector = None
        try:
            self.detector = ShirtDetector(conf=conf)
        except Exception as e:
            print("DeepFashion2 detector unavailable (%s)" % str(e)[:80])
        self._fallback = None

    def classify_torso(self, bgr_frame, face):
        # 1. DeepFashion2 detection on the full frame (finds shirts even at
        #    the frame edge - no crop geometry to get wrong)
        if self.detector is not None:
            try:
                dets = self.detector.detect(bgr_frame)
                if dets:
                    # largest upper-body garment = the shirt being worn
                    best = max(dets, key=lambda d: d[3][2] * d[3][3])
                    name, prof, conf, box = best
                    return (name, conf, name, {"source": "deepfashion2",
                                               "professional": prof,
                                               "box": box})
            except Exception:
                pass
        # 2. ImageNet classifier fallback (garments.py style) on the torso
        if self._fallback is None:
            try:
                from garments import GarmentClassifier as _GC
                self._fallback = _GC()
            except Exception:
                self._fallback = False
        if self._fallback:
            try:
                fh = face[3]
                h, w = bgr_frame.shape[:2]
                chin = min(face[1] + fh, h - 1)
                y1 = min(chin + int(fh * 1.6), h)
                x0 = max(face[0] - fh // 2, 0)
                x1 = min(face[0] + face[2] + fh // 2, w)
                crop = bgr_frame[chin:y1, x0:x1]
                if crop.size:
                    gkey, conf, label = self._fallback.classify(crop)
                    if gkey:
                        return (gkey, conf, label, {"source": "imagenet"})
            except Exception:
                pass
        return (None, 0.0, None, {"source": "none"})
