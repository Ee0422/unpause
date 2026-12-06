"""DeepFashion2 shirt detector: ONNX YOLOv8 detection, runs locally.

Detects actual garments (short sleeve top, long sleeve top, vest...) in the
torso region - a real clothing model instead of the ImageNet classifier.
Class indices (DeepFashion2): 0 short sleeve top, 1 long sleeve top,
2 short sleeve outwear, 3 long sleeve outwear, 4 vest, 5 sling, 6 pants,
7 skirt, 8 short sleeve dress, 9 long sleeve dress, 10 vest dress,
11 sling dress, 12 shorts... (model-dependent; confidence-filtered).
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "deepfashion2.onnx")

# DeepFashion2 class index -> (name, is_professional)
DF2_CLASSES = {
    0: ("short sleeve top", False),      # t-shirt
    1: ("long sleeve top", True),        # shirt-like, professional
    2: ("short sleeve outwear", True),   # jacket = professional
    3: ("long sleeve outwear", True),    # blazer/coat = professional
    4: ("vest", True),                   # waistcoat = professional
    5: ("sling top", False),
    6: ("pants", None),
    7: ("skirt", None),
    8: ("short sleeve dress", True),
    9: ("long sleeve dress", True),
    10: ("vest dress", True),
    11: ("sling dress", False),
    12: ("shorts", False),
}

# names we surface to the coaching layer (upper-body garments only)
UPPER_BODY = {0, 1, 2, 3, 4, 5}


class ShirtDetector:
    def __init__(self, model_path=None, conf=0.25):
        path = model_path or _MODEL_PATH
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.conf = conf

    def _preprocess(self, bgr, size=640):
        # brightness normalize for dark rooms: CLAHE on L channel (LAB)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6))
        l = clahe.apply(l)
        bgr = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        rgb = cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1)[None] / 255.0
        return blob.astype(np.float32)

    def detect(self, bgr_frame):
        """Returns list of (name, is_professional, conf, box). Upper-body only."""
        blob = self._preprocess(bgr_frame)
        out = self.sess.run(None, {self.input_name: blob})[0][0]  # [17, 8400]
        boxes = out[:4, :]          # cx, cy, w, h
        scores_all = out[4:, :]     # per-class scores
        cls_ids = np.argmax(scores_all, axis=0)
        confs = scores_all[cls_ids, np.arange(scores_all.shape[1])]
        mask = confs > self.conf
        boxes, cls_ids, confs = boxes[:, mask], cls_ids[mask], confs[mask]
        if len(boxes) == 0:
            return []
        # NMS
        x1 = boxes[0] - boxes[2] / 2
        y1 = boxes[1] - boxes[3] / 2
        x2 = boxes[0] + boxes[2] / 2
        y2 = boxes[1] + boxes[3] / 2
        keep = cv2.dnn.NMSBoxes([[int(a), int(b), int(w_), int(h_)]
                                 for a, b, w_, h_ in zip(x1, y1,
                                                         x2 - x1, y2 - y1)],
                                [float(c) for c in confs],
                                self.conf, 0.45)
        results = []
        if len(keep) == 0:
            return results
        for i in np.array(keep).flatten():
            cid = int(cls_ids[i])
            if cid in UPPER_BODY:
                name, prof = DF2_CLASSES[cid]
                results.append((name, prof, float(confs[i]),
                                [int(v) for v in (x1[i], y1[i],
                                                  x2[i] - x1[i], y2[i] - y1[i])]))
        return results

    def classify_torso(self, bgr_frame, face):
        """Detect the shirt in the frame; returns (name, prof, conf) of the
        largest upper-body garment, or (None, None, 0)."""
        dets = self.detect(bgr_frame)
        if not dets:
            return (None, None, 0.0)
        # largest by area = the shirt being worn (skip tiny background hits)
        best = max(dets, key=lambda d: d[3][2] * d[3][3])
        return (best[0], best[1], best[2])
