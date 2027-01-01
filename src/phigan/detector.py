"""Text finder: PP-OCRv6 detection network + DB post-processing. Returns rotated boxes, it does not read anything."""
from __future__ import annotations

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def order_corners(q: np.ndarray) -> np.ndarray:
    """Corners in the order top-left, top-right, bottom-right, bottom-left."""
    s = q[np.argsort(q[:, 0], kind="stable")]
    left, right = s[:2], s[2:]
    left, right = left[np.argsort(left[:, 1], kind="stable")], right[np.argsort(right[:, 1], kind="stable")]
    return np.stack((left[0], right[0], right[1], left[1])).astype(np.float32)


class Detector:
    def __init__(self, session, threshold: float = 0.2, box_threshold: float = 0.45, unclip: float = 1.4, widen: float = 0.2):
        self.session, self.input = session, session.get_inputs()[0].name
        self.threshold, self.box_threshold, self.unclip, self.widen = threshold, box_threshold, unclip, widen

    def probability(self, bgr: np.ndarray, side: int) -> np.ndarray:
        h, w = bgr.shape[:2]
        r = min(2.0, side / max(h, w))
        H, W = (max(32, round(v * r / 32) * 32) for v in (h, w))
        x = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC)
        # PP-OCR detection networks are fed BGR images normalised with the ImageNet constants in this order.
        x = ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        return self.session.run(None, {self.input: x})[0][0, 0]

    def __call__(self, bgr: np.ndarray, side: int) -> list[tuple[np.ndarray, float]]:
        p = self.probability(bgr, side)
        H, W = p.shape
        scale = np.array([bgr.shape[1] / W, bgr.shape[0] / H], np.float32)
        contours, _ = cv2.findContours((p > self.threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            (cx, cy), (a, b), angle = cv2.minAreaRect(c)
            a, b = a + 1e-6, b + 1e-6
            if min(a, b) < 3:
                continue
            q = cv2.boxPoints(((cx, cy), (a + 1, b + 1), angle))
            x0, y0 = np.maximum(np.floor(q.min(0)).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, (W, H))
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(mask, np.round(q - (x0, y0)).astype(np.int32), 1)
            score = float(cv2.mean(p[y0:y1, x0:x1], mask)[0]) if mask.any() else 0.0
            if score < self.box_threshold:
                continue
            e = a * b * self.unclip / (2 * (a + b))
            f = self.widen * (min(a, b) + 2 * e)
            size = (a + 2 * e + (f if a >= b else 0), b + 2 * e + (f if b > a else 0))
            out.append((order_corners(cv2.boxPoints(((cx, cy), size, angle)) * scale), score))
        return out
