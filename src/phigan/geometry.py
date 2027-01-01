"""Small helpers for rotated boxes."""
from __future__ import annotations

import cv2
import numpy as np


def area(q: np.ndarray) -> float:
    return float(cv2.contourArea(q.astype(np.float32)))


def intersection(p: np.ndarray, q: np.ndarray) -> float:
    if (p.max(0) < q.min(0)).any() or (q.max(0) < p.min(0)).any():
        return 0.0
    return float(cv2.intersectConvexConvex(p.astype(np.float32), q.astype(np.float32))[0])


def iou(p: np.ndarray, q: np.ndarray) -> float:
    i = intersection(p, q)
    return i / max(1e-6, area(p) + area(q) - i)


def coverage(p: np.ndarray, q: np.ndarray) -> float:
    """Share of the smaller box that lies inside the other one."""
    return intersection(p, q) / max(1e-6, min(area(p), area(q)))


def crop(bgr: np.ndarray, q: np.ndarray) -> np.ndarray | None:
    """Straighten a rotated box, with a small margin."""
    q = np.float32(q)
    w = max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2]))
    h = max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))
    if min(w, h) < 8:
        return None
    m = max(2, 0.05 * min(w, h))
    target = np.float32([[m, m], [m + w, m], [m + w, m + h], [m, m + h]])
    return cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(q, target), (int(w + 2 * m), int(h + 2 * m)),
                               borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)


def crop_points(q: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map points from a `crop` back to the photo."""
    q = np.float32(q)
    w = max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2]))
    h = max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))
    m = max(2, 0.05 * min(w, h))
    source = np.float32([[m, m], [m + w, m], [m + w, m + h], [m, m + h]])
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), cv2.getPerspectiveTransform(source, q)).reshape(-1, 2)
