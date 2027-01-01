"""Handwriting drawn stroke by stroke from KanjiVG. Every picture gets its own random writer."""
from __future__ import annotations

import math
import pickle
from pathlib import Path

import cv2
import numpy as np

from .sentences import Sentences, is_kanji

N = 24                                          # points per stroke
SCALE = 2                                       # drawn larger, then reduced
DOTS = {"・": (0.5, 0.5, 0.05), ".": (0.2, 0.85, 0.04), ",": (0.2, 0.85, 0.05), "、": (0.2, 0.82, 0.1), "。": (0.22, 0.8, 0.1)}
ALIAS = {"（": "(", "）": ")", "！": "!", "？": "?", "：": ":", "，": ",", "．": ".", "￥": "¥"}


def _path(*points) -> np.ndarray:
    p = np.float32(points)
    return np.stack([np.interp(np.linspace(0, len(p) - 1, N), range(len(p)), p[:, j]) for j in (0, 1)], 1)


def _arc(x, y, rx, ry, a, b) -> np.ndarray:
    t = np.radians(np.linspace(a, b, N))
    return np.stack((x + rx * np.cos(t), y + ry * np.sin(t)), 1).astype(np.float32)


EXTRA = {
    "(": [_arc(0.85, 0.5, 0.42, 0.52, 120, 240)], ")": [_arc(0.15, 0.5, 0.42, 0.52, -60, 60)],
    "¥": [_path((0.15, 0.1), (0.5, 0.48)), _path((0.85, 0.1), (0.5, 0.48), (0.5, 0.92)), _path((0.24, 0.54), (0.76, 0.54)), _path((0.24, 0.7), (0.76, 0.7))],
    "→": [_path((0.05, 0.5), (0.95, 0.5)), _path((0.68, 0.28), (0.95, 0.5), (0.68, 0.72))],
    "↓": [_path((0.5, 0.05), (0.5, 0.95)), _path((0.28, 0.68), (0.5, 0.95), (0.72, 0.68))],
    "=": [_path((0.15, 0.4), (0.85, 0.4)), _path((0.15, 0.62), (0.85, 0.62))],
    "+": [_path((0.15, 0.5), (0.85, 0.5)), _path((0.5, 0.15), (0.5, 0.85))], "-": [_path((0.2, 0.5), (0.8, 0.5))],
    "×": [_path((0.2, 0.2), (0.8, 0.8)), _path((0.8, 0.2), (0.2, 0.8))], "/": [_path((0.8, 0.05), (0.2, 0.95))],
    "%": [_path((0.85, 0.08), (0.15, 0.92)), _arc(0.26, 0.26, 0.15, 0.17, 0, 360), _arc(0.74, 0.74, 0.15, 0.17, 0, 360)],
}


class Strokes:
    def __init__(self, file: Path):
        with open(file, "rb") as f:             # made on this machine by phigan_training.prepare
            self.shapes = pickle.load(f)
        self.shapes |= {c: s for c, s in EXTRA.items() if c not in self.shapes}
        self.shapes |= {a: self.shapes[b] for a, b in ALIAS.items() if a not in self.shapes and b in self.shapes}

    @staticmethod
    def _writer(r) -> dict:
        k = r.beta(1.6, 2.4)                    # 0 is neat, 1 is a scrawl
        return dict(mess=k, move=0.012 + 0.05 * k, turn=1.5 + 6 * k, scale=0.03 + 0.08 * k, smooth=r.uniform(0, 1 + 3.2 * k),
                    join=max(0, r.normal(0.25, 0.3)) * k * 1.6, pen=r.choice([0.022, 0.03, 0.038, 0.05, 0.07], p=[0.2, 0.3, 0.25, 0.15, 0.1]),
                    press=r.uniform(0, 0.7), slant=r.normal(0, 0.10), narrow=math.exp(r.normal(-0.03, 0.10)), kana=r.uniform(0.72, 0.96),
                    gap=r.uniform(-0.16, 0.12), rise=r.normal(0, 0.016), latin=r.uniform(0.5, 0.75), bend=r.normal(0, 0.02 + 0.025 * k, (2, 4, 4)),
                    split=r.uniform(0.05, 0.32) if r.random() < 0.35 else 0.0)

    def _character(self, r, c: str, w: dict) -> list[np.ndarray]:
        if c in DOTS:
            x, y, s = DOTS[c]
            x, y = r.normal((x, y), 0.03)
            return [_arc(x, y, s, s, 0, 360)] if c == "。" else [_path((x, y), (x + s, y + s * (1.3 if c == "、" else 0.4)))]
        strokes = [np.asarray(s, np.float32).copy() for s in self.shapes[c]]
        if w["split"] and is_kanji(c) and len(strokes) > 3 and r.random() < 0.7:        # wide gap between the two halves of a kanji
            for cut in np.linspace(0.32, 0.6, 8):
                left = [s[:, 0].mean() < cut for s in strokes]
                a, b = [s[:, 0].max() for s, q in zip(strokes, left) if q], [s[:, 0].min() for s, q in zip(strokes, left) if not q]
                if a and b and max(a) < min(b) + 0.1:
                    for s, q in zip(strokes, left):
                        s[:, 0] += 0 if q else w["split"]
                    break
        out, t = [], np.linspace(0, 1, N)
        for s in strokes:
            m, a = s.mean(0), np.deg2rad(r.normal(0, w["turn"]))
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            s = (s - m) * np.exp(r.normal(0, w["scale"], 2)) @ R.T + m + r.normal(0, w["move"], 2)
            if w["smooth"] > 0.3:
                k = np.exp(-np.arange(-6, 7) ** 2 / (2 * w["smooth"] ** 2))
                z = np.pad(s, ((6, 6), (0, 0)), "edge")
                s = np.stack([np.convolve(z[:, j], k / k.sum(), "valid") for j in (0, 1)], 1)
            out.append(s + r.normal(0, w["move"] * 0.5, (1, 2)) * np.sin(math.pi * t)[:, None])
        p = np.clip(np.concatenate(out), 0, 1) * 3              # the same smooth distortion for all characters of one writer
        i = np.minimum(p.astype(int), 2)
        f, B = p - i, w["bend"]
        d = sum(B[:, i[:, 1] + a, i[:, 0] + b] * ((f[:, 1] if a else 1 - f[:, 1]) * (f[:, 0] if b else 1 - f[:, 0])) for a in (0, 1) for b in (0, 1)).T
        return [s + d[n * N:(n + 1) * N] for n, s in enumerate(out)]

    def sample(self, r: np.random.Generator, sentences: Sentences):
        s = sentences.sentence(r)
        n = int(r.integers(4, 34))
        a = int(r.integers(0, max(1, len(s) - n + 1)))
        text = [c for c in s[a:a + n] if c in self.shapes or c in DOTS]
        if not text:
            return None
        w, vertical, u = self._writer(r), bool(r.random() < 0.22), r.uniform(34, 60) * SCALE
        x = y = u * 0.6
        pen, sway, paths, boxes = max(1.2 * SCALE, w["pen"] * u), 0.0, [], []
        for c in text:
            kana = "\u3041" <= c <= "\u30ff"
            z = (w["kana"] if kana or c in DOTS else w["latin"] if c.isascii() else 1.0) * math.exp(r.normal(0, 0.03 + 0.05 * w["mess"]))
            strokes = self._character(r, c, w)
            p = np.concatenate(strokes)
            thin, x0 = c.isascii() or c in DOTS, p[:, 0].min()
            width = ((p[:, 0].max() - x0 + 0.16) if thin else max(1.0, p[:, 0].max() + 0.04)) * z * w["narrow"] * u
            sway = (sway + r.normal(0, 0.004 + 0.02 * w["mess"]) * u) * 0.9
            done = []
            for q in strokes:
                q = q.copy()
                if thin and not vertical:
                    q[:, 0] += 0.08 - x0
                q *= z * u * np.array([w["narrow"], 1.0])
                q[:, 1] += (1 - z) * u * (0.9 if c in DOTS else 0.5)
                q[:, 0] += w["slant"] * (u * 0.5 - q[:, 1]) + ((1 - z * w["narrow"]) * u * 0.5 if vertical else 0)
                done.append(q + ([x + sway, y] if vertical else [x, y + sway + w["rise"] * (x - u)]))
            for j, q in enumerate(done):
                paths.append((q, 1.0))
                if j + 1 < len(done) and r.random() < w["join"] and np.hypot(*(done[j + 1][0] - q[-1])) < 0.55 * u:
                    t = np.linspace(0, 1, N)[:, None]           # the pen was not lifted between two strokes
                    paths.append((q[-1] + (done[j + 1][0] - q[-1]) * t + np.sin(math.pi * t) * r.normal(0, 0.05 * u, 2), r.uniform(0.35, 0.8)))
            p = np.concatenate(done)
            boxes.append((*(p.min(0) - pen / 2), *(p.max(0) + pen / 2)))
            m = 1.05 + max(0, w["gap"]) if thin else 1 + w["gap"] + r.normal(0, 0.04 + 0.05 * w["mess"])
            if vertical:
                y += (0.55 * u if c in DOTS else z * u) * m
            else:
                x += width * m
        every = np.concatenate([q for q, _ in paths])
        lo, hi = every.min(0) - u * r.uniform(0.12, 0.6, 2), every.max(0) + u * r.uniform(0.12, 0.6, 2)
        W, H = (int(v) + 2 for v in hi - lo)
        ink, t = np.zeros((H, W), np.uint8), np.linspace(0, 1, N)
        for q, e in paths:
            thick = pen * e * (1 + w["press"] * (0.35 - np.abs(t - 0.25))) * (1 + r.normal(0, 0.06, N))
            k = np.round((q - lo) * 8).astype(np.int32)
            for i in range(N - 1):
                cv2.line(ink, tuple(k[i].tolist()), tuple(k[i + 1].tolist()), 255, max(1, int(round(thick[i]))), cv2.LINE_AA, 3)
        ink = cv2.resize(ink, (max(8, W // SCALE), max(8, H // SCALE)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        boxes = (np.float32(boxes) - np.r_[lo, lo].astype(np.float32)) / SCALE
        return self._paper(r, ink, u / SCALE, vertical), text, boxes, np.zeros(len(text), bool), vertical

    @staticmethod
    def _paper(r, ink, size, vertical):
        h, w = ink.shape
        board = r.random() < 0.07
        base = np.array([r.uniform(20, 70), r.uniform(50, 90), r.uniform(30, 75)]) if board else r.uniform(190, 255) + r.normal(0, 6, 3)
        y, x = np.mgrid[:h, :w] / max(h, w)
        paper = np.ones((h, w, 3)) * base * (1 + r.normal(0, 0.10) * x + r.normal(0, 0.10) * y)[..., None]
        paper += cv2.GaussianBlur(r.normal(0, r.uniform(2, 9), (h, w)).astype(np.float32), (0, 0), r.uniform(0.5, 1.6))[..., None]
        q = r.random()
        if not board and q < 0.42:                      # ruled paper, sometimes a grid
            gap, rule = size * r.uniform(1, 1.5), r.uniform(120, 210, 3)
            for v in np.arange(r.uniform(0, gap), w if vertical else h, gap).astype(int):
                (paper[:, v] if vertical else paper[v])[:] = rule
            if q < 0.1:
                for v in np.arange(r.uniform(0, gap), h if vertical else w, gap).astype(int):
                    (paper[v] if vertical else paper[:, v])[:] = rule
        inks = (np.full(3, r.uniform(10, 75)), np.array([r.uniform(10, 50), r.uniform(20, 70), r.uniform(90, 170)]), np.array([r.uniform(140, 210), r.uniform(15, 55), r.uniform(20, 60)]))
        color = np.full(3, r.uniform(200, 250)) if board else inks[r.choice(3, p=[0.68, 0.22, 0.10])]
        a = np.clip(ink * r.uniform(0.6, 1.0), 0, 1)[..., None]
        im = np.clip(paper * (1 - a) + color * a, 0, 255).astype(np.uint8)
        return cv2.imdecode(cv2.imencode(".jpg", im, [1, int(r.integers(35, 95))])[1], 1) if r.random() < 0.5 else im
