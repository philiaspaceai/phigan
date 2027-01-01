"""Training data: your own labelled pictures plus synthetic ones, packed into batches of one shape.

A data set is a folder with `labels.jsonl` and pictures. One picture per line:

    {"image": "0001.png", "text": "営業時間", "vertical": false}
    {"image": "0002.png", "text": "定休日", "boxes": [[4, 3, 30, 29], [31, 3, 58, 30], [59, 2, 86, 30]]}

`text` is in reading order. With `boxes` (one x0, y0, x1, y1 per character of `text`, in pixels) both readers learn from the picture.
Without them only the line reader does, and the picture has to hold a single line; say whether it is `vertical`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import MAX_STEPS, SAMPLES
from .text import normalize_label

CELL = 16
# Training pictures use 31 shapes instead of every possible one, so that batches fill up. All are 256 cells or a little less.
SHAPES = sorted({(a, 256 // a) for a in range(1, 17)} | {(256 // a, a) for a in range(1, 17)})
MAX_CHARS, MAX_LINE = 90, 72


def fit(rgb: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Resize and pad to the best of SHAPES. Returns the picture [3, H, W] and the two scales."""
    h, w = rgb.shape[:2]
    s, gh, gw = max((min(a * CELL / h, b * CELL / w), a, b) for a, b in SHAPES)
    rw, rh = max(1, min(gw * CELL, round(w * s))), max(1, min(gh * CELL, round(h * s)))
    k = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    a = np.empty((gh * CELL, gw * CELL, 3), np.uint8)
    a[:] = np.median(np.concatenate([k[0], k[-1], k[:, 0], k[:, -1]]), 0).astype(np.uint8)
    a[:rh, :rw] = k
    return a.transpose(2, 0, 1), rw / w, rh / h


def split_lines(boxes: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, bool | None]]:
    """Characters in reading order -> (indices, line box, vertical?). The same rule as in `phigan.recognizer`."""
    n = len(boxes)
    if n == 1:
        return [(np.array([0]), boxes[0], None)]
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    s = float(np.median(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]))) + 1e-3
    d = np.diff(c, axis=0)
    near = np.abs(d).max(1) < 3 * s
    ax, ay = np.abs(d[:, 0]), np.abs(d[:, 1])
    vertical = int(((ay > ax) & (d[:, 1] > 0) & near).sum()) > int(((ax >= ay) & (d[:, 0] > 0) & near).sum())
    u, v = (d[:, 1], d[:, 0]) if vertical else (d[:, 0], d[:, 1])
    thick = np.median((boxes[:, 2] - boxes[:, 0]) if vertical else (boxes[:, 3] - boxes[:, 1]))
    cut = np.nonzero((u < -0.3 * s) | (np.abs(v) > 0.75 * max(thick, 0.5 * s)))[0] + 1
    return [(i, np.r_[boxes[i, :2].min(0), boxes[i, 2:].max(0)].astype(np.float32), vertical) for i in np.split(np.arange(n), cut)]


def extend(b, vertical: bool, start: float, end: float, sides: float, w: float, h: float) -> np.ndarray:
    x0, y0, x1, y1 = b
    t = (x1 - x0) if vertical else (y1 - y0)
    b = (x0 - sides * t, y0 - start * t, x1 + sides * t, y1 + end * t) if vertical else \
        (x0 - start * t, y0 - sides * t, x1 + end * t, y1 + sides * t)
    return np.float32([max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])])


# ------------------------------------------------------------------------------------------------------- augmentation
def photo_noise(r: np.random.Generator, im: np.ndarray) -> np.ndarray:
    if r.random() < 0.5:
        im = np.clip(im.astype(np.float32) * r.uniform(0.65, 1.25) + r.uniform(-25, 25), 0, 255).astype(np.uint8)
    if r.random() < 0.15:
        im = cv2.GaussianBlur(im, (0, 0), r.uniform(0.4, 1.3))
    if r.random() < 0.12:
        im = 255 - im
    if r.random() < 0.3:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [1, int(r.integers(30, 90))])[1], 1)
    return im


def warp(r: np.random.Generator, im: np.ndarray, strength: float) -> np.ndarray:
    """Slight slant, stretch and waves: one sample of handwriting becomes many. Only for pictures without boxes."""
    h, w = im.shape[:2]
    a, g = np.deg2rad(r.normal(0, 1.6) * strength), r.normal(0, 0.07) * strength
    sx, sy = np.exp(r.normal(0, 0.10 * strength, 2))
    M = np.float32([[sx * np.cos(a), -np.sin(a) + g, 0], [np.sin(a), sy * np.cos(a), 0]])
    q = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) @ M[:, :2].T
    lo = q.min(0)
    W, H = (max(8, int(v) + 1) for v in q.max(0) - lo)
    M[:, 2] = -lo
    im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if r.random() < 0.6 * strength:
        h, w = im.shape[:2]
        m, k = min(h, w), max(2, int(max(h, w) / min(h, w) * 2))
        d = cv2.resize(r.normal(0, 0.035 * m * strength, (2 if w > h else k, k if w > h else 2, 2)).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        im = cv2.remap(im, x + d[..., 0], y + d[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return im


def shrink(r: np.random.Generator, im: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Like small text in a photo: characters of only 9 to 28 pixels, slightly blurred and compressed."""
    s = float(np.median(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])))
    z = r.uniform(9, 28) / max(s, 1)
    h, w = im.shape[:2]
    if z >= 0.95 or min(h, w) * z < 8:
        return im, boxes
    k = cv2.resize(im, (max(8, round(w * z)), max(8, round(h * z))),
                   interpolation=[cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC][r.integers(3)])
    if r.random() < 0.45:
        k = cv2.GaussianBlur(k, (0, 0), r.uniform(0.3, 0.8))
    if r.random() < 0.6:
        k = cv2.imdecode(cv2.imencode(".jpg", k, [1, int(r.integers(45, 95))])[1], 1)
    return k, boxes * np.float32([k.shape[1] / w, k.shape[0] / h] * 2)


def margin(r: np.random.Generator, im: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left, top, right, bottom = (int(v) for v in r.uniform(0, 0.10, 4) * min(im.shape[:2]))
    return cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_REPLICATE), boxes + np.float32([left, top] * 2)


# ------------------------------------------------------------------------------------------------------------ samples
class Folder:
    """A labelled folder, see the top of this file."""

    def __init__(self, folder: str | Path, index: dict[str, int]):
        self.folder, self.items, skipped = Path(folder), [], 0
        for line in (self.folder / "labels.jsonl").read_text("utf-8").splitlines():
            if not line.strip():
                continue
            x = json.loads(line)
            if "boxes" in x:
                text = [normalize_label(c) for c in x["text"]]
                ok = len(text) == len(x["boxes"]) <= MAX_CHARS and all(len(c) == 1 and c in index for c in text)
            else:
                text = list(normalize_label(x["text"]))
                ok = len(text) <= MAX_LINE and all(c in index for c in text)
            if ok and text:
                self.items.append((x["image"], text, x.get("boxes"), bool(x.get("vertical"))))
            else:
                skipped += 1
        print(f"{folder}: {len(self.items)} pictures, {skipped} skipped (too long, or characters the model does not have)", flush=True)
        if not self.items:
            raise ValueError(f"{folder}: nothing to train on")

    def sample(self, r: np.random.Generator):
        name, text, boxes, vertical = self.items[r.integers(len(self.items))]
        im = cv2.imread(str(self.folder / name), cv2.IMREAD_COLOR)
        if im is None or min(im.shape[:2]) < 8:
            return None
        im = im[:, :, ::-1]
        if boxes is None:
            im = warp(r, np.ascontiguousarray(im), 0.5)
            whole = np.float32([[0, 0, *([min(im.shape[:2])] * 2)]])
            im = photo_noise(r, im)
            if r.random() < 0.4:
                im, _ = shrink(r, im, whole)
            return im, text, None, None, vertical
        im, boxes = margin(r, np.ascontiguousarray(im), np.float32(boxes))
        im = photo_noise(r, im)
        if r.random() < 0.4:
            im, boxes = shrink(r, im, boxes)
        return im, text, boxes, np.zeros(len(text), bool), vertical


def make_sample(r, raw, index):
    """-> (shape, dict) ready for `collate`, or None."""
    if raw is None:
        return None
    im, text, boxes, ruby, vertical = raw
    if not text or len(text) > MAX_CHARS or any(c not in index for c in text):
        return None
    x, sx, sy = fit(np.ascontiguousarray(im))
    w, h = min(x.shape[2], im.shape[1] * sx), min(x.shape[1], im.shape[0] * sy)
    ids = np.array([index[c] for c in text])
    if boxes is None:
        return x.shape, dict(x=x, boxes=None, lines=[(np.float32([0, 0, w, h]), vertical, ids)])
    boxes = boxes * np.float32([sx, sy, sx, sy])
    if ruby.all() or (boxes[:, 2] - boxes[:, 0]).max() < 5:
        return None
    lines, parts = [], split_lines(boxes[~ruby])
    for i, b, v in parts:
        if len(i) > MAX_LINE:
            continue
        v = h > 1.5 * w if v is None else v
        a, z = (9, 9) if len(parts) == 1 and r.random() < 0.6 else r.uniform(0, 0.5, 2)
        lines.append((extend(b, v, a, z, r.uniform(-0.03, 0.22), w, h), bool(v), ids[~ruby][i]))
    return x.shape, dict(x=x, boxes=boxes, ruby=ruby, ids=ids, lines=lines)


def collate(samples: list[dict]) -> dict[str, torch.Tensor]:
    out = dict(x=np.stack([s["x"] for s in samples]))
    if samples[0]["boxes"] is not None:
        out |= _character_targets(samples, *out["x"].shape[2:])
    lines = [(i, *v) for i, s in enumerate(samples) for v in s["lines"] if min(v[0][2] - v[0][0], v[0][3] - v[0][1]) >= 3]
    keep = []
    for q in lines:
        b, v, ids = q[1:]
        steps = min(MAX_STEPS, ((b[3] - b[1]) / (b[2] - b[0]) if v else (b[2] - b[0]) / (b[3] - b[1])) * SAMPLES)
        if steps >= len(ids) + int((ids[1:] == ids[:-1]).sum()) + 2:        # CTC needs room for repeated characters
            keep.append(q)
    keep = keep[:80]
    longest = max([len(q[3]) for q in keep] + [1])
    target = np.zeros((len(keep), longest), np.int64)
    for a, q in enumerate(keep):
        target[a, :len(q[3])] = q[3]
    out |= dict(line_image=np.array([q[0] for q in keep], np.int64), line_vertical=np.array([q[2] for q in keep], bool),
                line_box=np.stack([q[1] for q in keep]).astype(np.float32) if keep else np.zeros((0, 4), np.float32),
                line_text=target, line_length=np.array([len(q[3]) for q in keep], np.int64))
    return {k: torch.from_numpy(v) for k, v in out.items()}


def _character_targets(samples, H, W):
    """Heat map with one peak per character, box regression around the peak, furigana map."""
    h, w, n = H // 4, W // 4, len(samples)
    heat, weight, ruby = (np.zeros((n, h, w), np.float32) for _ in range(3))
    box = np.zeros((n, 4, h, w), np.float32)
    N = max(int((~s["ruby"]).sum()) for s in samples)
    boxes, ids, mask = np.tile(np.float32([0, 0, 16, 16]), (n, N, 1)), np.full((n, N), -1, np.int64), np.zeros((n, N), bool)
    for i, s in enumerate(samples):
        for (x0, y0, x1, y1), small in zip(s["boxes"] / 4, s["ruby"]):
            cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, max(0.3, x1 - x0), max(0.3, y1 - y0)
            sx, sy, a, b = max(0.45, bw / 13), max(0.45, bh / 13), int(cx), int(cy)
            if not (0 <= a < w and 0 <= b < h):
                continue
            p, q = int(3 * sx) + 1, int(3 * sy) + 1
            X0, X1, Y0, Y1 = max(0, a - p), min(w, a + p + 1), max(0, b - q), min(h, b + q + 1)
            x, y = np.arange(X0, X1), np.arange(Y0, Y1)
            g = np.exp(-((y - b)[:, None] ** 2 / (2 * sy * sy) + (x - a)[None] ** 2 / (2 * sx * sx)))
            z = heat[i, Y0:Y1, X0:X1]
            mine = g > z
            z[mine] = g[mine]
            mine &= g > 0.06
            values = (np.broadcast_to(cx - x[None], g.shape), np.broadcast_to(cy - y[:, None], g.shape),
                      np.full(g.shape, math.log(bw)), np.full(g.shape, math.log(bh)))
            for t, v in enumerate(values):
                box[i, t, Y0:Y1, X0:X1][mine] = v[mine]
            weight[i, Y0:Y1, X0:X1][mine] = g[mine]
            ruby[i, Y0:Y1, X0:X1][mine] = small
        u = ~s["ruby"]
        m = int(u.sum())
        boxes[i, :m], ids[i, :m], mask[i, :m] = s["boxes"][u], s["ids"][u], True
    return dict(heat=heat, box=box, weight=weight, ruby=ruby, boxes=boxes, ids=ids, mask=mask)


class Batches(torch.utils.data.IterableDataset):
    """Endless batches. `sources`: [(share, factory)], where factory(index) returns something with `.sample(rng)`."""

    def __init__(self, sources, index: dict[str, int], pixels: int = 16 * 65536, seed: int = 0):
        self.sources, self.index, self.pixels, self.seed = sources, index, pixels, seed

    def __iter__(self):
        cv2.setNumThreads(1)
        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        made = [f(self.index) for _, f in self.sources]
        p = np.array([s for s, _ in self.sources], float)
        p /= p.sum()
        waiting: dict = {}
        while True:
            s = make_sample(r, made[r.choice(len(made), p=p)].sample(r), self.index)
            if s is None:
                continue
            key = (s[0], s[1]["boxes"] is None)
            group = waiting.setdefault(key, [])
            group.append(s[1])
            if len(group) * s[0][1] * s[0][2] >= self.pixels:
                yield collate(waiting.pop(key))
            elif sum(map(len, waiting.values())) > 600:             # do not let rare shapes pile up
                yield collate(waiting.pop(max(waiting, key=lambda k: len(waiting[k]))))
