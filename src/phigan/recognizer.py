"""Phigan, the text reader. One picture in, characters in reading order out.

One backbone feeds two readers:
  * the character reader finds every character, classifies it and links the characters in reading order;
  * the line reader reads each line again as a sequence (CTC), using the same features.
Both readings are aligned by position and merged, so each character keeps its box, its probability and its alternatives.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

CELL = 16
LINE_SAMPLES = 12   # samples across a line, and per line thickness along it
MAX_STEPS = 672
FLOOR = -14.0
K = 12


@dataclass
class Char:
    text: str
    confidence: float
    box: tuple[float, float, float, float]      # x0, y0, x1, y1 in pixels of the picture that was read
    line: int
    alternatives: list[tuple[str, float]]


# --------------------------------------------------------------------------------------------------- picture -> network
def _grid(h: int, w: int, budget: int = 256) -> tuple[float, int, int]:
    lo, hi = 1e-4, 1000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.ceil(h * mid / 14) * math.ceil(w * mid / 14) <= budget:
            lo = mid
        else:
            hi = mid
    return lo * CELL / 14.0, math.ceil(h * lo / 14), math.ceil(w * lo / 14)


def _prepare(rgb: np.ndarray) -> tuple[np.ndarray, float, float]:
    h, w = rgb.shape[:2]
    s, gh, gw = _grid(h, w)
    rw, rh = max(1, min(gw * CELL, round(w * s))), max(1, min(gh * CELL, round(h * s)))
    small = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    a = np.empty((gh * CELL, gw * CELL, 3), np.uint8)
    a[:] = np.median(np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]]), 0).astype(np.uint8)
    a[:rh, :rw] = small
    return np.ascontiguousarray(a.transpose(2, 0, 1))[None], rw / w, rh / h


# ------------------------------------------------------------------------------------------------- character detection
def _nms(b: np.ndarray, s: np.ndarray, iou: float = 0.35, inside: float = 0.3) -> list[int]:
    order = np.argsort(-s, kind="stable")
    b = b[order]
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    inter = (np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
             * np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None))
    hx, hy = (b[:, 2] - b[:, 0]) * inside / 2, (b[:, 3] - b[:, 1]) * inside / 2
    near = (np.abs(cx[None] - cx[:, None]) <= hx[:, None]) & (np.abs(cy[None] - cy[:, None]) <= hy[:, None])
    drop = ~(inter / (area[:, None] + area[None] - inter + 1e-6) < iou) | near
    alive, keep = np.ones(len(b), bool), []
    for i in range(len(b)):
        if alive[i]:
            keep.append(int(order[i]))
            alive &= ~drop[i]
    return keep


def _find(heat: np.ndarray, box: np.ndarray, ruby: np.ndarray, threshold: float = 0.1, stride: int = 4):
    """Character boxes. Furigana (`ruby`) is detected and left out."""
    hm = heat[0]
    y, x = np.nonzero(hm > threshold)
    if not len(y):
        return None
    if len(y) > 2048:
        top = np.argsort(-hm[y, x], kind="stable")[:2048]
        y, x = y[top], x[top]
    t = box[:, y, x]
    cx, cy, w, h = (x + t[0]) * stride, (y + t[1]) * stride, np.exp(t[2]) * stride, np.exp(t[3]) * stride
    b = np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1).astype(np.float32)
    keep = [k for k in _nms(b, hm[y, x]) if ruby[0, y[k], x[k]] < 0.5]
    if not keep:
        return None
    b, score = b[keep], hm[y, x][keep]
    size = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    u = float(np.sort(size)[(len(size) - 1) // 2])
    geo = np.stack(((b[:, 0] + b[:, 2]) / 2 / u, (b[:, 1] + b[:, 3]) / 2 / u, np.clip(b[:, 2] - b[:, 0], 1, None) / u,
                    np.clip(b[:, 3] - b[:, 1], 1, None) / u), 1).astype(np.float32)
    return b, score, geo


# ------------------------------------------------------------------------------------------------------- reading order
def _log_softmax(a: np.ndarray, axis: int) -> np.ndarray:
    m = a.max(axis, keepdims=True)
    return a - m - np.log(np.exp(a - m).sum(axis, keepdims=True))


def _greedy(pair, start, end) -> list[int]:
    used = np.zeros(len(start), bool)
    cur = int(start.argmax())
    seq = [cur]
    used[cur] = True
    while not used.all():
        s = np.where(used, -np.inf, pair[cur])
        j = int(np.argmax(s))
        if end[cur] > s[j]:
            rest = np.where(~used)[0]
            j = int(rest[np.argmax(start[rest])])
        seq.append(j)
        used[j] = True
        cur = j
    return seq


def _order(pair: np.ndarray, start: np.ndarray, end: np.ndarray, width: int = 64) -> list[int]:
    """Most probable complete order: p(start) * product of p(next | current) * p(end | last)."""
    n = len(start)
    if n == 1:
        return [0]
    greedy = _greedy(pair, start, end)
    logp = np.empty((n, n + 1))
    logp[:, :n], logp[:, n] = pair, end
    logp[np.arange(n), np.arange(n)] = -1e4
    logp = _log_softmax(logp, 1)
    first = _log_softmax(np.asarray(start, np.float64), 0)

    def total(s):
        q = np.asarray(s)
        return float(first[q[0]] + logp[q[:-1], q[1:]].sum() + logp[q[-1], n])

    best = total(greedy)
    if best >= first.max() + logp.max(1).sum() - 1e-6:
        return greedy
    w = min(width, n)
    last = np.argsort(-first, kind="stable")[:w]
    score = first[last]
    used = np.zeros((w, n), bool)
    used[np.arange(w), last] = True
    path = last[:, None]
    for _ in range(n - 1):
        c = np.where(used, -np.inf, score[:, None] + logp[last, :n]).ravel()
        k = min(width, int(np.isfinite(c).sum()))
        ix = np.argpartition(-c, k - 1)[:k] if k < len(c) else np.argsort(-c)[:k]
        parent, last = ix // n, ix % n
        score, used = c[ix], used[parent]
        used[np.arange(k), last] = True
        path = np.concatenate((path[parent], last[:, None]), 1)
    beam = path[int(np.argmax(score + logp[last, n]))].tolist()
    return beam if total(beam) > best + 1e-9 else greedy


# --------------------------------------------------------------------------------------------------------------- lines
def _split_lines(b: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, bool | None]]:
    """Characters in reading order -> (indices, line box, vertical?)."""
    n = len(b)
    if n == 1:
        return [(np.array([0]), b[0], None)]
    c = (b[:, :2] + b[:, 2:]) / 2
    s = float(np.median(np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]))) + 1e-3
    d = np.diff(c, axis=0)
    near = np.abs(d).max(1) < 3 * s
    ax, ay = np.abs(d[:, 0]), np.abs(d[:, 1])
    vertical = int(((ay > ax) & (d[:, 1] > 0) & near).sum()) > int(((ax >= ay) & (d[:, 0] > 0) & near).sum())
    u, v = (d[:, 1], d[:, 0]) if vertical else (d[:, 0], d[:, 1])
    thick = np.median((b[:, 2] - b[:, 0]) if vertical else (b[:, 3] - b[:, 1]))
    cut = np.nonzero((u < -0.3 * s) | (np.abs(v) > 0.75 * max(thick, 0.5 * s)))[0] + 1
    return [(i, np.array([b[i, 0].min(), b[i, 1].min(), b[i, 2].max(), b[i, 3].max()], np.float32), vertical)
            for i in np.split(np.arange(n), cut)]


def _extend(b, vertical: bool, ends: float, sides: float, w: float, h: float) -> np.ndarray:
    x0, y0, x1, y1 = b
    t = (x1 - x0) if vertical else (y1 - y0)
    a, c = (sides * t, ends * t) if vertical else (ends * t, sides * t)
    return np.float32([max(0, x0 - a), max(0, y0 - c), min(w, x1 + a), min(h, y1 + c)])


def _sampling(b: np.ndarray, vertical: bool, shapes) -> list[np.ndarray]:
    """Where the line reader looks: LINE_SAMPLES points across the line, for every step along it."""
    length, thick = (b[3] - b[1], b[2] - b[0]) if vertical else (b[2] - b[0], b[3] - b[1])
    steps = int(min(MAX_STEPS, max(6, math.ceil(np.float32(length) / max(np.float32(2), np.float32(thick)) * LINE_SAMPLES))))
    t = np.broadcast_to((np.arange(steps, dtype=np.float32) + 0.5) / steps, (LINE_SAMPLES, steps))
    u = np.broadcast_to(((np.arange(LINE_SAMPLES, dtype=np.float32) + 0.5) / LINE_SAMPLES)[:, None], (LINE_SAMPLES, steps))
    along_x, along_y = (u, t) if vertical else (t, u)
    x, y = b[0] + along_x * (b[2] - b[0]), b[1] + along_y * (b[3] - b[1])
    return [np.stack((x / (w * s) * 2 - 1, y / (h * s) * 2 - 1), -1)[None].astype(np.float32) for (h, w), s in shapes]


# ------------------------------------------------------------------------------------------------------- merge readings
def _ctc_characters(logp: np.ndarray, ids: np.ndarray, blank: int) -> list[tuple[float, dict[int, float]]]:
    n, top, out, t = len(logp), ids[:, 0], [], 0
    while t < n:
        if top[t] == blank:
            t += 1
            continue
        u = t
        while u + 1 < n and top[u + 1] == top[t]:
            u += 1
        d: dict[int, float] = {}
        for w in range(max(0, t - 1), min(n, u + 2)):
            if (w < t or w > u) and top[w] != blank:
                continue
            for c, p in zip(ids[w], logp[w]):
                if c != blank:
                    d[int(c)] = max(d.get(int(c), FLOOR), float(p))
        out.append(((t + u + 1) / 2 / n, d))
        t = u + 1
    return out


def _align(a, b, size: float):
    """Pair characters of both readings by position. a: [(position, top id)], b: [(position, {id: logp})]."""
    n, m = len(a), len(b)
    cost, step = np.full((n + 1, m + 1), 1e9), np.zeros((n + 1, m + 1), np.int8)
    cost[0], cost[:, 0] = np.arange(m + 1) * 0.6, np.arange(n + 1) * 0.6
    for i in range(n):
        for j in range(m):
            agree = b[j][1].get(a[i][1], FLOOR) > -4
            c = min(1.3, abs(a[i][0] - b[j][0]) / size * 1.2) - 0.3 * agree
            o = (cost[i, j] + c, cost[i, j + 1] + 0.6, cost[i + 1, j] + 0.6)
            step[i + 1, j + 1] = int(np.argmin(o))
            cost[i + 1, j + 1] = min(o)
    i, j, out = n, m, []
    while i or j:
        k = step[i, j] if i and j else 1 if i else 2
        if k == 0:
            i, j = i - 1, j - 1
            out.append((i, j))
        elif k == 1:
            i -= 1
            out.append((i, None))
        else:
            j -= 1
            out.append((None, j))
    return out[::-1]


class Recognizer:
    """Reads one line, one speech bubble or any other small piece of text."""

    def __init__(self, sessions: dict, vocab: dict):
        self.s, self.vocab, self.reject, self.marks = sessions, vocab["characters"], vocab["reject_id"], vocab["mark_ids"]
        self.markable = {i for i, c in enumerate(self.vocab) if c in set(vocab["markable"])}

    def _classify(self, features: np.ndarray, line: bool):
        return self.s["classifier"].run(None, {"features": features, "line": np.array(float(line), np.float32)})

    def __call__(self, rgb: np.ndarray) -> list[Char]:
        if min(rgb.shape[:2]) < 6:
            return []
        x, sx, sy = _prepare(rgb)
        w, h = rgb.shape[1] * sx, rgb.shape[0] * sy
        heat, box, ruby, f4, f8, f16 = self.s["encoder"].run(None, {"image": x})
        found = _find(heat[0], box[0], ruby[0])
        if found is None:
            return []
        b, _, geo = found
        maps = {"f4": f4, "f8": f8, "f16": f16}
        features, mark, pair, start, end = self.s["chars"].run(None, {**maps, "boxes": b[None], "geo": geo[None]})
        logp, ids = self._classify(features, False)
        order = [i for i in _order(pair, start, end) if ids[i, 0] != self.reject]
        if not order:
            return []
        b, logp, ids, mark = b[order], logp[order], ids[order], mark[order]
        shapes = [(f.shape[-2:], s) for f, s in ((f4, 4), (f8, 8), (f16, 16))]
        out: list[Char] = []
        lines = _split_lines(b)
        for number, (index, bounds, vertical) in enumerate(lines):
            vertical = bool(h > 1.5 * w if vertical is None else vertical)
            alone = len(lines) == 1
            bounds = _extend(bounds, vertical, 9 if alone else 0.35, 0.16 if alone else 0.10, w, h)
            grids = _sampling(bounds, vertical, shapes)
            feats = self.s["lines"].run(None, {**maps, "grid4": grids[0], "grid8": grids[1], "grid16": grids[2],
                                               "vertical": np.array([vertical], np.int64)})[0]
            seq = _ctc_characters(*self._classify(feats, True), self.reject)
            out += self._merge(index, bounds, vertical, seq, b, logp, ids, mark, number)
        for c in out:
            c.box = tuple(float(v) for v in (c.box[0] / sx, c.box[1] / sy, c.box[2] / sx, c.box[3] / sy))
        return out

    def _merge(self, index, bounds, vertical, seq, b, logp, ids, mark, number) -> list[Char]:
        axis = 1 if vertical else 0
        lo, hi = bounds[axis], bounds[axis + 2]
        size = float(np.median(np.maximum(b[index, 2] - b[index, 0], b[index, 3] - b[index, 1])))
        one = [(float(b[i, axis] + b[i, axis + 2]) / 2, int(ids[i, 0])) for i in index]
        two = [(float(lo + p * (hi - lo)), d) for p, d in seq]
        out = []
        for i, j in _align(one, two, size):
            voiced = ""
            if j is None:                                   # only the character reader saw it: keep it when it is sure
                k = index[i]
                if logp[k, 0] < math.log(0.3):
                    continue
                cand = {int(c): float(p) for c, p in zip(ids[k], logp[k]) if c != self.reject}
            elif i is None:                                 # only the line reader saw it: it must be very sure
                cand = two[j][1]
                if max(cand.values()) < math.log(0.97):
                    continue
            else:
                k = index[i]
                x = dict(zip(map(int, ids[k]), map(float, logp[k])))
                y = two[j][1]
                cand = {c: 0.5 * max(x.get(c, FLOOR), FLOOR) + 0.5 * max(y.get(c, FLOOR), FLOOR)
                        for c in {**x, **y} if c != self.reject}
            top = sorted(cand.items(), key=lambda v: -v[1])[:K]
            if i is not None and j is not None:             # renormalise the geometric mean
                v = np.array([p for _, p in top])
                v = v - v[0] - math.log(np.exp(v - v[0]).sum())
                top = [(c, float(p)) for (c, _), p in zip(top, v)]
            if i is not None:
                k = index[i]
                where = tuple(float(v) for v in b[k])
                if mark[k, 1:].max() > 0.99 and top[0][0] in self.markable:
                    voiced = self.vocab[self.marks[int(mark[k, 1:].argmax())]]
            else:
                c = two[j][0]
                where = ((float(bounds[0]), c - size / 2, float(bounds[2]), c + size / 2) if vertical
                         else (c - size / 2, float(bounds[1]), c + size / 2, float(bounds[3])))
            out.append(Char(self.vocab[top[0][0]] + voiced, min(1.0, math.exp(top[0][1])), where, number,
                            [(self.vocab[c], min(1.0, math.exp(p))) for c, p in top[:5]]))
        return out
