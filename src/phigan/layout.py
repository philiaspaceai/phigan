"""Puts boxes that were read one by one back together: boxes -> lines -> paragraphs, for horizontal and vertical text."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Run:
    center: np.ndarray
    along: np.ndarray           # reading direction
    across: np.ndarray
    length: float
    thickness: float
    vertical: bool
    members: list[int]


def _run(q: np.ndarray, vertical: bool, i: int) -> Run:
    q = np.float32(q)
    u = (q[3] - q[0] + q[2] - q[1]) if vertical else (q[1] - q[0] + q[2] - q[3])
    v = (q[1] - q[0] + q[2] - q[3]) if vertical else (q[3] - q[0] + q[2] - q[1])
    length, thick = float(np.linalg.norm(u)) / 2 + 1e-6, float(np.linalg.norm(v)) / 2 + 1e-6
    return Run(q.mean(0), u / (2 * length), v / (2 * thick), length, thick, vertical, [i])


def _link(pairs: list[tuple[float, int, int]], n: int) -> list[list[int]]:
    """Cheapest links first, every item gets at most one successor and one predecessor, no loops."""
    after: dict[int, int] = {}
    before: dict[int, int] = {}
    for _, i, k in sorted(pairs):
        if i in after or k in before:
            continue
        a = k
        while a in after and a != i:
            a = after[a]
        if a != i:
            after[i], before[k] = k, i
    out = []
    for i in range(n):
        if i not in before:
            r = [i]
            while r[-1] in after:
                r.append(after[r[-1]])
            out.append(r)
    return out


def lines(quads: list[np.ndarray], vertical: list[bool], gap: float = 5.0, gap_vertical: float = 1.2) -> list[Run]:
    """Join boxes that continue each other on the same line."""
    g = [_run(q, v, i) for i, (q, v) in enumerate(zip(quads, vertical))]
    pairs = []
    for i, a in enumerate(g):
        for k, b in enumerate(g):
            if i == k or a.vertical != b.vertical or not 1 / 1.8 < b.thickness / a.thickness < 1.8 or float(a.along @ b.along) < 0.94:
                continue
            d = b.center - a.center
            step = float(d @ a.along)
            space, off = step - (a.length + b.length) / 2, abs(float(d @ a.across))
            big, small = max(a.thickness, b.thickness), min(a.thickness, b.thickness)
            if step > 0 and off < 0.5 * big and -0.8 * big < space < (gap_vertical if a.vertical else gap) * small:
                pairs.append((space + off, i, k))
    out = []
    for r in _link(pairs, len(g)):
        a = g[r[0]]
        pos = [(float((g[k].center - a.center) @ a.along), g[k].length / 2) for k in r]
        lo, hi = min(p - h for p, h in pos), max(p + h for p, h in pos)
        out.append(Run(a.center + a.along * (lo + hi) / 2, a.along, a.across, hi - lo,
                       float(np.median([g[k].thickness for k in r])), a.vertical, r))
    return out


def paragraphs(runs: list[Run], spacing: float = 2.2) -> list[list[int]]:
    """Join neighbouring lines of similar size. Vertical lines continue to the left."""
    pairs = []
    for i, a in enumerate(runs):
        down = -a.across if a.vertical else a.across
        for k, b in enumerate(runs):
            if i == k or a.vertical != b.vertical or not 1 / 1.5 < b.thickness / a.thickness < 1.5:
                continue
            d = b.center - a.center
            y, x = float(d @ down), float(d @ a.along)
            shared = min(x + b.length / 2, a.length / 2) - max(x - b.length / 2, -a.length / 2)
            big = max(a.thickness, b.thickness)
            if 0.5 * big < y < spacing * big and shared > 0.5 * min(a.length, b.length):
                pairs.append((y + abs(x - b.length / 2 + a.length / 2) * 0.3, i, k))
    return _link(pairs, len(runs))
