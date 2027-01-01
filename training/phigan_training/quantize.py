"""4 and 8 bit weights in groups of 64 with one scale each. Training, export and the shipped files use the same rule."""
from __future__ import annotations

import re

import torch

GROUP, SMALLEST = 64, 4096
EIGHT_BITS = re.compile(r"tail\.cls|stem|baris\.ke|baris\.awal")        # the classifier and the first layers need more precision
RATIOS = (0.55, 0.65, 0.75, 0.85, 0.95, 1.0)


def is_quantized(w: torch.Tensor) -> bool:
    return w.is_floating_point() and w.ndim >= 2 and w.numel() >= SMALLEST


def quantize(name: str, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """-> integers [rows, columns], scales [rows, groups], bits, group size. The scale with the smallest error wins."""
    bits = 8 if EIGHT_BITS.search(name) else 4
    flat = w.float().reshape(w.shape[0], -1)
    size = GROUP if flat.shape[1] % GROUP == 0 else flat.shape[1]
    x, top = flat.reshape(-1, size), 2 ** (bits - 1) - 1
    peak = x.abs().amax(1, keepdim=True).clamp_min(1e-9)
    best, k, scale = torch.full_like(peak, 1e30), torch.zeros_like(x), peak.clone()
    for ratio in RATIOS:
        s = peak * ratio / top
        q = (x / s).round().clamp(-top - 1, top)
        e = ((q * s - x) ** 2).sum(1, keepdim=True)
        better = e < best
        best, k, scale = torch.where(better, e, best), torch.where(better, q, k), torch.where(better, s, scale)
    return k.reshape(flat.shape).to(torch.int8), scale.reshape(flat.shape[0], -1), bits, size


def fake_quantize(name: str, w: torch.Tensor) -> torch.Tensor:
    k, s, _, size = quantize(name, w)
    return (k.reshape(-1, size) * s.reshape(-1, 1)).reshape(w.shape).to(w.dtype)
