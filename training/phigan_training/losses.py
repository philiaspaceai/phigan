"""What Phigan is trained on: where the characters are, what they are, their order, and every line as a sequence."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _false_peaks(p, box, boxes, mask, k: int = 8):
    """Places the model takes for a character but that are none: they are taught to be the reject class."""
    n, h, w = p.shape
    q = torch.where((p > 0.1) & (p == F.max_pool2d(p[:, None], 3, 1, 1)[:, 0]), p, 0.0).flatten(1)
    s, i = q.topk(min(160, h * w), 1)
    y, x = i // w, i % w
    b = box.flatten(2).gather(2, i[:, None].expand(-1, 4, -1))
    cx, cy, bw, bh = (x + b[:, 0]) * 4, (y + b[:, 1]) * 4, b[:, 2].clamp(-3, 5).exp() * 4, b[:, 3].clamp(-3, 5).exp() * 4
    c = torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1)
    area = lambda z: (z[..., 2:] - z[..., :2]).clamp(min=0).prod(-1)
    inter = (torch.minimum(c[:, :, None, 2:], boxes[:, None, :, 2:]) - torch.maximum(c[:, :, None, :2], boxes[:, None, :, :2])).clamp(min=0).prod(-1)
    iou = (inter / (area(c)[:, :, None] + area(boxes)[:, None] - inter + 1e-6)).masked_fill(~mask[:, None], 0.0)
    centre = torch.stack((cx, cy), -1)
    true = (boxes[..., :2] + boxes[..., 2:]) / 2
    nearest = torch.cdist(centre.float(), true.float()).masked_fill(~mask[:, None], 1e9).argmin(-1)
    pick = nearest[..., None].expand(-1, -1, 2)
    size = (boxes[..., 2:] - boxes[..., :2]).gather(1, pick)
    off = (centre - true.gather(1, pick)).abs()
    ok = (s > 0.1) & (iou.amax(-1) < 0.4) & ~(off < 0.18 * size).all(-1) & (area(c) > 6)
    s, i = torch.where(ok, s, 0.0).topk(min(k, s.shape[1]), 1)
    return c.gather(1, i[..., None].expand(-1, -1, 4)), s > 0, nearest.gather(1, i)


def line_loss(model, T, f4, f8, f16):
    if not len(T["line_image"]):
        return f4.new_zeros(())
    c, steps = model.read_lines(f4, f8, f16, T["line_image"], T["line_box"], T["line_vertical"])
    n = T["line_length"]
    ctc = F.ctc_loss(c.float().log_softmax(-1).transpose(0, 1), T["line_text"], steps, n, blank=model.reject, reduction="none", zero_infinity=True)
    return 0.5 * (ctc / n.clamp(min=1)).mean() + 0.5 * ctc.sum() / n.sum()


def loss(model, T: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    h, b, rb, f4, f8, f16 = model.dense(T["x"])
    if "heat" not in T:                                     # pictures without character boxes
        line = line_loss(model, T, f4, f8, f16)
        return line, dict(line=line)
    p = h[:, 0].float().sigmoid().clamp(1e-5, 1 - 1e-5)
    peak = T["heat"] >= 0.999
    heat = -torch.where(peak, (1 - p) ** 2 * p.log(), (1 - T["heat"]) ** 4 * p ** 2 * (1 - p).log()).sum() / peak.sum().clamp(min=1)
    w, s = T["weight"], T["weight"].sum().clamp(min=1)
    box = ((b - T["box"]).abs() * w[:, None]).sum() / s
    ruby = (F.binary_cross_entropy_with_logits(rb[:, 0].float(), T["ruby"], reduction="none") * w).sum() / s

    boxes, mask, ids = T["boxes"], T["mask"], T["ids"]
    size = torch.cat((boxes[..., 2:] - boxes[..., :2],) * 2, -1)
    shaken = boxes + torch.randn_like(boxes) * 0.045 * size * (torch.rand(len(boxes), 1, 1, device=boxes.device) < 0.8)
    place = torch.arange(mask.shape[1], device=boxes.device)[None].expand(len(boxes), -1).float()
    with torch.no_grad():
        wrong, there, nearest = _false_peaks(p, b.float(), boxes, mask)
    empty = torch.tensor([0.0, 0, 16, 16], device=boxes.device)
    J = torch.cat((torch.where(mask[..., None], shaken, boxes), torch.where(there[..., None], wrong, empty)), 1)
    ids = torch.cat((ids, torch.where(there, model.reject, -1)), 1)
    place = torch.cat((place, nearest.float() + 0.5), 1)
    M = torch.cat((mask, there), 1)
    place = place.masked_fill(~M, 1e6)
    z = (J[..., 2:] - J[..., :2]).clamp(min=1)
    unit = torch.nanquantile(z.max(-1)[0].masked_fill(~M, float("nan")), 0.5, -1, interpolation="lower")[:, None, None].clamp(min=1e-3)
    geo = torch.where(M[..., None], torch.cat(((J[..., :2] + J[..., 2:]) / 2, z), -1) / unit, torch.ones_like(J))

    c, _, pair, start, end = model.read_characters(f4, f8, f16, J, geo, M)
    char = F.cross_entropy(c.float().flatten(0, 1), ids.flatten(), ignore_index=-1, label_smoothing=0.02)
    n, N = M.sum(1), M.shape[1]
    q = pair.float().masked_fill(~M[:, None], -1e4) - torch.eye(N, device=pair.device) * 1e4
    q = torch.cat((q, end.float()[..., None]), -1)
    order = place.argsort(dim=1, stable=True)
    follow = torch.cat((order[:, 1:], order[:, :1]), 1)
    follow[torch.arange(len(n), device=n.device), n - 1] = N
    t = torch.full_like(order, -1).scatter(1, order, follow).masked_fill(~M, -1)
    chain = F.cross_entropy(q.flatten(0, 1), t.flatten(), ignore_index=-1) + F.cross_entropy(start.float().masked_fill(~M, -1e4), order[:, 0])
    line = line_loss(model, T, f4, f8, f16)
    total = heat + 0.5 * box + 0.5 * ruby + 1.2 * char + 0.4 * chain + line
    known = c[:, :mask.shape[1]].argmax(-1)
    right = ((known == T["ids"]) & mask).sum() / mask.sum().clamp(min=1)
    return total, dict(heat=heat, box=box, ruby=ruby, char=char, order=chain, line=line, correct=right)
