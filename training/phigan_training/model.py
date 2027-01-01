"""Phigan as a PyTorch module: CharSpot v2-base plus a line reader that shares its backbone and its character list."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .charspot import charspot_v2

SAMPLES = 12            # samples across a line; also samples per line thickness along it
MAX_STEPS = 672


class ConvBlock(nn.Module):
    def __init__(self, d: int, e: int, k: int):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.n = nn.LayerNorm(d)
        self.a = nn.Linear(d, e)
        self.b = nn.Linear(e, d)
        self.g = nn.Parameter(torch.full((d,), 0.1))
        self.se = nn.Sequential(nn.Linear(e, e // 4), nn.SiLU(), nn.Linear(e // 4, e))

    def forward(self, x, mask):
        h = F.silu(self.a(self.n(self.dw((x * mask).transpose(1, 2)).transpose(1, 2))))
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return x + self.g * self.b(h * self.se(mean).sigmoid()[:, None] * 2)


class AttentionBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.n = nn.LayerNorm(d)
        self.q = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.g = nn.Parameter(torch.full((d,), 0.1))
        self.g2 = nn.Parameter(torch.full((d,), 0.1))

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.q(self.n(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :, 0] > 0)
        x = x + self.g * self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.g2 * self.f(self.n2(x))


class LineReader(nn.Module):
    """Samples the feature maps along a line and reads it as a sequence (CTC)."""

    def __init__(self, out: int, c4: int, c8: int, c16: int, d: int = 320, e: int = 800):
        super().__init__()
        self.n4, self.n8, self.n16 = nn.GroupNorm(1, c4), nn.GroupNorm(1, c8), nn.GroupNorm(1, c16)
        self.p = nn.Conv2d(c4 + c8 + c16, 48, 1)
        self.awal = nn.ModuleList(nn.Conv1d(48 * SAMPLES, d, 3, padding=1) for _ in range(2))   # horizontal, vertical
        self.arah = nn.Embedding(2, d)
        self.blok = nn.ModuleList([ConvBlock(d, e, 11), ConvBlock(d, e, 11), AttentionBlock(d, 4), ConvBlock(d, e, 11),
                                   ConvBlock(d, e, 11), AttentionBlock(d, 4), ConvBlock(d, e, 11)])
        self.akhir = nn.LayerNorm(d)
        self.ke = nn.Linear(d, out)

    @staticmethod
    def grids(boxes, vertical, sizes):
        """boxes [L, 4] in input pixels, vertical [L] -> one sampling grid per feature map, number of steps per line."""
        length = torch.where(vertical, boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0])
        thick = torch.where(vertical, boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]).clamp(min=2)
        steps = (length / thick * SAMPLES).ceil().clamp(6, MAX_STEPS).long()
        T = int((steps.max() + 7) // 8 * 8)
        t = ((torch.arange(T, device=boxes.device)[None] + 0.5) / steps[:, None])[:, None].expand(-1, SAMPLES, -1)
        u = ((torch.arange(SAMPLES, device=boxes.device) + 0.5) / SAMPLES)[None, :, None].expand(len(boxes), -1, T)
        v = vertical[:, None, None]
        x = boxes[:, 0, None, None] + torch.where(v, u, t) * (boxes[:, 2] - boxes[:, 0])[:, None, None]
        y = boxes[:, 1, None, None] + torch.where(v, t, u) * (boxes[:, 3] - boxes[:, 1])[:, None, None]
        return [torch.stack((x / (w * s) * 2 - 1, y / (h * s) * 2 - 1), -1) for (h, w), s in sizes], steps

    def encode(self, maps, grids, vertical, mask):
        """maps: already normalised and picked per line."""
        h = torch.cat([F.grid_sample(f, g, align_corners=False) for f, g in zip(maps, grids)], 1)
        h = F.silu(self.p(h)).flatten(1, 2) * mask.transpose(1, 2)
        x = torch.where(vertical[:, None, None], self.awal[1](h), self.awal[0](h)).transpose(1, 2)
        x = x + self.arah(vertical.long())[:, None]
        for b in self.blok:
            x = b(x, mask)
        return self.ke(self.akhir(x))

    def forward(self, f4, f8, f16, index, boxes, vertical):
        maps = [n(f.float())[index] for f, n in ((f4, self.n4), (f8, self.n8), (f16, self.n16))]
        grids, steps = self.grids(boxes, vertical, [(f.shape[-2:], s) for f, s in ((f4, 4), (f8, 8), (f16, 16))])
        T = grids[0].shape[2]
        mask = (torch.arange(T, device=boxes.device)[None] < steps[:, None]).float()[..., None]
        return self.encode(maps, grids, vertical, mask), steps


class PhiganModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        arch = config["arch"]
        self.config, self.characters, self.reject = config, config["characters"], config["reject_id"]
        self.dense, self.tail = charspot_v2.build(arch)
        d = self.tail.cls.in_features
        self.tail.cls = nn.Linear(d, len(self.characters))
        self.baris = LineReader(d, arch["p4_emb"], arch["p8_emb"], arch["d_att"])
        self.kosong = nn.Parameter(torch.zeros(1))      # extra bias of the blank class, used by the line reader only
        self.index = {c: i for i, c in reversed(list(enumerate(self.characters))) if len(c) == 1}

    @classmethod
    def load(cls, folder: str | Path) -> "PhiganModel":
        folder = Path(folder)
        model = cls(json.loads((folder / "config.json").read_text("utf-8")))
        weights = {}
        for f in sorted(folder.glob("*.safetensors")):
            weights |= load_file(f)
        missing = model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in weights.items()}, strict=False)
        bad = [k for k in missing.missing_keys if not k.endswith("num_batches_tracked")] + missing.unexpected_keys
        if bad:
            raise ValueError(f"these weights do not fit the model: {bad[:5]}")
        return model

    def save(self, folder: str | Path, half: bool = True, shard: int = 48_000_000) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for f in folder.glob("*.safetensors"):
            f.unlink()
        shards, size = [{}], 0
        for k, v in self.state_dict().items():
            v = (v.half() if half and v.is_floating_point() else v).cpu().contiguous().clone()
            if size and size + v.nbytes > shard:
                shards.append({})
                size = 0
            shards[-1][k] = v
            size += v.nbytes
        for i, s in enumerate(shards, 1):
            save_file(s, folder / f"phigan-{i:02}-of-{len(shards):02}.safetensors")
        (folder / "config.json").write_text(json.dumps(self.config, ensure_ascii=False), "utf-8")

    def add_characters(self, new: list[str]) -> None:
        """Make room for characters the model does not know yet. They still have to be trained."""
        new = [c for c in dict.fromkeys(new) if c not in self.index]
        if not new:
            return
        old = self.tail.cls
        self.tail.cls = nn.Linear(old.in_features, old.out_features + len(new))
        with torch.no_grad():
            self.tail.cls.weight[:old.out_features], self.tail.cls.bias[:old.out_features] = old.weight, old.bias
            self.tail.cls.weight[old.out_features:], self.tail.cls.bias[old.out_features:] = 0, old.bias.mean() - 1
        self.characters += new
        self.index = {c: i for i, c in reversed(list(enumerate(self.characters))) if len(c) == 1}

    # ---------------------------------------------------------------------------------------------- character reader
    def features(self, f4, f8, f16, boxes, geo, mask):
        """boxes, geo [B, N, 4], mask [B, N] -> features of every character, and the scores of the reading order."""
        t = self.tail
        e = t.pooled_b(f4, f8, boxes, geo)
        ctx = t.lb_ctx(f4, f8, f16, boxes)
        g = geo.float()
        rel = torch.cat((g[:, None, :, :2] - g[:, :, None, :2],
                         torch.log(g[:, None, :, 2:].clamp(min=1e-3) / g[:, :, None, 2:].clamp(min=1e-3))), -1).to(e.dtype)
        h = t.inp(torch.cat((e, g.to(e.dtype)), -1))
        bias = t.rel_bias(rel).permute(0, 3, 1, 2).float().masked_fill(~mask[:, None, None, :], -1e4)
        for b in t.blocks:
            h = b(h, bias, ctx)
        h = t.out_n(h)
        pair = t.pout(F.silu(t.pa(h)[:, :, None] + t.pb(h)[:, None] + t.pc(rel)))[..., 0]
        return torch.cat((e, h), -1), pair, t.start(h)[..., 0], t.end(h)[..., 0]

    def read_characters(self, f4, f8, f16, boxes, geo, mask):
        f, pair, start, end = self.features(f4, f8, f16, boxes, geo, mask)
        return self.tail.cls(f), self.tail.mark(f), pair, start, end

    # --------------------------------------------------------------------------------------------------- line reader
    def classify_line(self, features):
        c = self.tail.cls(features)
        blank = torch.zeros(c.shape[-1], device=c.device)
        blank[self.reject] = 1
        return c + blank * self.kosong

    def read_lines(self, f4, f8, f16, index, boxes, vertical):
        h, steps = self.baris(f4, f8, f16, index, boxes, vertical)
        return self.classify_line(h), steps
