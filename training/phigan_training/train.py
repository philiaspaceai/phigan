"""Fine-tune Phigan.

    python -m phigan_training.train --out runs/mine --data my-pictures:0.5 --synthetic printed:0.3,book:0.1,handwriting:0.1 --minutes 120

Keeps a moving average of the weights, which is what gets saved. On a GPU it runs in mixed precision.
"""
from __future__ import annotations

import argparse
import functools
import math
import time
from collections import defaultdict
from pathlib import Path

import torch

from .data import Batches, Folder
from .losses import loss
from .model import PhiganModel
from .quantize import fake_quantize, is_quantized


def _folder(path, index):
    return Folder(path, index)


def _synthetic(style, assets, index):
    from .synth import Synthetic
    return Synthetic(style, assets, index)


def _shares(text: str | None):
    for part in filter(None, (text or "").split(",")):
        name, _, share = part.rpartition(":")
        yield name, float(share)


def main(argv=None) -> None:
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default=root / "weights", type=Path, help="folder with the weights to start from (default: Phigan 1.0)")
    p.add_argument("--out", required=True, type=Path, help="folder for the result")
    p.add_argument("--data", help="labelled folders and their shares: folder:0.4,other:0.1")
    p.add_argument("--synthetic", help="generated pictures: printed:0.3,book:0.1,handwriting:0.1")
    p.add_argument("--assets", default=root / "data", type=Path, help="fonts, strokes and sentences made by phigan_training.prepare")
    p.add_argument("--minutes", type=float, default=120)
    p.add_argument("--steps", type=int, help="stop after this many steps instead of --minutes")
    p.add_argument("--lr", type=float, default=5e-5, help="learning rate; 2e-4 when starting from CharSpot, 2e-5 for --quantize-aware")
    p.add_argument("--pixels", type=int, default=16, help="batch size in units of 256x256 pixels (48 on a 24 GB GPU)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--add-characters", default="", help="characters to add to the list, for example 𠮷髙")
    p.add_argument("--quantize-aware", action="store_true", help="train with 4/8-bit weights in the forward pass: a short last stage before export")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    model = PhiganModel.load(a.start)
    model.add_characters(list(a.add_characters))
    sources = [(s, functools.partial(_folder, n)) for n, s in _shares(a.data)]
    sources += [(s, functools.partial(_synthetic, n, a.assets)) for n, s in _shares(a.synthetic)]
    if not sources:
        p.error("give --data, --synthetic or both")
    loader = iter(torch.utils.data.DataLoader(Batches(sources, dict(model.index), a.pixels * 65536, a.seed), batch_size=None,
                                              num_workers=a.workers, prefetch_factor=4 if a.workers else None))
    model.to(a.device).train()
    model.tail.mark.requires_grad_(False)                   # separate voicing marks are rare: keep what CharSpot learned
    average = {k: v.detach().clone() for k, v in model.state_dict().items()}
    decay = [q for q in model.parameters() if q.requires_grad and q.ndim >= 2]
    other = [q for q in model.parameters() if q.requires_grad and q.ndim < 2]
    optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=0.02), dict(params=other, weight_decay=0)], lr=a.lr, betas=(0.9, 0.98))
    quantized = [(k, q) for k, q in model.named_parameters() if a.quantize_aware and q.requires_grad and is_quantized(q)]
    gpu = a.device.startswith("cuda")
    dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=gpu and dtype == torch.float16)
    begin = saved = time.time()
    step, seen, log = 0, 0, defaultdict(float)

    def save():
        now = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(average)
        model.save(a.out)
        model.load_state_dict(now)

    while (done := step / a.steps if a.steps else (time.time() - begin) / 60 / a.minutes) < 1:
        batch = {k: v.to(a.device, non_blocking=True) for k, v in next(loader).items()}
        for g in optimizer.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 200) * (0.5 + 0.5 * math.cos(math.pi * done)) + a.lr / 100
        exact = [q.data.clone() for _, q in quantized]
        with torch.no_grad():
            for k, q in quantized:
                q.data.copy_(fake_quantize(k, q.data))
        with torch.autocast("cuda", dtype, enabled=gpu):
            total, parts = loss(model, batch)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        with torch.no_grad():
            for (_, q), v in zip(quantized, exact):
                q.data.copy_(v)
        norm = torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.grad is not None], 5.0)
        if torch.isfinite(norm):
            scaler.step(optimizer)
        else:
            log["skipped"] += 1
        scaler.update()
        step, seen = step + 1, seen + len(batch["x"])
        k = min(0.9995, (1 + step) / (20 + step))
        with torch.no_grad():
            for n, v in model.state_dict().items():
                average[n].lerp_(v, 1 - k) if v.is_floating_point() else average[n].copy_(v)
        for n, v in parts.items():
            log[n] += float(v.detach())
            log["#" + n] += 1
        if step % 50 == 0 or step == a.steps:
            text = " ".join(f"{n} {v / log['#' + n]:.3f}" for n, v in log.items() if "#" + n in log)
            print(f"step {step} pictures {seen} {(time.time() - begin) / 60:.1f} min  {text}" + (f"  skipped {log['skipped']:.0f}" if log["skipped"] else ""), flush=True)
            log.clear()
        if time.time() - saved > 300:
            save()
            saved = time.time()
    save()
    print(f"saved {a.out}. Next: python -m phigan_training.export {a.out} {a.out}/onnx")


if __name__ == "__main__":
    main()
