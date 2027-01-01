"""Turn trained weights into the ONNX files that the `phigan` package loads.

    python -m phigan_training.export runs/mine runs/mine/onnx            # 4/8 bit, like the released model
    python -m phigan_training.export runs/mine runs/mine/onnx --float    # full precision, about 220 MB

Then: phigan --models runs/mine/onnx photo.jpg
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

from .model import PhiganModel
from .quantize import is_quantized, quantize

GRAPHS = ("encoder", "chars", "lines", "classifier")
NO_MARK = set("ゕゖヵヶゐゑヰヱっッぅゥ")


def can_carry_mark(c: str) -> bool:
    """Kana without a standard voiced form, which manga still writes with ゛ or ゜ (あ゛)."""
    if len(c) != 1 or not ("ぁ" <= c <= "ん" or "ァ" <= c <= "ン") or c in NO_MARK or len(unicodedata.normalize("NFD", c)) != 1:
        return False
    return all(len(unicodedata.normalize("NFC", c + m)) == 2 for m in "\u3099\u309a")


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m.dense

    def forward(self, image):
        h, b, r, f4, f8, f16 = self.m(image)
        return h.sigmoid(), b, r.sigmoid(), f4, f8, f16


class Chars(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.t = m.tail

    def forward(self, f4, f8, f16, boxes, geo):
        t = self.t
        e, ctx = t.pooled_b(f4, f8, boxes, geo), t.lb_ctx(f4, f8, f16, boxes)
        rel = torch.cat((geo[:, None, :, :2] - geo[:, :, None, :2],
                         torch.log(geo[:, None, :, 2:].clamp(min=1e-3) / geo[:, :, None, 2:].clamp(min=1e-3))), -1)
        h, bias = t.inp(torch.cat((e, geo), -1)), t.rel_bias(rel).permute(0, 3, 1, 2)
        for b in t.blocks:
            h = b(h, bias, ctx)
        h = t.out_n(h)
        f = torch.cat((e, h), -1)
        pair = t.pout(F.silu(t.pa(h)[:, :, None] + t.pb(h)[:, None] + t.pc(rel)))[..., 0]
        return f[0], t.mark(f)[0].softmax(-1), pair[0], t.start(h)[0, :, 0], t.end(h)[0, :, 0]


class Lines(nn.Module):
    """One line per call. The sampling grids are computed by the caller."""

    def __init__(self, m):
        super().__init__()
        self.b = m.baris

    def forward(self, f4, f8, f16, grid4, grid8, grid16, vertical):
        b = self.b
        h = torch.cat([F.grid_sample(n(f), g, align_corners=False) for f, n, g in
                       ((f4, b.n4, grid4), (f8, b.n8, grid8), (f16, b.n16, grid16))], 1)
        h, v = F.silu(b.p(h)).flatten(1, 2), vertical.float()[:, None, None]
        x = (v * b.awal[1](h) + (1 - v) * b.awal[0](h)).transpose(1, 2) + b.arah(vertical)[:, None]
        mask = torch.ones_like(x[..., :1])
        for k in b.blok:
            x = k(x, mask)
        return b.ke(b.akhir(x))[0]


class Classifier(nn.Module):
    """`line` is 1 for features of the line reader and 0 for the character reader."""

    def __init__(self, m):
        super().__init__()
        self.c = m.tail.cls
        blank = torch.zeros(len(m.characters))
        blank[m.reject] = 1
        self.register_buffer("blank", (blank * m.kosong.detach().cpu()).clone())

    def forward(self, features, line):
        p, i = (self.c(features) + self.blank * line).log_softmax(-1).topk(12, -1)
        return p, i


def write_graphs(model: PhiganModel, out: Path) -> None:
    torch.manual_seed(0)
    enc, chars, lines, cls = Encoder(model).eval(), Chars(model).eval(), Lines(model).eval(), Classifier(model).eval()
    image = torch.randint(0, 256, (1, 3, 224, 320), dtype=torch.uint8)
    with torch.no_grad():
        f4, f8, f16 = enc(image)[3:]
        boxes, geo = torch.rand(1, 7, 4) * 100, torch.rand(1, 7, 4) + 0.5
        boxes[..., 2:] += boxes[..., :2] + 10
        features = chars(f4, f8, f16, boxes, geo)[0]
    g = torch.rand(1, 12, 80, 2) * 2 - 1
    maps = {f"f{k}": {2: f"h{k}", 3: f"w{k}"} for k in (4, 8, 16)}
    fine = {k: {2: "h4", 3: "w4"} for k in ("heat", "box", "ruby")}
    jobs = (
        ("encoder", enc, (image,), ["image"], ["heat", "box", "ruby", "f4", "f8", "f16"], {"image": {2: "h", 3: "w"}} | fine | maps),
        ("chars", chars, (f4, f8, f16, boxes, geo), ["f4", "f8", "f16", "boxes", "geo"], ["features", "mark", "pair", "start", "end"],
         maps | {"boxes": {1: "n"}, "geo": {1: "n"}, "pair": {0: "n", 1: "n"}} | {k: {0: "n"} for k in ("features", "mark", "start", "end")}),
        ("lines", lines, (f4, f8, f16, g, g, g, torch.tensor([1])), ["f4", "f8", "f16", "grid4", "grid8", "grid16", "vertical"], ["features"],
         maps | {f"grid{k}": {2: "t"} for k in (4, 8, 16)} | {"features": {0: "t"}}),
        ("classifier", cls, (features, torch.tensor(0.0)), ["features", "line"], ["logp", "ids"], {k: {0: "n"} for k in ("features", "logp", "ids")}),
    )
    for name, module, args, inputs, outputs, axes in jobs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(module, args, str(out / f"{name}.onnx"), input_names=inputs, output_names=outputs, dynamic_axes=axes,
                              opset_version=18, dynamo=False, do_constant_folding=True)


def pack(model: PhiganModel, source: Path, out: Path) -> None:
    """Replace large weights by 4/8 bit integers with half precision scales, and the rest by half precision."""
    key = lambda a: hashlib.md5(np.ascontiguousarray(a, np.float32).tobytes()).hexdigest()
    table = {}
    for name, w in model.state_dict().items():
        if is_quantized(w):
            k, s, bits, size = quantize(name, w)
            v = (bits, size, tuple(w.shape), k.numpy(), s.numpy())
            table[key(w.numpy())] = (v, False)
            if w.ndim == 2:
                table.setdefault(key(w.numpy().T), (v, True))       # the exporter stores some matrices transposed
    for graph in GRAPHS:
        m = onnx.load(str(source / f"{graph}.onnx"))
        g, nodes, stored = m.graph, [], []
        for t in g.initializer:
            a = numpy_helper.to_array(t)
            hit = table.get(key(a)) if a.dtype == np.float32 and a.size >= 4096 else None
            n = t.name
            if hit is None:
                half = a.astype(np.float16) if a.dtype == np.float32 and a.size >= 64 else None
                if half is None or not np.isfinite(half).all():
                    stored.append(t)
                else:
                    stored.append(numpy_helper.from_array(half, n + "_h"))
                    nodes.append(helper.make_node("Cast", [n + "_h"], [n], to=TensorProto.FLOAT))
                continue
            (bits, size, shape, k, s), turned = hit
            if bits == 4:
                w = np.concatenate((k.reshape(-1), np.zeros(k.size % 2, np.int8)))
                raw = ((w[0::2] & 15) | ((w[1::2] & 15) << 4)).astype(np.uint8).tobytes()
                stored.append(helper.make_tensor(n + "_q", TensorProto.INT4, k.shape, raw, raw=True))
            else:
                stored.append(numpy_helper.from_array(k, n + "_q"))
            stored.append(numpy_helper.from_array(s.astype(np.float16), n + "_s"))
            nodes.append(helper.make_node("DequantizeLinear", [n + "_q", n + "_s"], [n + "_d"], axis=1, block_size=size))
            last = n + "_d"
            if turned:
                nodes.append(helper.make_node("Transpose", [last], [n + "_t"], perm=[1, 0]))
                last = n + "_t"
            elif len(shape) > 2:
                stored.append(numpy_helper.from_array(np.int64(shape), n + "_u"))
                nodes.append(helper.make_node("Reshape", [last, n + "_u"], [n + "_r"]))
                last = n + "_r"
            nodes.append(helper.make_node("Cast", [last], [n], to=TensorProto.FLOAT))
        old = list(g.node)
        del g.initializer[:], g.node[:]
        g.initializer.extend(stored)
        g.node.extend(nodes + old)
        del m.opset_import[:]
        m.opset_import.append(helper.make_opsetid("", 21))
        m.ir_version, m.producer_name = 10, "phigan"
        for node in g.node:
            node.doc_string = ""
            for v in node.attribute:
                if node.op_type == "GridSample" and v.name == "mode":
                    v.s = b"linear"                                 # its name since opset 20
        onnx.checker.check_model(m)
        onnx.save(m, str(out / f"{graph}.onnx"))


def export(source: Path, out: Path, full: bool = False) -> None:
    model = PhiganModel.load(source).eval()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        write_graphs(model, out if full else Path(t))
        if not full:
            pack(model, Path(t), out)
    chars = model.characters
    (out / "vocab.json").write_text(json.dumps(dict(characters=chars, reject_id=model.reject, mark_ids=model.config["mark_ids"],
                                                    markable="".join(c for c in chars if can_carry_mark(c))), ensure_ascii=False), "utf-8")
    detector = Path(__file__).resolve().parents[2] / "src/phigan/models/detector.onnx"
    if detector.exists() and not (out / "detector.onnx").exists():
        shutil.copy(detector, out)
    for f in sorted(out.iterdir()):
        print(f"{f.stat().st_size / 1e6:8.2f} MB  {f.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--float", action="store_true", dest="full")
    a = p.parse_args()
    export(a.weights, a.out, a.full)
