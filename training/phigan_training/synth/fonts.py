"""Pictures written with fonts: signs, receipts, books, manga, sound effects, screens and handwriting fonts."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, features

from .sentences import SOUNDS, Sentences, is_kanji

SHARE = dict(sign=0.20, handwriting=0.24, receipt=0.17, book=0.14, manga=0.14, sound=0.10, screen=0.05)
HAND = ("Klee", "Yomogi", "Slackside", "ZenKurenaido", "HachiMaru", "YuseiMagic", "NewTegomin", "Darumadrop", "Yuji")
DISPLAY = ("CherryBomb", "DelaGothic", "Potta", "Rampart", "Reggae", "Rock3D", "RocknRoll", "Stick", "TrainOne", "MochiyPop", "Monomaniac", "Kaisei", "Shizuru")
KINDS = dict(sign=("plain", "plain", "serif", "display", "hand"), handwriting=("hand",), receipt=("plain", "plain", "pixel"), book=("serif", "serif", "plain"),
             manga=("plain", "serif", "hand", "display"), sound=("display", "hand", "plain"), screen=("pixel", "plain"))
VERTICAL = dict(manga=0.88, book=0.75, sound=0.55, handwriting=0.3, sign=0.22)
SHAPED = features.check("raqm")             # without Raqm, PIL cannot use the vertical forms of 。「」ー


def kind_of(name: str) -> str:
    if name.startswith(HAND):
        return "hand"
    if name.startswith(DISPLAY):
        return "display"
    return "pixel" if name.startswith("DotGothic") else "serif" if any(s in name for s in ("Mincho", "Serif", "Antique")) else "plain"


@lru_cache(2000)
def _font(file: str, size: int, weight: int):
    f = ImageFont.truetype(file, size, layout_engine=ImageFont.Layout.RAQM if SHAPED else ImageFont.Layout.BASIC)
    if weight:
        f.set_variation_by_axes([weight])
    return f


class Fonts:
    def __init__(self, folder: Path, index: dict[str, int] | None = None):
        self.by_kind: dict[str, list[tuple[str, set[str], tuple[int, int] | None]]] = {}
        for f in sorted(Path(folder).glob("*.[to]tf")):
            t = TTFont(f, lazy=True)
            known = {chr(k) for k in t.getBestCmap() if 0x20 < k < 0x2FFFF}
            if len(known & set(SOUNDS)) < len(SOUNDS):
                continue
            axes = {x.axisTag: (int(x.minValue), int(x.maxValue)) for x in t["fvar"].axes} if "fvar" in t else {}
            self.by_kind.setdefault(kind_of(f.name), []).append((str(f), known, axes["wght"] if list(axes) == ["wght"] else None))
        if not self.by_kind:
            raise ValueError(f"{folder} holds no Japanese fonts; run: python -m phigan_training.prepare fonts")
        self.boxes: dict = {}

    def sample(self, r: np.random.Generator, sentences: Sentences, style: str | None = None):
        style = style or str(r.choice(list(SHARE), p=np.array(list(SHARE.values())) / sum(SHARE.values())))
        kinds = [k for k in KINDS[style] if k in self.by_kind] or list(self.by_kind)
        pool = self.by_kind[kinds[r.integers(len(kinds))]]
        file, known, weights = pool[r.integers(len(pool))]
        lines = sentences.lines(r, style, known)
        if not lines:
            return None
        weight = int(np.clip(r.choice([300, 400, 500, 700, 900]), *weights)) if weights else 0
        vertical, size = bool(SHAPED and r.random() < VERTICAL.get(style, 0)), int(r.integers(30, 52))
        ink, found = self._write(r, lines, file, weight, known, size, style, vertical)
        if not found:
            return None
        text, boxes, ruby = (list(v) for v in zip(*found))
        im = _paint(r, np.asarray(ink, np.float32) / 255, size, style)
        im, boxes = _tilt(r, im, np.float32(boxes), size, style)
        im = microfilm(r, im) if style == "book" and r.random() < 0.6 else spoil(r, im, style)
        return im, text, boxes, np.array(ruby), vertical

    def _ink(self, key, font, c: str, vertical: bool, stroke: int):
        """Box of the ink itself. PIL's own box includes the empty space of the character."""
        k = (key, c, vertical, stroke)
        if k not in self.boxes:
            s = int(font.size)
            a = Image.new("L", (3 * s + 2 * stroke,) * 2)
            ImageDraw.Draw(a).text((s, 2 * s), c, 255, font=font, anchor="ls", features=["vert"] if vertical else None, stroke_width=stroke)
            b = a.point(lambda v: 255 * (v > 60)).getbbox()
            if len(self.boxes) > 300000:
                self.boxes.clear()
            self.boxes[k] = b and (b[0] - s, b[1] - 2 * s, b[2] - s, b[3] - 2 * s)
        return self.boxes[k]

    def _write(self, r, lines, file, weight, known, size, style, vertical):
        hand, tilted = style == "handwriting", style == "sound" and r.random() < 0.6
        pitch = size * (r.uniform(1.4, 2.1) if style == "book" else r.uniform(1.15, 1.9))
        step = r.uniform(0.86, 1.12) if hand else r.uniform(0.98, 1.06)
        furigana = style in ("manga", "book", "sign") and r.random() < 0.3
        stroke = int(size * r.uniform(0, 0.035)) if style == "sound" or style == "sign" and r.random() < 0.2 else 0
        pad = int(size * 0.9)
        along = int(max(map(len, lines)) * size * step * (1.25 if hand else 1.05)) + 2 * pad
        across = int((len(lines) - 1) * pitch + size) + 2 * pad
        ink = Image.new("L", (across, along) if vertical else (along, across))
        d, small = ImageDraw.Draw(ink), int(size * 0.46)
        feats, found = ["vert"] if vertical else None, []
        for n, line in enumerate(lines):
            p, drift = float(pad), r.uniform(-0.018, 0.018) if hand else 0.0
            q0 = ink.width - pad - size - n * pitch if vertical else pad + n * pitch
            for c in line:
                if c == " ":
                    p += size * 0.5
                    continue
                k = size * min(max(r.normal(1, 0.07), 0.75), 1.2) if hand else float(size)
                font = _font(file, max(8, int(k)), weight)
                narrow = not vertical and (ord(c) < 0x3000 or "\uff61" <= c <= "\uff9f")
                width = min(1.0, font.getlength(c) / size) if narrow else 1.0
                q = q0 + drift * p + (r.normal(0, 0.035 * size) if hand else 0)
                x, y = (q, p) if vertical else (p, q)
                base = y + 0.88 * size
                if vertical and ord(c) < 0x2000:
                    x += (size - font.getlength(c)) / 2
                if hand or tilted:
                    a = Image.new("L", (2 * size, 2 * size))
                    ImageDraw.Draw(a).text((size * 0.5, size * 1.38), c, 255, font=font, anchor="ls", features=feats, stroke_width=stroke)
                    a = a.rotate(r.normal(0, 3.5 if hand else 7), Image.Resampling.BICUBIC)
                    b, ox, oy = a.point(lambda v: 255 * (v > 90)).getbbox(), int(x - size * 0.5), int(y - size * 0.5)
                    if b:
                        ink.paste(255, (ox, oy), a)
                else:
                    b, ox, oy = self._ink((file, int(font.size), weight), font, c, vertical, stroke), x, base
                    d.text((x, base), c, 255, font=font, anchor="ls", features=feats, stroke_width=stroke)
                if b and b[2] > b[0] and b[3] > b[1]:
                    found.append((c, (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy), False))
                if furigana and is_kanji(c) and r.random() < 0.9:
                    reading = "".join(chr(ord(v) - 96) for v in r.choice(list(SOUNDS[:44]), r.integers(1, 3)))
                    tiny = _font(file, max(6, small), weight)
                    for m, v in enumerate(reading):
                        o = (size - len(reading) * small) / 2 + m * small
                        fx, fy = (x + size, y + o + 0.88 * small) if vertical else (x + o, y - small * 0.12)
                        b = self._ink((file, int(tiny.size), weight), tiny, v, vertical, 0) if v in known else None
                        if b:
                            d.text((fx, fy), v, 255, font=tiny, anchor="ls", features=feats)
                            found.append((v, (b[0] + fx, b[1] + fy, b[2] + fx, b[3] + fy), True))
                p += k * step * max(width, 0.55) if hand else size * step * width
        return ink, found


def _noise(r, w, h, cell, scale=1.0):
    return cv2.resize(r.normal(0, scale, (max(2, h // cell), max(2, w // cell))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def _paint(r, ink, size, style):
    """Ink on paper, boards or screens, sometimes with an outline."""
    h, w = ink.shape
    if style == "handwriting":
        y, x = np.mgrid[:h, :w].astype(np.float32)
        wave = size * r.uniform(0.02, 0.075)
        ink = cv2.remap(ink, x + _noise(r, w, h, 14, wave), y + _noise(r, w, h, 14, wave), cv2.INTER_LINEAR)
        ink = ink * np.clip(cv2.resize(r.uniform(0.55, 1.25, (max(2, h // 20), max(2, w // 20))).astype(np.float32), (w, h)), 0.45, 1)
    if style == "receipt" and r.random() < 0.5:                         # worn thermal print
        ink = ink * np.clip(cv2.resize(r.uniform(0.25, 1.3, (max(2, h // 26), 3)).astype(np.float32), (w, h)), 0.25, 1)
    if style in ("manga", "receipt", "handwriting", "book"):
        paper = np.full((h, w, 3), r.uniform(205, 254), np.float32)
        if style == "book":
            paper *= np.float32([1, r.uniform(0.94, 1), r.uniform(0.8, 1)])
    else:
        paper = np.full((h, w, 3), r.uniform(0, 255, 3), np.float32)
    if r.random() < 0.5:
        paper += np.linspace(-1, 1, w)[None, :, None] * r.uniform(-28, 28) + np.linspace(-1, 1, h)[:, None, None] * r.uniform(-28, 28)
    if style == "handwriting" and r.random() < 0.45:                    # ruled paper
        gap, rule = int(r.integers(24, 70)), r.uniform(130, 215, 3)
        for y in range(int(r.integers(0, gap)), h, gap):
            paper[y:y + 2] = rule
    if style == "manga" and r.random() < 0.3:                           # screentone
        j = int(r.integers(4, 9))
        y, x = np.mgrid[:h, :w]
        paper[((y % j) - j / 2) ** 2 + ((x % j) - j / 2) ** 2 < (j * 0.27) ** 2] *= r.uniform(0.6, 0.9)
    paper = np.clip(paper + _noise(r, w, h, int(r.integers(2, 24)), r.uniform(1, 7))[:, :, None], 0, 255)
    light = paper.mean() > 125
    if style in ("book", "receipt", "manga") or r.random() < 0.55:
        color = np.full(3, r.uniform(0, 70) if light else r.uniform(200, 255))
    else:
        color = r.uniform(0, 110, 3) if light else r.uniform(150, 255, 3)
    if style == "handwriting" and r.random() < 0.35:
        color = np.array([[25, 40, 140], [170, 30, 35], [20, 20, 20]][r.integers(3)]) + r.uniform(-15, 25, 3)
    if style == "sound" and r.random() < 0.7 or style in ("sign", "screen") and r.random() < 0.3 or abs(color.mean() - paper.mean()) < 70:
        n = 2 * max(2, int(size * r.uniform(0.06, 0.17))) + 1
        rim = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))[:, :, None]
        paper = paper * (1 - rim) + (255.0 if color.mean() < 128 else 0.0) * rim
    return paper * (1 - ink[:, :, None]) + color * ink[:, :, None]


def _tilt(r, im, boxes, size, style):
    """Perspective and rotation, then a crop around the text."""
    h, w = im.shape[:2]
    k = dict(sign=0.10, receipt=0.05, sound=0.09, handwriting=0.04).get(style, 0.015)
    flat = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    R = cv2.getRotationMatrix2D((w / 2, h / 2), r.normal(0, dict(sign=5, sound=13, receipt=3, handwriting=2.5).get(style, 1)), 1)
    bent = (np.c_[flat + r.normal(0, k, (4, 2)) * min(w, h), np.ones(4)] @ R.T).astype(np.float32)
    M = cv2.getPerspectiveTransform(flat, bent)
    q = cv2.perspectiveTransform(boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(1, -1, 2), M).reshape(-1, 4, 2)
    edge = size * r.uniform(0.04, 0.55, 4)
    lo, hi, z = q.min((0, 1)) - edge[:2], q.max((0, 1)) + edge[2:], r.uniform(0.35, 1) if r.random() < 0.5 else 1.0
    M = np.array([[z, 0, -lo[0] * z], [0, z, -lo[1] * z], [0, 0, 1]]) @ M
    W, H = (max(8, int(v * z)) for v in hi - lo)
    im = cv2.warpPerspective(im.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA if z < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    q = (q - lo) * z
    return im, np.concatenate((q.min(1), q.max(1)), 1).astype(np.float32)


def spoil(r, im, style):
    """What cameras do: shadow, blur, colour, noise, JPEG."""
    h, w = im.shape[:2]
    if r.random() < 0.35:
        im = im * np.clip(cv2.resize(r.uniform(0.6, 1.1, (3, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0.35, 1.15)[:, :, None]
    if r.random() < 0.4:
        im = cv2.GaussianBlur(im, (0, 0), r.uniform(0.3, 1.6))
    im = (im - 128) * r.uniform(0.6, 1.15) + 128 + r.uniform(-22, 22)
    if r.random() < 0.4:
        im = im * r.uniform(0.9, 1.1, 3)
    if r.random() < 0.5:
        im = im + r.normal(0, r.uniform(1, 13), im.shape)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if style in ("manga", "sound") and r.random() < 0.7:
        im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[:, :, None], 3, 2)
    return cv2.imdecode(cv2.imencode(".jpg", im, [1, int(r.integers(22, 92))])[1], 1) if r.random() < 0.5 else im


def microfilm(r, im):
    """Old books are mostly known from black and white microfilm: broken thin strokes, filled counters, dust."""
    a = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = a.shape
    lo, hi = np.percentile(a, (2, 80))
    a = np.clip((a - lo) / max(20, hi - lo), 0, 1.3)
    a = cv2.GaussianBlur(a, (0, 0), r.uniform(0.4, 1.0)) + _noise(r, w, h, 3, r.uniform(0.03, 0.13)) + _noise(r, w, h, 14, r.uniform(0.01, 0.10))
    b = (a > r.uniform(0.36, 0.64)).astype(np.float32)
    if r.random() < 0.5:
        b[r.random(b.shape) < r.uniform(0.0005, 0.008)] = 0
    b = cv2.GaussianBlur(b * 255, (0, 0), r.uniform(0.3, 0.9))
    b = np.repeat(np.clip(b, 0, 255).astype(np.uint8)[:, :, None], 3, 2)
    return cv2.imdecode(cv2.imencode(".jpg", b, [1, int(r.integers(45, 95))])[1], 1)
