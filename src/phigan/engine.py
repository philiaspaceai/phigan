"""Phigan engine: photo -> boxes -> characters -> lines -> paragraphs."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import geometry, layout
from .detector import Detector, order_corners
from .recognizer import Char, Recognizer

MODELS = Path(__file__).parent / "models"
SIDES = (800, 1600)


@dataclass
class Line:
    text: str
    confidence: float
    quad: list[list[float]]
    vertical: bool
    characters: list[dict] = field(repr=False, default_factory=list)

    def to_dict(self, characters: bool = False) -> dict:
        d = {"text": self.text, "confidence": round(self.confidence, 4), "quad": self.quad, "vertical": self.vertical}
        return d | {"characters": self.characters} if characters else d


@dataclass
class Result:
    text: str                       # paragraphs separated by new lines
    paragraphs: list[list[int]]     # indices into `lines`
    lines: list[Line]
    width: int
    height: int

    def to_dict(self, characters: bool = False) -> dict:
        return {"text": self.text, "width": self.width, "height": self.height,
                "paragraphs": [{"text": "".join(self.lines[i].text for i in p), "lines": p} for p in self.paragraphs],
                "lines": [v.to_dict(characters) for v in self.lines]}


@dataclass
class _Piece:
    quad: np.ndarray
    chars: list[Char]
    vertical: bool

    @property
    def confidence(self) -> float:
        return sum(c.confidence for c in self.chars) / len(self.chars) if self.chars else 0.0

    @property
    def quality(self) -> float:
        return sum(c.confidence - 0.45 for c in self.chars) if self.chars else -9.0


def load_image(source) -> np.ndarray:
    """Path, bytes, PIL image or numpy array (RGB) -> BGR uint8."""
    if isinstance(source, (str, os.PathLike)):
        source = Path(source).read_bytes()
    if isinstance(source, (bytes, bytearray, memoryview)):
        bgr = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("not a readable image")
        return bgr
    a = np.asarray(source.convert("RGB") if hasattr(source, "convert") else source)
    if a.dtype != np.uint8 or a.ndim not in (2, 3) or a.ndim == 3 and a.shape[2] not in (1, 3, 4) or not a.size:
        raise ValueError("expected an RGB or grayscale uint8 image")
    if a.ndim == 2 or a.shape[2] == 1:
        return cv2.cvtColor(a.reshape(a.shape[:2]), cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2BGR)


def _clean(text: str) -> str:
    """Join a separate voicing mark with its kana when a combined character exists."""
    out: list[str] = []
    for c in text:
        if c in "゛゜\u3099\u309a" and out:
            g = unicodedata.normalize("NFC", out[-1] + ("\u3099" if c in "゛\u3099" else "\u309a"))
            if len(g) == 1:
                out[-1] = g
                continue
        out.append(c)
    # Invoice numbers in Japan are always T and 13 digits, so a 1, l or I in front of them is a T.
    return re.sub(r"(登録番号[ :：]*)[1lI|7Ｔt](?=\d{13}(?!\d))", r"\1T", "".join(out))


class Phigan:
    """Japanese OCR.

    >>> ocr = Phigan()
    >>> ocr.read("sign.jpg").text            # a whole photo or page
    >>> ocr.read_crop("bubble.png").text     # a picture that holds just one piece of text
    """

    def __init__(self, models: str | os.PathLike | None = None, threads: int | None = None, providers: list[str] | None = None):
        self.folder = Path(models) if models else MODELS
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        o.log_severity_level = 3
        # The weights are stored in 4 and 8 bits. Unpacking them once while loading is much faster than on every run.
        o.add_session_config_entry("session.disable_quant_qdq", "1")
        self._options, self._providers = o, providers or ["CPUExecutionProvider"]
        vocab = json.loads((self.folder / "vocab.json").read_text("utf-8"))
        self.recognizer = Recognizer({k: self._session(k) for k in ("encoder", "chars", "lines", "classifier")}, vocab)
        self._detector: Detector | None = None

    def _session(self, name: str) -> ort.InferenceSession:
        return ort.InferenceSession(str(self.folder / f"{name}.onnx"), self._options, providers=self._providers)

    @property
    def detector(self) -> Detector:
        if self._detector is None:
            self._detector = Detector(self._session("detector"))
        return self._detector

    def read(self, image, min_confidence: float = 0.3, sides: tuple[int, ...] = SIDES) -> Result:
        """Find and read all text in a photo or page."""
        bgr = load_image(image)
        boxes: list[tuple[np.ndarray, float]] = []
        for side in sides:
            for q, s in self.detector(bgr, side):
                same = next((i for i, b in enumerate(boxes) if geometry.iou(b[0], q) > 0.8), None)
                if same is None:
                    boxes.append((q, s))
                elif s > boxes[same][1]:
                    boxes[same] = (q, s)
        return self._assemble(bgr, self._choose([p for q, _ in boxes if (p := self._read_box(bgr, q)) and p.confidence >= min_confidence]))

    def read_crop(self, image) -> Result:
        """Read a picture that holds one piece of text (a line, a sign, a speech bubble), without searching for text first."""
        bgr = load_image(image)
        h, w = bgr.shape[:2]
        chars = self.recognizer(bgr[:, :, ::-1])
        pieces = []
        for n in sorted({c.line for c in chars}):
            part = [c for c in chars if c.line == n]
            x0, y0 = min(c.box[0] for c in part), min(c.box[1] for c in part)
            x1, y1 = max(c.box[2] for c in part), max(c.box[3] for c in part)
            pieces.append(_Piece(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), part, _is_vertical(part, w, h)))
        lines = [self._line([p]) for p in pieces]
        return Result("".join(v.text for v in lines), [list(range(len(lines)))] if lines else [], lines, w, h)

    def _read_box(self, bgr: np.ndarray, q: np.ndarray) -> _Piece | None:
        c = geometry.crop(bgr, q)
        if c is None:
            return None
        chars = self.recognizer(c[:, :, ::-1])
        if not chars:
            return None
        vertical = _is_vertical(chars, c.shape[1], c.shape[0])
        for v in chars:
            x0, y0, x1, y1 = v.box
            v.box = geometry.crop_points(q, np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
        return _Piece(q, chars, vertical)

    @staticmethod
    def _choose(pieces: list[_Piece]) -> list[_Piece]:
        """Where boxes overlap, keep the large one only if it reads better than the small ones inside it."""
        rest, out = sorted(pieces, key=lambda p: -geometry.area(p.quad)), []
        while rest:
            big = rest.pop(0)
            inside = [p for p in rest if geometry.coverage(big.quad, p.quad) >= 0.5]
            small: list[_Piece] = []
            for p in sorted(inside, key=lambda p: -p.quality):
                if all(geometry.coverage(p.quad, s.quad) < 0.45 for s in small):
                    small.append(p)
            if not inside or big.quality >= sum(max(0.0, p.quality) for p in small) - 0.05:
                out.append(big)
                rest = [p for p in rest if not any(p is q for q in inside)]
        return out

    @staticmethod
    def _line(pieces: list[_Piece]) -> Line:
        chars = [c for p in pieces for c in p.chars]
        pts = np.concatenate([p.quad for p in pieces])
        quad = pieces[0].quad if len(pieces) == 1 else cv2.boxPoints(cv2.minAreaRect(pts))
        if len(pieces) > 1:
            quad = order_corners(quad)
        box = lambda b: [[round(float(x), 1), round(float(y), 1)] for x, y in
                         (b if isinstance(b, np.ndarray) else ((b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])))]
        return Line(_clean("".join(c.text for c in chars)), sum(c.confidence for c in chars) / max(1, len(chars)), box(quad), pieces[0].vertical,
                    [{"text": c.text, "confidence": round(c.confidence, 4), "quad": box(c.box),
                      "alternatives": [[t, round(p, 4)] for t, p in c.alternatives]} for c in chars])

    def _assemble(self, bgr: np.ndarray, pieces: list[_Piece]) -> Result:
        runs = layout.lines([p.quad for p in pieces], [p.vertical for p in pieces])
        groups = layout.paragraphs(runs)
        groups.sort(key=lambda g: (min(pieces[m].quad[:, 1].min() for i in g for m in runs[i].members)))
        lines, paragraphs = [], []
        for g in groups:
            first = len(lines)
            for i in g:
                members = [pieces[m] for m in runs[i].members]
                lines += map(self._line, [[p] for p in _split(members[0])] if len(members) == 1 else [members])
            paragraphs.append(list(range(first, len(lines))))
        return Result("\n".join("".join(lines[i].text for i in p) for p in paragraphs), paragraphs, lines, bgr.shape[1], bgr.shape[0])


def _split(piece: _Piece) -> list[_Piece]:
    """One box can hold several lines of text: give each its own box."""
    numbers = sorted({c.line for c in piece.chars})
    if len(numbers) == 1:
        return [piece]
    out = []
    for n in numbers:
        part = [c for c in piece.chars if c.line == n]
        out.append(_Piece(order_corners(cv2.boxPoints(cv2.minAreaRect(np.concatenate([c.box for c in part])))), part, piece.vertical))
    return out


def _is_vertical(chars: list[Char], w: int, h: int) -> bool:
    if len(chars) < 2:
        return h > 1.5 * w
    c = np.array([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in (v.box for v in chars)])
    d = np.abs(np.diff(c, axis=0))
    return bool(np.median(d[:, 1] - d[:, 0]) > 0)
