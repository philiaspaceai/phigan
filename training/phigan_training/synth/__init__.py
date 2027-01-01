"""Synthetic training pictures. Every sample is (RGB picture, characters in reading order, boxes, furigana?, vertical?)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..text import normalize_label

STYLES = ("printed", "sign", "receipt", "book", "manga", "sound", "screen", "handwriting", "strokes")


class Synthetic:
    """`style`: one of STYLES. "printed" mixes the font styles, "book" looks like microfilm of old books, "strokes" is handwriting
    drawn from KanjiVG strokes, "handwriting" uses handwriting fonts."""

    def __init__(self, style: str, assets: str | Path, index: dict[str, int] | None = None):
        if style not in STYLES:
            raise ValueError(f"unknown style {style!r}; choose from {', '.join(STYLES)}")
        from .sentences import Sentences
        self.style, assets = style, Path(assets)
        self.sentences = Sentences(assets / "sentences.txt")
        if style == "strokes":
            from .strokes import Strokes
            self.maker = Strokes(assets / "strokes.pkl")
        else:
            from .fonts import Fonts
            self.maker = Fonts(assets / "fonts", index)

    def sample(self, r: np.random.Generator):
        s = self.maker.sample(r, self.sentences) if self.style == "strokes" else self.maker.sample(r, self.sentences, None if self.style == "printed" else self.style)
        if s is None:
            return None
        im, text, boxes, ruby, vertical = s
        text = [normalize_label(c) for c in text]
        keep = [i for i, c in enumerate(text) if len(c) == 1]
        if not keep or ruby[keep].all():
            return None
        return im, [text[i] for i in keep], boxes[keep], ruby[keep], vertical
