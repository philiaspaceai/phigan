"""Label normalisation shared by training and evaluation."""
from __future__ import annotations

import unicodedata

SAME = {"～": "〜", "~": "〜", "￥": "¥", "−": "-", "―": "—", "ｰ": "ー", "•": "・", "∙": "・", "·": "・", "│": "|", "｜": "|",
        "‥": "…", "⋯": "…"}


def normalize_label(text: str) -> str:
    """Write a label the way the model writes its output: no spaces, one form per symbol, full-width kana, half-width Latin."""
    t = "".join(SAME.get(c, c) for c in text if not c.isspace())
    t = "".join(unicodedata.normalize("NFKC", c) if "\uff01" <= c <= "\uff9f" else c for c in t)
    return unicodedata.normalize("NFC", t).replace("...", "…").replace("\u3099", "゛").replace("\u309a", "゜")


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]
