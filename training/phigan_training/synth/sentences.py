"""What to write: whole sentences, favouring rare kanji, plus the things signs and receipts are full of."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

KATAKANA = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンァィゥェォッャュョー。「」、・"
HALF = dict(zip(KATAKANA, "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜｦﾝｧｨｩｪｫｯｬｭｮｰ｡｢｣､･"))
HALF |= {b: HALF[a] + "ﾞ" for a, b in zip("カキクケコサシスセソタチツテトハヒフヘホウ", "ガギグゲゴザジズゼゾダヂヅデドバビブベボヴ")}
HALF |= {b: HALF[a] + "ﾟ" for a, b in zip("ハヒフヘホ", "パピプペポ")}
SOUNDS = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワガギグゲゴザジズゼゾダデドバビブベボパピプペポ"
WORDS = ("Information Hotel Coffee Sale Open Close Ticket Audio Guide Wi-Fi Control Special Menu Lunch Dinner Floor Tel Fax Mail Station Exit "
         "Limited Express Village Hill Mall Family Style Digital Free Light Milk File Title Clinic School Library No. Vol. www. .co.jp .com").split()
RECEIPT = ("小計 合計 お預り お釣り 内消費税 外税8%対象額 10%対象 現金 クレジット 値引 ポイント 外税計 税込合計 お買上点数 電子マネー 前回残高").split()


def is_kanji(c: str) -> bool:
    return "\u3400" <= c <= "\u9fff"


def _jis() -> tuple[list[str], list[str]]:
    levels: tuple[list[str], list[str]] = ([], [])
    for k in range(16, 85):
        for t in range(1, 95):
            c = bytes([k + 160, t + 160]).decode("euc_jp", "ignore")
            if len(c) == 1 and is_kanji(c):
                levels[k >= 48].append(c)
    return levels


class Sentences:
    def __init__(self, file: Path):
        self.all = [s for s in Path(file).read_text("utf-8").splitlines() if len(s) > 3]
        if not self.all:
            raise ValueError(f"{file} holds no sentences")
        self.levels, self.where = _jis(), {}
        for i, s in enumerate(self.all):
            for c in set(s):
                if is_kanji(c) and len(v := self.where.setdefault(c, [])) < 60:
                    v.append(i)

    def sentence(self, r: np.random.Generator) -> str:
        """Half of the time a kanji is drawn first, evenly from JIS levels 1 and 2, and then a sentence that holds it."""
        if r.random() < 0.5:
            return self.all[r.integers(len(self.all))]
        level = self.levels[r.random() >= 0.8]
        c = level[r.integers(len(level))]
        if c in self.where and r.random() < 0.85:
            s = self.all[self.where[c][r.integers(len(self.where[c]))]]
            return s[max(0, s.index(c) - int(r.integers(0, 5))):]
        s = self.all[r.integers(len(self.all))][:24]
        spots = [i for i, x in enumerate(s) if is_kanji(x)] or [0]
        i = spots[r.integers(len(spots))]
        return s[max(0, i - int(r.integers(0, 5))):i] + c + s[i + 1:]

    def short(self, r, a: int, b: int) -> str:
        return re.sub("[。、「」]", "", self.sentence(r))[:r.integers(a, b)]

    def sound(self, r) -> str:
        s = "".join(r.choice(list(SOUNDS), r.integers(1, 4)))
        s = s * 2 if r.random() < 0.45 and len(s) < 3 else s
        s += r.choice(["", "ッ", "ッ", "ー", "ン", "ーッ", "…", "！", "ッ！"])
        return "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in s) if r.random() < 0.4 else s

    def latin(self, r) -> str:
        q = r.random()
        if q < 0.5:
            s = " ".join(r.choice(WORDS, r.integers(1, 4)))
            return s.upper() if r.random() < 0.35 else s
        if q < 0.7:
            return f"{r.integers(1, 13)}/{r.integers(1, 32)}({r.choice(list('月火水木金土日'))}){r.integers(0, 24)}:{r.integers(0, 60):02}"
        if q < 0.85:
            return "".join(map(str, r.integers(0, 10, r.integers(3, 12)))) + r.choice(["", "%", "ml", "g", "円", "個", "mm", "F", "階", "号"])
        return "".join(r.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-1Il"), r.integers(3, 11)))

    def receipt(self, r) -> str:
        q, price = r.random(), f"{int(10 ** r.uniform(1.3, 4.6)):,}"
        gap = " " * int(r.integers(4, 44)) if r.random() < 0.6 else ""          # name on the left, price far to the right
        if q < 0.42:
            return self.short(r, 2, 13) + gap + r.choice(["¥", ""]) + price
        if q < 0.68:
            return r.choice(RECEIPT) + gap + "¥" + price
        if q < 0.78:
            return f"20{r.integers(20, 30)}年{r.integers(1, 13)}月{r.integers(1, 29)}日 {r.integers(0, 24):02}:{r.integers(0, 60):02}"
        if q < 0.85:
            return f"No.{r.integers(1000, 99999)}"
        return self.short(r, 6, 22)

    def lines(self, r, style: str, known: set[str]) -> list[str] | None:
        """Lines that the chosen font can write completely."""
        for _ in range(60):
            if style in ("sign", "handwriting", "screen", "receipt") and r.random() < 0.13:
                out = [self.latin(r) + (self.short(r, 0, 9) if r.random() < 0.6 else "")]
            elif style in ("sign", "handwriting", "receipt", "book") and r.random() < 0.10:
                out = [self.short(r, 1, 3)]
            elif style == "sound":
                out = [self.sound(r)]
            elif style == "receipt":
                out = [self.receipt(r) for _ in range(r.choice([1, 1, 1, 1, 2, 3, 4]))]
                if r.random() < 0.45 and "ｱ" in known:
                    out = ["".join(HALF.get(c, c) for c in s) for s in out]
            elif style == "sign" and r.random() < 0.5:
                out = [self.short(r, 2, 11)]
            else:
                s = self.sentence(r)
                a, b = {"manga": (4, 9), "sign": (4, 16), "handwriting": (8, 24), "book": (12, 34), "screen": (12, 26)}[style]
                n = int(r.integers(a, b))
                out = [s[i:i + n] for i in range(0, len(s), n)][:r.integers(1, 4 if style == "sign" else 6)]
            out = ["".join(c for c in s if c in known or c == " ").strip() for s in out]
            out = [s for s in out if s]
            if out and sum(map(len, out)) >= (1 if style in ("sound", "sign") else 2):
                return out
        return None
