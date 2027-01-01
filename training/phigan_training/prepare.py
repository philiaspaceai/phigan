"""Download what the synthetic pictures are made of into ./data.

    python -m phigan_training.prepare fonts strokes sentences

fonts      Japanese fonts from Google Fonts. SIL Open Font License, see data/fonts/SOURCES.json
strokes    KanjiVG, copyright Ulrich Apel, CC BY-SA 3.0
sentences  Japanese sentences from Tatoeba, CC BY 2.0 FR. Any UTF-8 file data/sentences.txt with one sentence per line works instead.
"""
from __future__ import annotations

import argparse
import bz2
import gzip
import json
import pickle
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

GOOGLE = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
KANJIVG = "https://github.com/KanjiVG/kanjivg/releases/download/r20240807/kanjivg-20240807.xml.gz"
TATOEBA = "https://downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences.tsv.bz2"
FONTS = """aoboshione bizudgothic bizudmincho bizudpgothic bizudpmincho cherrybombone darumadropone delagothicone dotgothic16 hachimarupop
hinamincho ibmplexsansjp kaiseidecol kaiseiopti kaiseitokumin kiwimaru kleeone mplus1 mplus1p mplus2 mplusrounded1c mochiypopone monomaniacone
murecho newtegomin notosansjp notoserifjp pottaone rampartone reggaeone rocknrollone sawarabigothic sawarabimincho shipporiantique shipporimincho
shizuru slacksideone stick trainone yomogi yujiboku yujimai yujisyuku yuseimagic zenantique zenkakugothicnew zenkurenaido zenmarugothic zenoldmincho""".split()


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "phigan-training"}), timeout=120) as r:
        return r.read()


def fonts(out: Path) -> None:
    out = out / "fonts"
    out.mkdir(parents=True, exist_ok=True)

    def family(name: str):
        try:
            files = re.findall(r'filename: "([^"]+)"', get(f"{GOOGLE}{name}/METADATA.pb").decode())
        except OSError as e:
            print(f"  {name}: {e}")
            return name, []
        files = [f for f in files if "[" in f] or [f for f in files if re.search("Regular|Bold|Black|Light", f)] or files
        saved = []
        for f in list(dict.fromkeys(files))[:4]:
            target = out / f.replace("[", "_").replace("]", "")
            if not target.exists():
                target.write_bytes(get(f"{GOOGLE}{name}/{urllib.parse.quote(f)}"))
            saved.append(target.name)
        return name, saved

    with ThreadPoolExecutor(6) as pool:
        found = {n: f for n, f in pool.map(family, FONTS) if f}
    (out / "SOURCES.json").write_text(json.dumps({n: dict(license="OFL-1.1", source=f"https://github.com/google/fonts/tree/main/ofl/{n}", files=f)
                                                  for n, f in found.items()}, indent=1), "utf-8")
    print(f"fonts: {len(found)} families in {out}")


_TOKEN = re.compile(r"([MmCcSs])|(-?\d*\.?\d+(?:e-?\d+)?)")


def stroke_points(d: str, n: int = 24) -> np.ndarray:
    """SVG path of one KanjiVG stroke (M, C, S) -> n points, evenly spaced, in 0..1."""
    tokens, i, command, points = [a or float(b) for a, b in _TOKEN.findall(d)], 0, "", []
    at, control = np.zeros(2), None

    def pair():
        nonlocal i
        i += 2
        return np.array(tokens[i - 2:i], float)

    while i < len(tokens):
        if isinstance(tokens[i], str):
            command = tokens[i]
            i += 1
        origin = at if command.islower() else 0
        if command in "Mm":
            at = origin + pair()
            points.append(at)
            continue
        a = origin + pair() if command in "Cc" else (2 * at - control if control is not None else at)
        control, end = origin + pair(), origin + pair()
        t = np.linspace(0, 1, 17)[1:, None]
        points.extend((1 - t) ** 3 * at + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t ** 2 * control + t ** 3 * end)
        at = end
    p = np.array(points)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return (np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, j]) for j in (0, 1)], 1) / 109).astype(np.float32)


def strokes(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    shapes = {}
    for k in ElementTree.fromstring(gzip.decompress(get(KANJIVG))).iter("kanji"):
        c = chr(int(k.get("id").split("_")[-1].split("-")[0], 16))
        shapes.setdefault(c, [stroke_points(p.get("d")) for p in k.iter("path")])
    with open(out / "strokes.pkl", "wb") as f:
        pickle.dump(shapes, f)
    print(f"strokes: {len(shapes)} characters from KanjiVG (c) Ulrich Apel, CC BY-SA 3.0")


def sentences(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = bz2.decompress(get(TATOEBA)).decode("utf-8").splitlines()
    text = sorted({r.split("\t")[2].strip() for r in rows if r.count("\t") >= 2})
    text = [t for t in text if 4 <= len(t) <= 90]
    (out / "sentences.txt").write_text("\n".join(text), "utf-8")
    print(f"sentences: {len(text)} from Tatoeba, CC BY 2.0 FR")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=("fonts", "strokes", "sentences"))
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    a = p.parse_args()
    for w in a.what:
        globals()[w](a.out)
