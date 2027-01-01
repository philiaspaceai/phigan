"""Score the `phigan` package, or any other reader, on a labelled folder (`labels.jsonl`, see data.py).

    python -m phigan_training.evaluate my-pictures                       # each picture is one piece of text
    python -m phigan_training.evaluate my-pictures --models runs/mine/onnx
    python -m phigan_training.evaluate my-photos --photos                # whole photos: {"image": "a.jpg", "texts": ["line", ...]}
    python -m phigan_training.evaluate my-pictures --answers other.json  # {"0001.png": "text from another OCR", ...}

exact  share of pieces of text that are read without a single mistake. In photos: that appear completely in the output.
CER    wrong, missing and extra characters per character of the label.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .text import edit_distance, normalize_label

IGNORED = re.compile(r"[\s、。,，.．]")


def plain(text: str) -> str:
    """Spaces, commas and full stops are not scored."""
    return IGNORED.sub("", normalize_label(text))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--photos", action="store_true")
    p.add_argument("--answers", type=Path)
    p.add_argument("--wrong", type=int, default=0, metavar="N", help="print the first N mistakes")
    a = p.parse_args()
    rows = [json.loads(s) for s in (a.folder / "labels.jsonl").read_text("utf-8").splitlines() if s.strip()]
    answers = json.loads(a.answers.read_text("utf-8")) if a.answers else None
    if answers is None:
        from phigan import Phigan
        ocr = Phigan(a.models)
    exact = pieces = errors = length = shown = 0
    for x in rows:
        if answers is not None:
            read = answers.get(x["image"], "")
        else:
            r = (ocr.read if a.photos else ocr.read_crop)(a.folder / x["image"])
            read = r.text
        if a.photos:
            found = [plain(s) for s in read.split("\n")]
            for t in filter(None, map(plain, x["texts"])):
                ok = any(t in s for s in found)
                exact, pieces = exact + ok, pieces + 1
                if not ok and shown < a.wrong:
                    shown += 1
                    print(f"{x['image']}: missing {t}")
            continue
        want, got = plain(x["text"]), plain(read)
        if not want:
            continue
        exact, pieces, errors, length = exact + (want == got), pieces + 1, errors + edit_distance(want, got), length + len(want)
        if want != got and shown < a.wrong:
            shown += 1
            print(f"{x['image']}: {want}\n{'':{len(x['image'])}}  {got}")
    print(json.dumps(dict(pictures=len(rows), pieces=pieces, exact=round(100 * exact / max(1, pieces), 1)) | ({} if a.photos else dict(cer=round(100 * errors / max(1, length), 2)))))


if __name__ == "__main__":
    main()
