"""Command line: phigan photo.jpg [photo2.png ...] [--json]"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="phigan", description="Japanese OCR. Prints the text of each picture.")
    p.add_argument("images", nargs="+", help="image files, or - to read one image from standard input")
    p.add_argument("--crop", action="store_true", help="the picture holds one piece of text (a line, a sign, a speech bubble): read it directly, without searching for text")
    p.add_argument("--json", action="store_true", help="print one JSON object per picture and per line of output")
    p.add_argument("--characters", action="store_true", help="with --json: add every character with its box and alternatives")
    p.add_argument("--min-confidence", type=float, default=0.3, metavar="P", help="drop pieces of text below this confidence (default 0.3)")
    p.add_argument("--threads", type=int, help="CPU threads (default: up to 4)")
    p.add_argument("--models", help="folder with another set of model files, for example your own fine-tuned Phigan")
    p.add_argument("--version", action="version", version=f"phigan {__version__}")
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):             # Windows pipes use an old code page without Japanese by default
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    from .engine import Phigan
    ocr, failed = Phigan(a.models, a.threads), 0
    for name in a.images:
        try:
            source = sys.stdin.buffer.read() if name == "-" else name
            r = ocr.read_crop(source) if a.crop else ocr.read(source, a.min_confidence)
        except (OSError, ValueError) as e:
            failed += 1
            if a.json:
                print(json.dumps({"image": name, "error": str(e)}, ensure_ascii=False), flush=True)
            print(f"{name}: {e}", file=sys.stderr)
            continue
        if a.json:
            print(json.dumps({"image": name} | r.to_dict(a.characters), ensure_ascii=False), flush=True)
        else:
            if len(a.images) > 1:
                print(f"== {name}")
            print(r.text, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
