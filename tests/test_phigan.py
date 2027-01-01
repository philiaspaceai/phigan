import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from phigan import Phigan

IMAGES = Path(__file__).parent / "images"
LABELS = [json.loads(s) for s in (IMAGES / "labels.jsonl").read_text("utf-8").splitlines()]
same = lambda t: "".join(t.split()).replace("！", "!")


@pytest.fixture(scope="module")
def ocr():
    return Phigan(threads=2)


@pytest.mark.parametrize("label", LABELS, ids=lambda x: x["image"])
def test_crop(ocr, label):
    r = ocr.read_crop(IMAGES / label["image"])
    assert r.text == same(label["text"])
    assert "".join(v.text for v in r.lines) == r.text
    assert all(0 < v.confidence <= 1 for v in r.lines)


def test_page(ocr):
    r = ocr.read(IMAGES / "page.png")
    text = [r.lines[i].text for p in r.paragraphs for i in p]
    for t in ("本日の営業は終了しました", "牛乳¥198", "合計¥1,280", "明日の朝は早く起きます"):
        assert t in text
    assert "今日はいい天気ですね!" in r.text.split("\n")
    assert any(v.vertical for v in r.lines)
    for v in r.lines:
        assert len(v.characters) >= 1
        q = np.array(v.quad)
        assert q[:, 0].min() > -60 and q[:, 0].max() < r.width + 60


def test_inputs(ocr):
    from PIL import Image
    path = IMAGES / "sign.png"
    want = ocr.read_crop(path).text
    im = Image.open(path)
    assert ocr.read_crop(path.read_bytes()).text == ocr.read_crop(im).text == ocr.read_crop(np.asarray(im.convert("RGB"))).text == want


@pytest.mark.parametrize("shape", [(1, 1, 3), (5, 300, 3), (300, 7, 3), (64, 64), (40, 2000, 3)])
def test_empty(ocr, shape):
    im = np.full(shape, 255, np.uint8)
    assert ocr.read(im).text == "" and ocr.read_crop(im).lines == []


def test_bad_input(ocr):
    with pytest.raises(ValueError):
        ocr.read(b"not an image")
    with pytest.raises(ValueError):
        ocr.read(np.zeros((4, 4), np.float32))


def test_cli():
    run = lambda *a: subprocess.run([sys.executable, "-m", "phigan", *a], capture_output=True, text=True, encoding="utf-8")
    r = run("--crop", "--json", "--characters", str(IMAGES / "sign.png"), "missing.png")
    first, second = map(json.loads, r.stdout.splitlines())
    assert r.returncode == 1 and "error" in second
    assert first["text"] == "本日の営業は終了しました"
    assert len(first["lines"][0]["characters"]) == 12
