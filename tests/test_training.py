"""The training tools, without a GPU. Slow parts are kept tiny."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from phigan_training.data import Batches, Folder, split_lines  # noqa: E402
from phigan_training.export import export  # noqa: E402
from phigan_training.losses import loss  # noqa: E402
from phigan_training.model import PhiganModel  # noqa: E402
from phigan_training.quantize import fake_quantize  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return PhiganModel.load(ROOT / "weights")


def test_released_model_is_reproducible(tmp_path):
    """The files in src/phigan/models are exactly what export.py makes of weights/."""
    import onnx
    from onnx import numpy_helper
    export(ROOT / "weights", tmp_path)
    for f in ("encoder", "chars", "lines", "classifier"):
        a, b = (onnx.load(d / f"{f}.onnx") for d in (tmp_path, ROOT / "src/phigan/models"))
        big = lambda m: {t.dims[0] * 10 ** 6 + t.dims[1]: numpy_helper.to_array(t).tobytes() for t in m.graph.initializer if len(t.dims) == 2 and t.name.endswith("_q")}
        assert big(a) == big(b)
    assert (tmp_path / "vocab.json").read_bytes() == (ROOT / "src/phigan/models/vocab.json").read_bytes()


def test_line_split_matches_package():
    from phigan.recognizer import _split_lines
    r = np.random.default_rng(0)
    for _ in range(50):
        n = int(r.integers(1, 20))
        a = np.stack((r.integers(0, 6, n) * 30, r.integers(0, 6, n) * 30), 1).astype(np.float32)
        b = np.concatenate((a, a + 25), 1)
        for x, y in zip(split_lines(b), _split_lines(b)):
            assert (x[0] == y[0]).all() and np.allclose(x[1], y[1]) and x[2] == y[2]


def test_loss_on_labelled_folder(model, tmp_path):
    for im in (ROOT / "tests/images").glob("*.png"):
        (tmp_path / im.name).write_bytes(im.read_bytes())
    boxes = [[10 + 20 * i, 5, 28 + 20 * i, 30] for i in range(5)]
    (tmp_path / "labels.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (
        dict(image="sign.png", text="本日の営業は終了しました"), dict(image="sign.png", text="本日の営業", boxes=boxes), dict(image="sign.png", text="\U0002a6d6"))), "utf-8")
    it = iter(Batches([(1, lambda i: Folder(tmp_path, i))], model.index, pixels=2 * 65536))
    seen = set()
    while len(seen) < 2:
        T = next(it)
        total, parts = loss(model, T)
        assert torch.isfinite(total.detach())
        seen.add("char" in parts)


def test_targets_match_the_released_model(model):
    """With undistorted pictures the released model must have almost no loss. Catches mistakes in boxes, lines or class numbers."""
    import cv2
    from phigan import Phigan
    from phigan_training.data import collate, make_sample
    from phigan_training.text import normalize_label
    im = cv2.imread(str(ROOT / "tests/images/sign.png"))[:, :, ::-1]
    chars = Phigan(threads=2).read_crop(im).lines[0].characters
    text = [normalize_label(c["text"]) for c in chars]
    boxes = np.float32([[*c["quad"][0], *c["quad"][2]] for c in chars])
    r = np.random.default_rng(0)
    alone = make_sample(r, (im, text, None, None, False), model.index)[1]
    full = make_sample(r, (im, text, boxes, np.zeros(len(text), bool), False), model.index)[1]
    with torch.no_grad():
        line, whole = loss(model, collate([alone]))[1], loss(model, collate([full]))[1]
    assert float(line["line"]) < 0.1
    assert float(whole["correct"]) == 1 and float(whole["line"]) < 0.1 and float(whole["order"]) < 0.1
    assert float(whole["heat"]) < 1 and float(whole["box"]) < 0.3


def test_quantization_is_stable(model):
    w = model.tail.cls.weight.data[:64]
    once = fake_quantize("tail.cls.weight", w)
    assert float((once - w).abs().max()) < float(w.abs().max()) / 20


def test_new_characters():
    m = PhiganModel.load(ROOT / "weights")
    n = len(m.characters)
    m.add_characters(["圡", "日"])
    assert m.characters[n:] == ["圡"] == m.config["characters"][n:] and m.index["圡"] == n
    assert m.classify_line(torch.zeros(1, 3, 704)).shape[-1] == n + 1
