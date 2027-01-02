# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Phigan is Japanese OCR: a Python package with ONNX models, plus everything needed to retrain it. What it does for callers, its limits, and the rules for
changing it are in AGENTS.md, which is part of this file:

@AGENTS.md

## Commands

```bash
python -m pytest tests/test_phigan.py                                            # the package, about 15 seconds
python -m pytest tests/test_training.py                                          # needs torch; the export check alone can take a minute
python -m pytest tests/test_training.py::test_released_model_is_reproducible     # one test
PYTHONPATH=src python -m phigan photo.jpg                                        # without installing
```

The training tools are a separate package that is not installed. Run them from `training/`:

```bash
cd training
python -m phigan_training.evaluate ../tests/images --wrong 9                     # score a labelled folder and print the mistakes
python -m phigan_training.export ../weights /tmp/onnx                            # weights -> the four reader files and vocab.json
python -m phigan_training.train --out ../runs/try --synthetic printed:0.5,strokes:0.5 --steps 4 --pixels 2 --device cpu   # smoke test, after `prepare`
```

CI runs the package tests on Linux, Windows and macOS with Python 3.10 and 3.13, and the training tests on Linux.

## How it fits together

**`read` (whole photo) and `read_crop` (one piece of text) are two different paths.** `read` in `engine.py` searches the picture at two sizes (`SIDES`), straightens
every box, reads each one, and then keeps a large box only if it reads better than the small boxes inside it (`_choose`). `layout.py` joins what is left into lines and
paragraphs. `read_crop` skips all of that and gives the picture to the reader as it is. Tight crops do clearly worse through `read`, so measure both when you change either.

**The reader (`recognizer.py`) reads every piece twice** from one set of feature maps: character by character (heat map, boxes, class, reading order), and line by line
(CTC). `_align` pairs the two readings by position and `_merge` averages their log probabilities. Both use the same classifier; one class means "not a character" and is
also the CTC blank. Four ONNX files belong together: `encoder` -> `chars` and `lines` -> `classifier`. The sampling grids for `lines` are computed in numpy and passed in.

**From weights to the released files.** `weights/` (half precision) -> `export.py` writes float graphs -> `pack` stores them in 4 and 8 bits with the rule in
`quantize.py`. Training with `--quantize-aware` uses that same rule. `detector.onnx` is not part of this: it is PP-OCRv6 medium detection with its weights rounded to
8 bits per channel, and nothing here rebuilds it.

**Training data has two forms.** Pictures with a box per character train both readers, pictures without boxes train only the line reader. `data.py` batches them
separately, and `losses.py` decides by looking for `heat` in the batch.

## Easy to miss

* Values that have to agree: `LINE_SAMPLES` and `MAX_STEPS` in `recognizer.py` with `SAMPLES` and `MAX_STEPS` in `training/phigan_training/model.py`.
  `test_targets_match_the_released_model` catches slips in how training pictures are prepared.
* The session option `session.disable_quant_qdq` in `engine.py` unpacks the weights once while loading. Without it reading takes about twice as long.
* More threads hardly speed up one piece of text. Reading several pieces at the same time does; the package does not do that yet.
* Searching a large photo at 1600 pixels needs close to 1 GB of memory, far more than reading.
* `tests/images` holds only pictures drawn by the tools in `training/phigan_training/synth`. Keep it that way, so that no one else's data ends up here.
* The scores in the README come from an exam that was kept locked and opened once, for 1.0. It is used up: a new model needs new, unseen pictures. Its rules (what is
  ignored, which characters count as equal) are described there and differ from `evaluate.py`, so the two kinds of numbers must not be compared.
* `README.md`, `README.id.md` and `README.ja.md` say the same thing. Change all three.
* A new version is raised in `pyproject.toml`, `src/phigan/__init__.py` and, for a new model, `weights/config.json`.
* PhiLook, an Android app, ships a Kotlin copy of `recognizer.py` and these model files under other names. Nothing updates it from here.
