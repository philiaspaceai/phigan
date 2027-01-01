# Using Phigan from an AI agent

Phigan reads Japanese text in pictures. It runs offline on a CPU and needs no key.

## Install

```bash
pip install git+https://github.com/philiaspaceai/phigan
```

The models come with the package, about 50 MB. Nothing is downloaded at run time.

## Call it

```bash
phigan --json photo.jpg                       # whole photo, page or screenshot
phigan --json --crop bubble.png               # a picture that holds only one piece of text
phigan --json --characters photo.jpg          # also every character, with its box and alternatives
cat photo.jpg | phigan --json -               # from standard input
```

One line of JSON per picture, UTF-8, on standard output. Messages go to standard error. The exit code is 1 if any picture failed;
its JSON then is `{"image": ..., "error": ...}` and the other pictures are still read.

```json
{"image": "photo.jpg", "text": "paragraph\nparagraph", "width": 1000, "height": 760,
 "paragraphs": [{"text": "...", "lines": [0, 1]}],
 "lines": [{"text": "...", "confidence": 0.98, "quad": [[x, y], [x, y], [x, y], [x, y]], "vertical": false}]}
```

* `text`: paragraphs separated by `\n`. Lines of one paragraph are joined without a space, as Japanese is written.
* For receipts, tables and forms use `lines` with their `quad`, not `text`: rows and columns are not reconstructed.
* `quad`: top left, top right, bottom right, bottom left, in pixels of the picture.
* `confidence`: 0 to 1. Above 0.95 is usually right. Below 0.8, tell the user that the text is uncertain or look at `alternatives`.
* Spaces are not reported. `！` and `？` come out as `!` and `?`, full-width Latin letters as half-width.

Loading takes about a second, so pass many pictures in one call, or keep one `Phigan()` object in Python:

```python
from phigan import Phigan
ocr = Phigan()
result = ocr.read("photo.jpg").to_dict()
```

## Know its limits

* Japanese only. Latin letters and digits inside Japanese text work, other languages do not.
* Furigana is left out on purpose.
* Cursive writing from before about 1900 (kuzushiji) is not supported.
* Do not correct the text silently. OCR mistakes look like real words; say so if the meaning matters.

## Working on this repository

```bash
pip install -e ".[train,test]"
python -m pytest                              # all tests, without a GPU
python -m pytest tests/test_phigan.py -k crop # only the reader
```

* `src/phigan`: the package. `engine.py` is the whole path, `detector.py` finds text, `recognizer.py` reads it, `layout.py` joins lines.
* `training/phigan_training`: training, synthetic pictures, export. See `training/README.md`.
* `src/phigan/models/{encoder,chars,lines,classifier}.onnx` are built from `weights/` by `phigan_training.export`. Never edit or replace
  one without the other; a test compares them.
* `split_lines` in `training/phigan_training/data.py` and `_split_lines` in `recognizer.py` must stay the same.
* Names of parameters inside the model (`baris`, `kosong`, `awal`, ...) are Indonesian and part of the weight files. Do not rename them.
* Never commit pictures of Manga109-s or documents with personal data.
