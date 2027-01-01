# Phigan

**Japanese OCR for the real world: signs, receipts, handwriting, books and manga.** Offline, on a normal CPU, 50 MB with everything included.

English · [Bahasa Indonesia](README.id.md) · [日本語](README.ja.md)

```bash
pip install git+https://github.com/philiaspaceai/phigan
phigan photo.jpg
```

![A test page with a sign, a receipt, handwriting and a vertical speech bubble](tests/images/page.png)

```
今日はいい天気ですね!
本日の営業は終了しました
牛乳¥198合計¥1,280
明日の朝は早く起きます
```

* Horizontal and vertical text, printed and handwritten, from modern screens back to books of the Meiji era (about 1900).
* Every line comes with its position and confidence. Every character too, with the runners-up.
* A Python package, a command line tool with JSON output, and plain ONNX files for anything else.
* Made to be changed: trainable weights, training code and a generator for synthetic pictures are all here.

Using an AI agent? Point it to [AGENTS.md](AGENTS.md).

## Use it

```python
from phigan import Phigan

ocr = Phigan()

result = ocr.read("photo.jpg")            # a whole photo, page or screenshot
print(result.text)                        # paragraphs, separated by new lines
for line in result.lines:
    print(line.text, line.confidence, line.quad, line.vertical)

ocr.read_crop("bubble.png").text          # a picture that holds just one piece of text
```

Pictures can be paths, bytes, PIL images or RGB numpy arrays. Keep one `Phigan()` object and reuse it: loading takes about a second.

```bash
phigan --json page1.png page2.png         # one JSON object per picture
phigan --crop bubble.png                  # skip the search for text
phigan --help
```

Python 3.10 or newer, on Linux, macOS and Windows. For a GPU, install `onnxruntime-gpu` instead of `onnxruntime` and pass
`Phigan(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])`.

## What is inside

Two things are needed to read a photo, and they come from different places:

| | Job | Size | Origin |
| --- | --- | --- | --- |
| **Finder** | Marks where text is. Cannot read. | 16 MB | PP-OCRv6 medium detection by PaddlePaddle, unchanged except for 8-bit storage |
| **Reader** | Reads one marked piece. This is the part trained for Phigan. | 34 MB | CharSpot v2-base by muscgab, extended with a second way of reading and trained further |

The reader looks at each piece twice. One half finds every single character, names it and works out the reading order. The other half goes along
each line and reads it as a whole. Where they disagree, their probabilities decide together. The weights are stored in 4 and 8 bits.

`read` runs both parts. `read_crop` runs only the reader.

## Limits

* Japanese only. Latin letters and digits inside Japanese text are read, other languages are not.
* Furigana is skipped on purpose.
* Kuzushiji, the cursive writing of the Edo period and before, is not supported.
* Tables and receipts: you get each line with its position, but rows and columns are not put back together.
* Spaces are not reported, and `！？` come out as `!?`.
* It makes mistakes, mostly in tiny or blurred text, messy handwriting and rare names. Check anything that matters, such as amounts, medicine or contracts.
* No language model is used to guess words. What you get is what the picture looks like, not what would be likely.

## Make it your own

Fork it, train it on your kind of text, ship it. [training/README.md](training/README.md) goes through it step by step:

```bash
pip install -e ".[train]" && cd training
python -m phigan_training.prepare fonts strokes sentences
python -m phigan_training.train --out ../runs/mine --data ../data/mine:0.5 --synthetic printed:0.3,strokes:0.2
python -m phigan_training.export ../runs/mine ../runs/mine/onnx
phigan --models ../runs/mine/onnx photo.jpg
```

Not using Python? The files in `src/phigan/models` run anywhere ONNX Runtime 1.20 or newer does. `recognizer.py`, `detector.py` and `layout.py` are short and
depend on numpy and OpenCV only, so they can be ported. Set the session option `session.disable_quant_qdq` to `1`; without it the same model is about twice as slow.

## Licence

Apache-2.0, code and weights alike: use it in your app, commercial or not, change it and pass it on. Keep [LICENSE](LICENSE) and [NOTICE](NOTICE).
Phigan was trained with, among others, Manga109-s, JaWildText and KanjiVG. All sources and their licences are in [CREDITS.md](CREDITS.md),
including a note on the data of the base model that companies may want to read.

Made by Philia Space, a non-profit community for learning Japanese.
