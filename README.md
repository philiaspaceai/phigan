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

## How well does it read?

Share of texts read **without a single mistake**, in percent. The exam was made before training, kept locked, and opened once, for the finished 1.0.

| | Pictures | Phigan 1.0 | PhiLook 1.10.0 | Phigan, original labels | PhiLook, original labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signs, whole photos | 100 | **86.2** | 84.4 | 82.2 | 80.4 |
| Street text, cropped | 341 | **87.3** | 83.4 | 70.2 | 65.5 |
| Receipts, whole photos | 80 | **93.5** | 88.3 | 90.3 | 84.3 |
| Receipts from another source ¹ | 70 | 96.0 | **96.7** | 94.9 | 96.0 |
| Handwriting, whole pages | 144 | **70.9** | 68.5 | 69.4 | 66.7 |
| Old books, cropped lines | 500 | **85.0** | 59.6 | 80.1 | 48.8 |
| Manga speech bubbles, cropped | 400 | **95.2** | 92.2 | 95.2 | 92.2 |
| Difficult manga text, cropped | 200 | **91.6** | 77.9 | 91.6 | 77.9 |
| Manga, whole pages | 96 | **95.5** | 94.5 | 95.5 | 94.5 |
| Average of the first six | | **86.5** | 80.2 | 81.2 | 73.6 |

¹ Share of Japanese characters found, because this source does not label every line.

PhiLook is our own Android app. Its version 1.10.0 combines several OCR models, PP-OCRv6 among them, with a dictionary and a language model, and is what Phigan
was made to replace. Please read the numbers with this in mind:

* **We aimed higher.** The goal was 90 for each kind and 93 on average. Handwriting (70.9), old books (85.0), signs (86.2) and street text (87.3) are not there yet.
* **One step back.** On the second set of receipts PhiLook finds slightly more: 96.7 against 96.0.
* **The labels were corrected first.** Public data sets contain wrong labels. Before the exam was opened, another model (Muse Ember) copied every line twice without seeing the label or
  any answer of Phigan or PhiLook. A label was replaced only if both copies agreed against it, and a line left out only if both marked it as unreadable. Manga and lines
  with personal data were not sent and keep their labels. 43 pairs of an old and a modern form of one kanji that labels often mix up, such as `敎` and `教`, count as equal. The last two columns show the same
  answers with the untouched labels.
* **Cropped means cropped.** Street text, books and speech bubbles were given to the reader directly. When Phigan has to find the text itself in such tight crops, it does worse: on our
  practice set, speech bubbles fall from 96.5 to 88.5. Use `read_crop` for pictures that are already cut out.
* **PhiLook likes some margin around cropped text** and did not get any in this exam. With a margin it scores 68.0 instead of 65.5 on street text, 50.7 instead of 48.8 on old books,
  91.5 instead of 92.2 on speech bubbles and 79.4 instead of 77.9 on difficult manga text (original labels). Phigan stays ahead on all four.
* Not scored: spaces, punctuation, brackets and symbols, upper against lower case, and the long vowel mark `ー`, which labels mix up with dashes. So a text counted as
  perfect can still differ in these.

It is careful rather than quick: about 0.3 seconds for one line or speech bubble, 8 to 20 seconds for a photo with 20 to 45 lines, on four cores of a 2.1 GHz server CPU.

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
