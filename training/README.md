# Training your own Phigan

You need Python 3.10 or newer. Training wants an NVIDIA GPU; 16 GB is comfortable, 8 GB works with a smaller `--pixels`. Everything else runs on a CPU.

```bash
git clone https://github.com/philiaspaceai/phigan
cd phigan
pip install -e ".[train,test]"
cd training
```

## 1. Label some pictures

A folder with pictures and one `labels.jsonl`, one picture per line:

```json
{"image": "0001.png", "text": "営業時間", "vertical": false}
{"image": "0002.png", "text": "定休日", "boxes": [[4, 3, 30, 29], [31, 3, 58, 30], [59, 2, 86, 30]]}
```

* Crop the pictures to one line of text each. With `boxes`, one box per character in reading order, a picture may hold several lines.
* Without boxes only the line reader learns from the picture; its backbone is shared, so the character reader gains a little too. Lines without
  boxes are much cheaper to make, and a mix works best.
* Write exactly what is there, mistakes included. Wrong labels hurt more than missing ones.
* Put about a tenth aside in another folder and never train on it.

A few hundred lines already help for one narrow kind of text, such as the forms of one company.

## 2. Get material for synthetic pictures

```bash
python -m phigan_training.prepare fonts strokes sentences
```

This downloads Japanese fonts, KanjiVG strokes and Tatoeba sentences into `../data`. Put your own sentences in `../data/sentences.txt`, one per line,
if your text uses special words. Mixing in synthetic pictures keeps Phigan from forgetting everything your own data does not show.

Styles: `printed` (mixes the next ones), `sign`, `receipt`, `book`, `manga`, `sound`, `screen`, `handwriting` (fonts) and `strokes` (drawn stroke by stroke).

## 3. Train

```bash
python -m phigan_training.train --out ../runs/mine --data ../data/mine:0.5 --synthetic printed:0.25,book:0.05,strokes:0.2 --minutes 120
```

The number after each colon is its share of the pictures. `--pixels 48` fills a 24 GB GPU. Watch `line` and `char` go down and `correct` go up.
The result is a moving average of the weights, saved every five minutes.

New characters: add `--add-characters 𠮷髙` and make sure they appear in your data.

## 4. Get ready for 4 bits

The released files hold 4-bit weights. A short last stage teaches the model to live with that:

```bash
python -m phigan_training.train --start ../runs/mine --out ../runs/mine-q --data ../data/mine:0.5 --synthetic printed:0.25,strokes:0.25 \
    --quantize-aware --lr 2e-5 --minutes 30
```

## 5. Export and measure

```bash
python -m phigan_training.export ../runs/mine-q ../runs/mine-q/onnx
python -m phigan_training.evaluate ../data/mine-test                                 # Phigan 1.0
python -m phigan_training.evaluate ../data/mine-test --models ../runs/mine-q/onnx    # yours
phigan --models ../runs/mine-q/onnx photo.jpg
```

`--float` exports full precision files. To make your model the default of your fork, copy the new weights to `weights/` and the ONNX files to
`src/phigan/models/`.

## How the model works

```
picture, scaled to about 256 cells of 16 x 16 pixels
  └─ backbone ── feature maps at 1/4, 1/8 and 1/16
       ├─ character reader: heat map -> box of every character -> class, and who follows whom
       └─ line reader: 12 samples across each line, 12 per line thickness along it -> CTC
            both share one classifier of 8230 classes; one class means "not a character", and is the blank of the CTC
merge: both readings are aligned by position, and their log probabilities averaged where they meet
```

The character reader, from CharSpot, knows where everything is and copes with curved, scattered and decorated text. The line reader, added for
Phigan, sees strokes in context and is stronger on small print, old books and handwriting. A character only one of them saw is kept if that reader
is sure: 30% for the character reader, 97% for the line reader.

`losses.py` trains six things at once: heat map, boxes, furigana, classes, reading order and lines.

## How 1.0 was trained

1. Start from CharSpot v2-base with the character list extended by the kanji of JIS X 0208, and add the line reader.
2. Train on the real and synthetic pictures in [CREDITS.md](../CREDITS.md), in several rounds on a single cloud GPU, each with a lower learning rate. Average the
   weights within and between rounds.
3. Two rounds with 4/8-bit weights in the forward pass.

The code here is a cleaned-up version of what was used. It leaves out parts tied to data we may not pass on, for example the matching of
pictures and labels for each data set, and some tuning of the mixture. So it will not give you the same weights again, but it starts from them: `weights/` holds the
final weights in half precision, and `src/phigan/models` is built from exactly those.
