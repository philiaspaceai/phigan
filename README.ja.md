# Phigan

**看板、レシート、手書き、書籍、漫画まで読める日本語 OCR。** 普通の CPU でオフライン動作し、必要なものをすべて含めて 50 MB です。

[English](README.md) · [Bahasa Indonesia](README.id.md) · 日本語

```bash
pip install git+https://github.com/philiaspaceai/phigan
phigan photo.jpg
```

![看板、レシート、手書き、縦書きの吹き出しを並べたテスト画像](tests/images/page.png)

```
今日はいい天気ですね!
本日の営業は終了しました
牛乳¥198合計¥1,280
明日の朝は早く起きます
```

* 横書きと縦書き、活字と手書きに対応。現代の画面から明治期（1900 年前後）の本まで読めます。
* 行ごとに位置と信頼度を返します。文字ごとの位置、信頼度、ほかの候補も取得できます。
* Python パッケージ、JSON を出力するコマンド、ほかの言語からも使える ONNX ファイルがあります。
* 自由に改造できます。再学習できる重み、学習用コード、合成画像の生成ツールを公開しています。

AI エージェントから使う場合は [AGENTS.md](AGENTS.md) を読ませてください。

## 使い方

```python
from phigan import Phigan

ocr = Phigan()

result = ocr.read("photo.jpg")            # 写真、ページ、スクリーンショット全体
print(result.text)                        # 段落ごとに改行
for line in result.lines:
    print(line.text, line.confidence, line.quad, line.vertical)

ocr.read_crop("bubble.png").text          # ひとまとまりの文字だけが写った画像
```

画像はファイルのパス、bytes、PIL 画像、RGB の numpy 配列で渡せます。読み込みに 1 秒ほどかかるので、`Phigan()` は一度だけ作って使い回してください。

```bash
phigan --json page1.png page2.png         # 画像ごとに JSON を 1 行
phigan --crop bubble.png                  # 文字の検出をせずに直接読む
phigan --help
```

Python 3.10 以上、Linux、macOS、Windows に対応しています。GPU を使うには `onnxruntime` の代わりに `onnxruntime-gpu` を入れ、
`Phigan(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])` としてください。

## 構成

写真を読むには二つの部品が必要で、それぞれ出どころが違います。

| | 役割 | サイズ | 元になったもの |
| --- | --- | --- | --- |
| **検出** | 文字のある場所を見つける。読むことはできない。 | 16 MB | PaddlePaddle の PP-OCRv6 medium 検出モデル。8 ビットで保存した以外は変更なし |
| **認識** | 見つけた部分を読む。Phigan のために学習したのはこの部分。 | 34 MB | muscgab さんの CharSpot v2-base に、もう一つの読み方を加えて追加学習したもの |

認識モデルは同じ部分を二通りに読みます。一方は文字を一つずつ見つけて判別し、読む順番を決めます。もう一方は行をたどり、行全体として読みます。
結果が食い違うときは、両方の確率を合わせて決めます。重みは 4 ビットと 8 ビットで保存しています。

`read` は両方を、`read_crop` は認識だけを実行します。

## 制限

* 日本語専用です。日本語の中の英数字は読めますが、ほかの言語は読めません。
* ふりがなは意図的に読み飛ばします。
* くずし字には対応していません。
* 表やレシートは行ごとに位置付きで返しますが、行と列の構造は復元しません。
* 空白は出力されず、`！？` は `!?` になります。
* 誤りはあります。特に、とても小さい文字やぼやけた文字、乱れた手書き、珍しい名前は苦手です。金額、薬、契約など大切な内容は必ず確認してください。
* 言葉を推測する言語モデルは使っていません。出力されるのは「ありそうな文」ではなく、画像に見えるものです。

## 自分用に育てる

フォークして、自分の読みたい文字で学習させて、そのまま使えます。手順は [training/README.md](training/README.md)（英語）にあります。

```bash
pip install -e ".[train]" && cd training
python -m phigan_training.prepare fonts strokes sentences
python -m phigan_training.train --out ../runs/mine --data ../data/mine:0.5 --synthetic printed:0.3,strokes:0.2
python -m phigan_training.export ../runs/mine ../runs/mine/onnx
phigan --models ../runs/mine/onnx photo.jpg
```

Python 以外でも、`src/phigan/models` のファイルは ONNX Runtime 1.20 以上があれば動きます。`recognizer.py`、`detector.py`、`layout.py` は短く、numpy と OpenCV
しか使わないので移植できます。セッションオプション `session.disable_quant_qdq` を `1` にしてください。設定しないと同じモデルでも約 2 倍遅くなります。

## ライセンス

コードも重みも Apache-2.0 です。商用かどうかを問わず、アプリへの組み込み、改変、再配布ができます。[LICENSE](LICENSE) と [NOTICE](NOTICE) を残してください。
学習には Manga109-s、JaWildText、KanjiVG などを使いました。すべての出典とライセンスは [CREDITS.md](CREDITS.md) にあります。
元になったモデルの学習データについての注記もあるので、企業で使う場合は確認してください。

日本語を学ぶ非営利コミュニティ Philia Space が作っています。
