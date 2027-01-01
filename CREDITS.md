# Credits

Phigan 1.0 stands on the work of many people. None of the data below is stored in this repository.

## Models inside Phigan

| Part | Made from | Licence |
| --- | --- | --- |
| Recogniser (encoder, chars, lines, classifier) | [CharSpot v2-base](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) by muscgab, extended and trained further | Apache-2.0 |
| Text finder (detector) | [PP-OCRv6 medium detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx) by PaddlePaddle, stored in 8 bits, otherwise unchanged | Apache-2.0 |

CharSpot v2-base was itself trained by its author, partly on [animetext-ocr](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr), whose
pictures are CC BY-NC-SA 4.0, and released under Apache-2.0. We pass its weights on under the licence its author chose and did not use that data set
ourselves. If you need to be certain about the origin of every training picture, for example in a company, please look at this point.

## Training pictures

| Data | Used for | Licence |
| --- | --- | --- |
| [JaWildText](https://huggingface.co/datasets/llm-jp/jawildtext) by LLM-jp | signs, receipts, handwriting | Apache-2.0 |
| [Manga109-s](http://www.manga109.org/) by the Aizawa Yamasaki Matsui Laboratory, University of Tokyo, with the COO onomatopoeia annotations | speech bubbles, sound effects | Manga109-s licence: publishing trained models is allowed, redistributing the pictures is not |
| [ICDAR 2019 MLT](https://rrc.cvc.uab.es/?ch=15), Japanese part | signs | CC BY 4.0 |
| NDL Lab OCR training data ([pdmocrdataset](https://github.com/ndl-lab)) by the National Diet Library | old books | Public Domain Mark |
| NINJAL and CODH modern magazine data | old magazines | CC BY 4.0 |
| [CommonCatalog CC-BY](https://huggingface.co/datasets/common-canvas/commoncatalog-cc-by): Flickr photos taken in Japan | photos of all kinds | CC BY, by their photographers |
| Japanese-Political-Money documents collected by Isamu136 | filled-in forms | MIT |
| [OCR-Synthetic-Multilingual-v1](https://huggingface.co/datasets/nvidia/OCR-Synthetic-Multilingual-v1) by NVIDIA | synthetic lines | CC BY 4.0 |

Pictures that came without labels were labelled by OCR models (PP-OCRv6, PaddleOCR-VL, CharSpot and
[NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite), CC BY 4.0, National Diet Library) and kept where they agreed.
Google Lens and other closed OCR services were not used as teachers.

## Synthetic pictures

* Strokes: [KanjiVG](https://kanjivg.tagaini.net/), copyright Ulrich Apel, CC BY-SA 3.0.
* Fonts: Japanese families from [Google Fonts](https://github.com/google/fonts), SIL Open Font License 1.1.
* Sentences: [Tatoeba](https://tatoeba.org/) (CC BY 2.0 FR), Japanese Wikipedia (CC BY-SA), subtitle lines, and text of the old books above.

The pictures in `tests/images` were drawn with these tools and show no data of other people.

## Citations

If you publish work based on Phigan, please also cite the data that matters for your use. For Manga109-s:

* K. Aizawa et al., "Building a Manga Dataset 'Manga109' with Annotations for Multimedia Applications", IEEE MultiMedia 27(2), 2020.
* Y. Matsui et al., "Sketch-based Manga Retrieval using Manga109 Dataset", Multimedia Tools and Applications 76(20), 2017.
* J. Baek et al., "Manga109-v2026: Revisiting Manga109 Annotations for Modern Manga Understanding", Culture × AI Workshop at ICML, 2026.
* J. Baek, Y. Matsui, K. Aizawa, "COO: Comic Onomatopoeia Dataset for Recognizing Arbitrary or Truncated Texts", ECCV 2022.
