# Phigan

**OCR bahasa Jepang untuk dunia nyata: papan, struk, tulisan tangan, buku, dan manga.** Jalan offline di CPU biasa, 50 MB sudah termasuk semuanya.

[English](README.md) · Bahasa Indonesia · [日本語](README.ja.md)

```bash
pip install git+https://github.com/philiaspaceai/phigan
phigan foto.jpg
```

![Halaman uji berisi papan, struk, tulisan tangan, dan balon bicara tegak](tests/images/page.png)

```
今日はいい天気ですね!
本日の営業は終了しました
牛乳¥198合計¥1,280
明日の朝は早く起きます
```

* Membaca tulisan mendatar dan tegak, cetak dan tangan, dari layar modern sampai buku zaman Meiji (sekitar tahun 1900).
* Tiap baris datang dengan letak dan tingkat keyakinannya. Tiap huruf juga, lengkap dengan calon lainnya.
* Tersedia sebagai paket Python, alat baris perintah dengan keluaran JSON, dan berkas ONNX untuk bahasa lain.
* Boleh diutak-atik: bobot yang bisa dilatih lagi, kode latihan, dan pembuat gambar buatan semuanya ada di sini.

Pakai AI agent? Suruh dia membaca [AGENTS.md](AGENTS.md).

## Cara pakai

```python
from phigan import Phigan

ocr = Phigan()

hasil = ocr.read("foto.jpg")              # foto utuh, halaman, atau tangkapan layar
print(hasil.text)                         # paragraf, dipisah baris baru
for baris in hasil.lines:
    print(baris.text, baris.confidence, baris.quad, baris.vertical)

ocr.read_crop("balon.png").text           # gambar yang isinya cuma satu tulisan
```

Gambarnya boleh berupa alamat berkas, bytes, gambar PIL, atau array numpy RGB. Buat satu objek `Phigan()` lalu pakai terus, karena memuatnya butuh
sekitar satu detik.

```bash
phigan --json hal1.png hal2.png           # satu objek JSON per gambar
phigan --crop balon.png                   # langsung baca, tanpa mencari tulisan dulu
phigan --help
```

Butuh Python 3.10 atau lebih baru, di Linux, macOS, atau Windows. Untuk GPU, pasang `onnxruntime-gpu` sebagai ganti `onnxruntime`, lalu panggil
`Phigan(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])`.

## Isinya

Membaca foto perlu dua bagian, dan asalnya berbeda:

| | Tugas | Ukuran | Asal |
| --- | --- | --- | --- |
| **Pencari** | Menandai letak tulisan. Tidak bisa membaca. | 16 MB | Pencari PP-OCRv6 medium dari PaddlePaddle, tidak diubah selain disimpan dalam 8 bit |
| **Pembaca** | Membaca satu potongan yang sudah ditandai. Bagian inilah yang dilatih untuk Phigan. | 34 MB | CharSpot v2-base dari muscgab, ditambah cara baca kedua dan dilatih lagi |

Pembacanya melihat tiap potongan dua kali. Yang satu mencari huruf satu per satu, mengenalinya, lalu menentukan urutan bacanya. Yang satu lagi menyusuri tiap
baris dan membacanya sebagai satu kesatuan. Kalau keduanya berbeda, peluang dari keduanya digabung untuk memutuskan. Bobotnya disimpan dalam 4 dan 8 bit.

`read` menjalankan keduanya. `read_crop` hanya menjalankan pembacanya.

## Batasannya

* Hanya bahasa Jepang. Huruf Latin dan angka di dalam tulisan Jepang terbaca, bahasa lain tidak.
* Furigana sengaja dilewati.
* Kuzushiji, tulisan sambung zaman Edo dan sebelumnya, tidak didukung.
* Tabel dan struk: tiap baris datang dengan letaknya, tapi baris dan kolom tabelnya tidak disusun kembali.
* Spasi tidak dilaporkan, dan `！？` keluar sebagai `!?`.
* Masih bisa salah, terutama di tulisan sangat kecil atau buram, tulisan tangan yang berantakan, dan nama yang jarang. Periksa lagi hal penting seperti
  jumlah uang, obat, atau kontrak.
* Tidak ada model bahasa yang menebak kata. Yang keluar adalah apa yang terlihat di gambar, bukan apa yang paling mungkin.

## Bikin versimu sendiri

Fork, latih dengan jenis tulisanmu, lalu pakai. [training/README.md](training/README.md) (bahasa Inggris) menjelaskannya langkah demi langkah:

```bash
pip install -e ".[train]" && cd training
python -m phigan_training.prepare fonts strokes sentences
python -m phigan_training.train --out ../runs/punyaku --data ../data/punyaku:0.5 --synthetic printed:0.3,strokes:0.2
python -m phigan_training.export ../runs/punyaku ../runs/punyaku/onnx
phigan --models ../runs/punyaku/onnx foto.jpg
```

Tidak memakai Python? Berkas di `src/phigan/models` bisa dijalankan di mana saja lewat ONNX Runtime 1.20 atau lebih baru. `recognizer.py`, `detector.py`, dan
`layout.py` pendek dan hanya memakai numpy dan OpenCV, jadi bisa disalin ke bahasa lain. Pasang opsi sesi `session.disable_quant_qdq` ke `1`; tanpa itu
model yang sama kira-kira dua kali lebih lambat.

## Lisensi

Apache-2.0, baik kode maupun bobotnya: boleh dipakai di aplikasimu, komersial atau tidak, boleh diubah dan disebarkan lagi. Sertakan [LICENSE](LICENSE) dan
[NOTICE](NOTICE). Phigan dilatih antara lain dengan Manga109-s, JaWildText, dan KanjiVG. Semua sumber dan lisensinya ada di [CREDITS.md](CREDITS.md),
termasuk catatan soal data model dasarnya yang mungkin perlu dibaca perusahaan.

Dibuat oleh Philia Space, komunitas nirlaba untuk belajar bahasa Jepang.
