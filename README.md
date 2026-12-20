# Makalah 1 — 2D Gaussian Splatting untuk Pemampatan Citra

*Analisis Kinerja 2D Gaussian Splatting untuk Pemampatan Citra Berdasarkan Karakteristik Tonal dan Kompleksitas Spasial* — IF4073 Pemrosesan Citra Digital.

Membandingkan 2D Gaussian Splatting (ala GaussianImage) dengan JPEG dan JPEG2000 **pada bpp yang sama**, dikelompokkan per kategori citra:
- **tonal**: gelap, kontras rendah, normal, kontras tinggi
- **spasial**: sewarna (mis. langit), sedang, bervariasi

## Struktur

```
gs2d/               renderer + optimasi Gaussian (PyTorch)
  model.py          parameter 8/Gaussian, render = penjumlahan Gaussian
  fit.py            loop optimasi (Adam, loss MSE)
  quant.py          hitung bpp, kuantisasi fp16 / 8-bit
common/             tanpa torch
  codecs.py         JPEG & JPEG2000 yang disetel ke target bpp
  metrics.py        PSNR, SSIM, error map, spektrum error, profil frekuensi
  karakteristik.py  padanan Python dari kode MATLAB (cadangan + cross-check)
  io_utils.py       baca/tulis citra, path
matlab/
  hitungFitur.m        mean, std, rentang p5-p95, entropi, gradien Sobel
  klasifikasiCitra.m   tentukan kategori tonal & spasial dari fitur
  main_karakteristik.m semua citra -> results/karakteristik.csv + scatter buat nala ambang
  tesKarakteristik.m   cek satu citra: asli, histogram, peta gradien
scripts/
  00_prepare_data.py  crop tengah + resize 256x256
  01_run_gs.py        fit GS untuk tiap citra x N
  02_run_codecs.py    JPEG/JPEG2000 di bpp yang sama dengan GS
  03_evaluate.py      tabel per kategori, kurva rate-distortion, scatter
  04_visualize.py     gambar detail satu citra (zoom, error, Gaussian, spektrum)
data/raw/           taruh dataset di sini (boleh pakai subfolder)
data/processed/     hasil 00 (otomatis)
results/            semua output (otomatis)
```

## Yang perlu di-download / install

1. **Python 3.10–3.12**
2. **PyTorch dengan CUDA**: ambil perintah install yang sesuai versi CUDA dari https://pytorch.org/get-started/locally/ (pilih OS, pip, CUDA). Cek GPU kebaca:
   ```
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
3. Paket lain:
   ```
   pip install -r requirements.txt
   ```
4. **MATLAB + Image Processing Toolbox** (untuk `matlab/`)
5. **Dataset** (taruh di `data/raw/`, subfolder bebas):
   - `data/raw/kodak/` — Kodak Lossless True Color Image Suite, 24 PNG: https://r0k.us/graphics/kodak/ (mirror: https://huggingface.co/datasets/Freed-Wu/kodak)
   - `data/raw/lol/` — LOL dataset (citra low-light 400×600) dari https://daooshee.github.io/BMVC2018website/ — ambil ±6 citra dari folder `low` saja untuk kategori gelap
   - `data/raw/high/` — pasangan terang (folder `our485/high`) dari 11 citra `low/`, adegan sama → perbandingan gelap vs terang terkontrol. Nama file harus sama dengan di `low/`.
   - `data/raw/div2k/` — 11 citra pilihan dari DIV2K validation HR (https://data.vision.ee.ethz.ch/cvl/DIV2K/): gelap bertekstur 0827, 0843, 0852, 0858, 0876, 0877; kabut 0856; latar polos 0844, 0862, 0868, 0898
   - `data/raw/sendiri/` — foto sendiri untuk kategori yang kurang (langit, tembok polos, kabut/kontras rendah, siluet/kontras tinggi, dedaunan/kerumunan untuk bervariasi)

## Urutan menjalankan

```
# 1. siapkan data (256x256)
python scripts/00_prepare_data.py

# 2. karakteristik & kategori -> results/karakteristik.csv
#    buka MATLAB, jalankan matlab/main_karakteristik.m
#    lihat jumlah citra per kategori; tambah foto kalau ada kategori < 5 citra
#    tala ambang di main_karakteristik.m (DAN di common/karakteristik.py) kalau perlu

# 3. tes cepat dulu (1 citra, N=100, 200 iterasi)
python scripts/01_run_gs.py --smoke
python scripts/02_run_codecs.py --smoke
python scripts/03_evaluate.py --smoke

# 4. cek satu citra beneran sebelum jalan semua
python scripts/01_run_gs.py --only kodak_kodim23 --n 1000

# 5a. pilih subset (maks ~5 citra per kategori) -> results/subset.csv
python scripts/00b_pilih_subset.py

# 5b. jalankan (bisa dihentikan & dilanjut, run yang sudah ada di-skip)
python scripts/01_run_gs.py --subset     # tanpa --subset = semua citra
python scripts/02_run_codecs.py
python scripts/03_evaluate.py

# 6. gambar detail untuk citra yang mau dibahas di makalah
python scripts/04_visualize.py --image kodak_kodim23 --n 1000

# 7. gambar & tabel ringkas untuk makalah -> makalah/gambar/, makalah/tabel_kategori.tex
python scripts/05_gambar_makalah.py

# 8. compile makalah (2x)
cd makalah; pdflatex makalah.tex; pdflatex makalah.tex
```

Nama citra = `<subfolder>_<nama file>`, misal `data/raw/kodak/kodim23.png` → `kodak_kodim23`.

## Output → Bab 4 makalah

| File | Isi |
|---|---|
| `results/tables/matched.csv` | per citra: PSNR/SSIM GS vs JPEG vs JPEG2000 di bpp sama + selisihnya |
| `results/tables/ringkasan_tonal.csv`, `ringkasan_spasial.csv` | rata-rata per kategori × metode × bpp |
| `results/tables/menang_tonal.csv`, `menang_spasial.csv` | per kategori × N: rata-rata tiap metode, metode terbaik, jumlah citra yang GS-nya menang |
| `results/figures/bar_<sumbu>_<fp16/q8>.png` | rata-rata PSNR & SSIM GS vs JPEG vs JPEG2000 per kategori, satu panel per N (jawaban "GS cocok di mana") |
| `results/figures/galeri_<sumbu>.png` | 1 citra wakil per kategori: asli / GS / JPEG / JPEG2000 + angka, terbaik ditandai ★ |
| `results/figures/rd_gelap_vs_terang_<psnr/ssim>.png` | pasangan LOL (adegan sama): gelap vs terang + selisih GS − kodek |
| `results/figures/rd_<sumbu>_<psnr/ssim>.png` | kurva rate-distortion per kategori (grafik utama) |
| `results/figures/scatter_delta.png` | selisih PSNR GS − kodek vs entropi & gradien (analisis kontinu) |
| `results/figures/<citra>/1_perbandingan.png` | asli / GS / JPEG / JPEG2000 + zoom + error map |
| `results/figures/<citra>/2_gaussian.png` | sebaran & ukuran Gaussian di atas citra asli |
| `results/figures/<citra>/3_spektrum.png`, `3b_profil_frekuensi.png` | frekuensi mana yang hilang tiap metode |
| `results/figures/<citra>/4_konvergensi.png` | PSNR vs iterasi untuk semua N |

## Catatan metodologi (masukkan ke makalah)

- **bpp GS**: fp16 = N × 8 × 16 / (H×W); q8 = (N × 8 × 8 + header) / (H×W). Belum pakai entropy coding → GS sedikit dirugikan (keterbatasan).
- **JPEG** dicari quality (1–100) yang bpp-nya paling dekat, untuk subsampling 4:2:0 dan 4:4:4; dipakai yang PSNR-nya tertinggi dalam toleransi 5% bpp (kolom `setting` di `codec_results.csv`, mis. `q92/444`); **JPEG2000** disetel rasionya berulang. Di citra 256×256, JPEG punya batas bawah bpp karena header file (~0,1 bpp), jadi di bpp sangat kecil selisihnya bisa besar. Kurva RD memakai **bpp aktual**, bukan target.
- Inisialisasi GS: posisi random uniform, warna diambil dari citra di posisi itu, skala ≈ jarak antar Gaussian. Iterasi sama untuk semua citra (default 3000).
- Ambang kategori **harus sama** di `matlab/main_karakteristik.m` dan `common/karakteristik.py`. Kalau `karakteristik.csv` (MATLAB) ada, itu yang dipakai; versi Python bisa dipakai untuk cross-check.

## Kalau ada masalah

- **CUDA out of memory**: kecilkan `chunk` di `gs2d/model.py` (fungsi `render`, default 4096) dan/atau pakai `use_ckpt=True` di `forward()`, atau pakai `--size 128` di skrip 00.
- **PSNR tidak naik / mentok rendah**: coba `--iters 5000` atau ubah learning rate di `gs2d/fit.py`.
- Estimasi waktu (RTX 4060 Laptop, renderer matmul): N=1000 ±62 detik per citra; keempat N ±3–4 menit per citra.
- Python yang dipakai: venv `Semester_7/Natural Language Processing/Week 7/venv_nlp` (torch 2.14.1+cu126). Aktifkan dulu:
  `& "<path>\venv_nlp\Scripts\Activate.ps1"`
