"""
Siapkan dataset: semua citra di data/raw (boleh pakai subfolder) di-crop tengah
jadi persegi lalu di-resize ke SIZE x SIZE, disimpan sebagai PNG di data/processed.
Nama file hasil = <subfolder>_<nama>.png supaya asal citranya kelihatan.

Pakai:
    python scripts/00_prepare_data.py            # default 256x256
    python scripts/00_prepare_data.py --size 128 # kalau mau lebih cepat
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image  # noqa: E402

from common.io_utils import IMG_EXT, PROC_DIR, RAW_DIR  # noqa: E402


def center_crop_resize(img, size):
    """
    INPUT:
        img  - PIL Image
        size - sisi output (piksel)
    OUTPUT:
        out  - PIL Image RGB size x size
    """
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.convert("RGB").crop((left, top, left + s, top + s)).resize(
        (size, size), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    files = sorted(p for p in RAW_DIR.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        print(f"Tidak ada citra di {RAW_DIR}. Taruh dataset di sana dulu.")
        return
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    for p in files:
        rel = p.relative_to(RAW_DIR)
        name = "_".join(list(rel.parts[:-1]) + [p.stem])
        name = re.sub(r"[^A-Za-z0-9_\-]+", "-", name)  # nama aman buat path
        out = PROC_DIR / f"{name}.png"
        center_crop_resize(Image.open(p), args.size).save(out)
        print(f"{rel}  ->  {out.name}")
    print(f"\nSelesai: {len(files)} citra ({args.size}x{args.size}) di {PROC_DIR}")


if __name__ == "__main__":
    main()
