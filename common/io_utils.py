"""
Utilitas baca/tulis citra dan path proyek (tanpa torch).
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
IMG_EXT = {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".bmp", ".tif", ".tiff", ".webp"}


def load_image(path):
    """
    INPUT:
        path - path citra
    OUTPUT:
        img  - (h, w, 3) numpy float32 [0, 1]
    """
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def to_uint8(img):
    """
    INPUT:
        img - numpy float [0, 1] (boleh di luar range, nanti di-clip)
    OUTPUT:
        u8  - numpy uint8
    """
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def save_image(img, path):
    """
    INPUT:
        img  - numpy float [0, 1] atau uint8
        path - path tujuan (.png)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = img if img.dtype == np.uint8 else to_uint8(img)
    Image.fromarray(u8).save(path)


def list_processed():
    """
    OUTPUT:
        paths - list path PNG di data/processed, urut nama
    """
    return sorted(p for p in PROC_DIR.glob("*.png"))
