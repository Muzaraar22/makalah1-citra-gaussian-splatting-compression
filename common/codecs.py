"""
Kodek pembanding: JPEG (DCT) dan JPEG2000 (DWT), disetel supaya bpp-nya
sedekat mungkin dengan target (bpp hasil GS).
"""
import io

import numpy as np
from PIL import Image


def _bpp_from_bytes(nbytes, h, w):
    return nbytes * 8 / (h * w)


def jpeg_encode(u8, quality):
    """
    INPUT:
        u8      - (h, w, 3) uint8
        quality - 1..95
    OUTPUT:
        recon   - (h, w, 3) float32 [0, 1] hasil decode
        bpp     - bpp aktual (termasuk header file)
    """
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG", quality=int(quality), optimize=True)
    nbytes = buf.tell()
    buf.seek(0)
    recon = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return recon, _bpp_from_bytes(nbytes, *u8.shape[:2])


def jpeg_at_bpp(u8, target_bpp):
    """
    Cari quality JPEG yang bpp-nya paling dekat ke target (binary search).

    INPUT:
        u8         - (h, w, 3) uint8
        target_bpp - bpp yang mau disamai
    OUTPUT:
        recon      - citra hasil decode
        bpp        - bpp aktual
        quality    - quality JPEG yang dipakai
    """
    lo, hi = 1, 95
    best = None
    while lo <= hi:
        q = (lo + hi) // 2
        recon, b = jpeg_encode(u8, q)
        if best is None or abs(b - target_bpp) < abs(best[1] - target_bpp):
            best = (recon, b, q)
        if b < target_bpp:
            lo = q + 1
        else:
            hi = q - 1
    return best


def jp2_encode(u8, ratio):
    """
    INPUT:
        u8    - (h, w, 3) uint8
        ratio - rasio kompresi target (24 / bpp untuk RGB 8-bit)
    OUTPUT:
        recon - citra hasil decode
        bpp   - bpp aktual (codestream .j2k, tanpa container jp2)
    """
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG2000", quality_mode="rates",
                             quality_layers=[float(ratio)], irreversible=True,
                             no_jp2=True)
    nbytes = buf.tell()
    buf.seek(0)
    recon = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return recon, _bpp_from_bytes(nbytes, *u8.shape[:2])


def jp2_at_bpp(u8, target_bpp, n_iter=6):
    """
    Setel rasio JPEG2000 supaya bpp aktual dekat target (koreksi berulang,
    karena rate control OpenJPEG tidak selalu pas).

    INPUT:
        u8         - (h, w, 3) uint8
        target_bpp - bpp target
        n_iter     - jumlah iterasi koreksi
    OUTPUT:
        recon      - citra hasil decode
        bpp        - bpp aktual
        ratio      - rasio kompresi yang dipakai
    """
    ratio = 24.0 / target_bpp
    best = None
    for _ in range(n_iter):
        recon, b = jp2_encode(u8, ratio)
        if best is None or abs(b - target_bpp) < abs(best[1] - target_bpp):
            best = (recon, b, ratio)
        if abs(b - target_bpp) / target_bpp < 0.02:
            break
        ratio = max(1.0, ratio * b / target_bpp)  # bpp kebesaran -> naikkan rasio
    return best
