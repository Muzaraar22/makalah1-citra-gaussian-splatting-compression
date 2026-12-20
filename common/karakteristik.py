"""
Padanan Python dari matlab/hitungFitur.m + klasifikasiCitra.m.
Dipakai kalau results/karakteristik.csv (hasil MATLAB) belum ada,
dan buat cross-check: hasilnya harus (hampir) sama dengan MATLAB.
"""
import numpy as np
from scipy.ndimage import correlate

# HARUS sama dengan ambang di matlab/main_karakteristik.m
AMBANG = {
    "gelap": 60, "rentangRendah": 100, "stdTinggi": 70,
    "entropiRendah": 6.5, "gradienRendah": 0.10,
    "entropiTinggi": 7.3, "gradienTinggi": 0.30,
}

_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)


def rgb2gray_u8(img):
    """
    INPUT:
        img  - (h, w, 3) float [0, 1]
    OUTPUT:
        gray - (h, w) uint8, rumus sama dengan rgb2gray MATLAB
    """
    u8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8).astype(np.float64)
    g = 0.298936021293775 * u8[..., 0] + 0.587043074451121 * u8[..., 1] \
        + 0.114020904255103 * u8[..., 2]
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


def hitung_fitur(img):
    """
    INPUT:
        img   - (h, w, 3) float [0, 1]
    OUTPUT:
        fitur - dict rataRata, stdDev, rentang, entropi, gradien
    """
    gray = rgb2gray_u8(img)
    x = gray.astype(np.float64).ravel()
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    cdf = np.cumsum(p)
    p5 = int(np.argmax(cdf >= 0.05))
    p95 = int(np.argmax(cdf >= 0.95))
    pn = p[p > 0]
    gd = gray.astype(np.float64) / 255.0
    gx = correlate(gd, _SOBEL_X, mode="nearest")
    gy = correlate(gd, _SOBEL_X.T, mode="nearest")
    return {
        "rataRata": x.mean(), "stdDev": x.std(), "rentang": p95 - p5,
        "entropi": float(-(pn * np.log2(pn)).sum()),
        "gradien": float(np.sqrt(gx ** 2 + gy ** 2).mean()),
    }


def klasifikasi(f, a=AMBANG):
    """
    INPUT:
        f - dict hasil hitung_fitur
        a - dict ambang
    OUTPUT:
        (tonal, spasial)
    """
    if f["rataRata"] < a["gelap"]:
        tonal = "gelap"
    elif f["rentang"] < a["rentangRendah"]:
        tonal = "kontras_rendah"
    elif f["stdDev"] > a["stdTinggi"]:
        tonal = "kontras_tinggi"
    else:
        tonal = "normal"
    if f["entropi"] < a["entropiRendah"] and f["gradien"] < a["gradienRendah"]:
        spasial = "sewarna"
    elif f["entropi"] > a["entropiTinggi"] and f["gradien"] > a["gradienTinggi"]:
        spasial = "bervariasi"
    else:
        spasial = "sedang"
    return tonal, spasial
