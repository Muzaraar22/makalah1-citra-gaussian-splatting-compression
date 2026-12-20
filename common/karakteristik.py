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
    "gradienRendah": 0.10,                          # sewarna: gradien < ini (gradien saja)
    "entropiTinggi": 7.3, "gradienTinggi": 0.30,    # bervariasi: entropi > DAN gradien >
}

_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)


def rgb2gray_float(img):
    """
    INPUT:
        img  - (h, w, 3) float [0, 1]
    OUTPUT:
        gray - (h, w) float skala 0-255 (BELUM dibulatkan), rumus sama dengan rgb2gray MATLAB
    """
    u8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8).astype(np.float64)
    return 0.298936021293775 * u8[..., 0] + 0.587043074451121 * u8[..., 1] \
        + 0.114020904255103 * u8[..., 2]


def _bulat(x):
    """Pembulatan ala MATLAB (setengah menjauhi nol), np.round pakai setengah-ke-genap."""
    return np.floor(x + 0.5)


def rgb2gray_u8(img):
    """
    INPUT:
        img  - (h, w, 3) float [0, 1]
    OUTPUT:
        gray - (h, w) uint8, rumus sama dengan rgb2gray MATLAB
    """
    return np.clip(_bulat(rgb2gray_float(img)), 0, 255).astype(np.uint8)


def _entropi(gray_u8):
    """
    INPUT:
        gray_u8 - citra uint8
    OUTPUT:
        entropi histogram 256 bin (bit)
    """
    p = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _gradien(g01):
    """
    INPUT:
        g01 - citra float skala 0-1
    OUTPUT:
        rata-rata magnitudo gradien Sobel (tepi pakai replikasi, sama dengan imgradient MATLAB)
    """
    gx = correlate(g01, _SOBEL_X, mode="nearest")
    gy = correlate(g01, _SOBEL_X.T, mode="nearest")
    return float(np.sqrt(gx ** 2 + gy ** 2).mean())


def hitung_fitur(img):
    """
    Semua fitur yang dipakai klasifikasi dihitung dari citra keabuan apa adanya, karena
    PSNR/MSE juga dihitung di nilai piksel asli. Versi ternormalisasi kontras (stretch
    persentil 1-99) cuma disimpan sebagai pembanding: normalisasi memperkuat noise di citra
    berentang sempit (kabut, tembok) sehingga tidak dipakai (lihat update.md #5 & #6).

    INPUT:
        img   - (h, w, 3) float [0, 1]
    OUTPUT:
        fitur - dict rataRata, stdDev, rentang (tonal); entropi, gradien (spasial);
                entropiNorm, gradienNorm (ternormalisasi kontras, pembanding saja)
    """
    gf = rgb2gray_float(img)
    gray = np.clip(_bulat(gf), 0, 255).astype(np.uint8)
    # bulatkan ke 6 desimal: piksel abu murni (R=G=B) jatuh tepat di x.5 setelah stretch,
    # dan error 1e-16 dari urutan operasi beda antara MATLAB & NumPy menentukan arah
    # pembulatannya. Setelah ini semua operasi deterministik -> hasil identik dengan MATLAB
    gf = _bulat(gf * 1e6) / 1e6
    x = gray.astype(np.float64).ravel()
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist / hist.sum())
    persentil = lambda q: int(np.argmax(cdf >= q))  # noqa: E731
    p1, p5, p95, p99 = (persentil(q) for q in (0.01, 0.05, 0.95, 0.99))

    # contrast stretching pada keabuan float (sebelum dibulatkan): kalau dilakukan pada
    # uint8, entropi tidak berubah karena level cuma dipetakan ulang satu-satu
    gs = np.clip((gf - p1) / max(p99 - p1, 1), 0, 1)
    return {
        "rataRata": x.mean(), "stdDev": x.std(), "rentang": p95 - p5,
        "entropi": _entropi(gray),
        "gradien": _gradien(gray.astype(np.float64) / 255.0),
        "entropiNorm": _entropi(_bulat(gs * 255).astype(np.uint8)),
        "gradienNorm": _gradien(gs),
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
    # sewarna cukup dari gradien: entropi histogram mengukur sebaran tonal, bukan kerataan
    # (langit polos bergradasi punya gradien kecil tapi entropi tinggi)
    if f["gradien"] < a["gradienRendah"]:
        spasial = "sewarna"
    elif f["entropi"] > a["entropiTinggi"] and f["gradien"] > a["gradienTinggi"]:
        spasial = "bervariasi"
    else:
        spasial = "sedang"
    return tonal, spasial


def muat_karakteristik(names):
    """
    Ambil karakteristik citra: dari results/karakteristik.csv (MATLAB) kalau ada
    dan lengkap, kalau tidak dihitung di Python (disimpan ke karakteristik_py.csv).

    INPUT:
        names - list nama citra yang dibutuhkan
    OUTPUT:
        kar   - DataFrame image, rataRata, stdDev, rentang, entropi, gradien, tonal, spasial
    """
    import pandas as pd

    from .io_utils import PROC_DIR, RES_DIR, load_image

    mat_csv = RES_DIR / "karakteristik.csv"
    if mat_csv.exists():
        kar = pd.read_csv(mat_csv)
        hilang = set(names) - set(kar["image"])
        if not hilang:
            print(f"Karakteristik dari MATLAB: {mat_csv}")
            return kar
        print(f"karakteristik.csv (MATLAB) kurang {len(hilang)} citra -> hitung ulang pakai Python")
    else:
        print("karakteristik.csv (MATLAB) belum ada -> hitung pakai Python")
    rows = []
    for name in names:
        f = hitung_fitur(load_image(PROC_DIR / f"{name}.png"))
        tonal, spasial = klasifikasi(f)
        rows.append({"image": name, **f, "tonal": tonal, "spasial": spasial})
    kar = pd.DataFrame(rows)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    kar.to_csv(RES_DIR / "karakteristik_py.csv", index=False)
    return kar
