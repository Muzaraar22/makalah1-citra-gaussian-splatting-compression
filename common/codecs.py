"""
Kodek pembanding: JPEG (DCT) dan JPEG2000 (DWT), disetel supaya bpp-nya
sedekat mungkin dengan target (bpp hasil GS).
"""
import io

import numpy as np
from PIL import Image


def _bpp_from_bytes(nbytes, h, w):
    return nbytes * 8 / (h * w)


SUBSAMPLING = {"420": 2, "444": 0}  # kode subsampling Pillow
TOLERANSI_BPP = 0.05                # selisih relatif bpp yang masih dianggap "bpp sama"


def jpeg_encode(u8, quality, subsampling="420"):
    """
    INPUT:
        u8          - (h, w, 3) uint8
        quality     - 1..100
        subsampling - '420' (bawaan, resolusi warna setengah) atau '444' (warna penuh)
    OUTPUT:
        recon       - (h, w, 3) float32 [0, 1] hasil decode
        bpp         - bpp aktual (termasuk header file)
    """
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG", quality=int(quality), optimize=True,
                             subsampling=SUBSAMPLING[subsampling])
    nbytes = buf.tell()
    buf.seek(0)
    recon = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return recon, _bpp_from_bytes(nbytes, *u8.shape[:2])


def _jpeg_cari_quality(u8, target_bpp, subsampling):
    """
    Binary search quality untuk satu mode subsampling.

    INPUT:
        u8          - (h, w, 3) uint8
        target_bpp  - bpp target
        subsampling - '420' atau '444'
    OUTPUT:
        (recon, bpp, quality) dengan bpp paling dekat ke target
    """
    # sampai 100: dengan batas 95, citra gelap/polos tidak bisa mencapai bpp target di N besar
    # (mis. low_741 mentok 1,39 bpp padahal target 3,91) -> perbandingan jadi tidak adil
    lo, hi = 1, 100
    best = None
    while lo <= hi:
        q = (lo + hi) // 2
        recon, b = jpeg_encode(u8, q, subsampling)
        if best is None or abs(b - target_bpp) < abs(best[1] - target_bpp):
            best = (recon, b, q)
        if b < target_bpp:
            lo = q + 1
        else:
            hi = q - 1
    return best


def jpeg_at_bpp(u8, target_bpp):
    """
    JPEG terbaik di bpp target: dicoba subsampling 4:2:0 dan 4:4:4, masing-masing dicari
    quality-nya. Dari kandidat yang bpp-nya masih dalam toleransi 5% dari target, dipakai
    yang PSNR-nya paling tinggi; kalau tidak ada yang masuk toleransi, dipakai yang bpp-nya
    paling dekat. Alasan: 4:2:0 bawaan sangat merugikan JPEG di bpp tinggi (kodim23
    ±3,9 bpp: 38,4 dB vs 42,4 dB dengan 4:4:4), padahal GS menyimpan warna penuh.

    INPUT:
        u8         - (h, w, 3) uint8
        target_bpp - bpp yang mau disamai
    OUTPUT:
        recon      - citra hasil decode
        bpp        - bpp aktual
        setting    - string 'q<quality>/<subsampling>', mis. 'q92/444'
    """
    ref = u8.astype(np.float32) / 255.0
    kandidat = []
    for ss in SUBSAMPLING:
        recon, b, q = _jpeg_cari_quality(u8, target_bpp, ss)
        mse = float(np.mean((recon - ref) ** 2))
        kandidat.append((recon, b, f"q{q}/{ss}", -10 * np.log10(max(mse, 1e-12))))
    masuk = [k for k in kandidat if abs(k[1] - target_bpp) <= TOLERANSI_BPP * target_bpp]
    pilih = max(masuk, key=lambda k: k[3]) if masuk else min(
        kandidat, key=lambda k: abs(k[1] - target_bpp))
    return pilih[0], pilih[1], pilih[2]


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
