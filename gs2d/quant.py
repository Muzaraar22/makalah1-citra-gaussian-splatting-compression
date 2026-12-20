"""
Hitung bpp dan kuantisasi parameter Gaussian.
Dua mode penyimpanan yang dibandingkan di makalah:
    fp16 - tiap parameter 16 bit  -> 8 x 16 = 128 bit per Gaussian
    q8   - tiap parameter 8 bit (uniform per kolom, min/max disimpan di header)
           -> 8 x 8 = 64 bit per Gaussian + header 8 x 2 x 32 bit
Catatan: belum pakai entropy coding (beda dengan JPEG/JPEG2000) -> tulis sebagai keterbatasan.
"""
import torch

from .model import N_PARAM

HEADER_BITS_Q8 = N_PARAM * 2 * 32  # min & max float32 per kolom


def bpp(n, h, w, mode):
    """
    INPUT:
        n    - jumlah Gaussian
        h, w - ukuran citra
        mode - 'fp16' atau 'q8'
    OUTPUT:
        bpp  - bits per pixel
    """
    if mode == "fp16":
        bits = n * N_PARAM * 16
    elif mode == "q8":
        bits = n * N_PARAM * 8 + HEADER_BITS_Q8
    else:
        raise ValueError(mode)
    return bits / (h * w)


def quantize(params, mode):
    """
    Simulasi simpan-lalu-baca parameter.

    INPUT:
        params - (N, 8) parameter fisik float32
        mode   - 'fp16' atau 'q8'
    OUTPUT:
        deq    - (N, 8) parameter setelah dikuantisasi lalu dikembalikan ke float32
    """
    if mode == "fp16":
        return params.half().float()
    if mode == "q8":
        lo = params.min(dim=0, keepdim=True).values
        hi = params.max(dim=0, keepdim=True).values
        span = (hi - lo).clamp(min=1e-8)
        q = torch.round((params - lo) / span * 255).clamp(0, 255)  # nilai 0..255 yang disimpan
        return q / 255 * span + lo
    raise ValueError(mode)
