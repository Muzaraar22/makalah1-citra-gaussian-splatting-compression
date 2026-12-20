"""
Metrik kualitas dan analisis error.
"""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(ref, img):
    """
    INPUT:
        ref, img - (h, w, 3) float [0, 1]
    OUTPUT:
        psnr     - dB
    """
    return float(peak_signal_noise_ratio(ref, np.clip(img, 0, 1), data_range=1.0))


def ssim(ref, img):
    """
    INPUT:
        ref, img - (h, w, 3) float [0, 1]
    OUTPUT:
        ssim     - 0..1
    """
    return float(structural_similarity(ref, np.clip(img, 0, 1), data_range=1.0,
                                       channel_axis=2))


def to_gray(img):
    """ luminansi BT.601, sama seperti rgb2gray di MATLAB """
    return img[..., 0] * 0.2989 + img[..., 1] * 0.5870 + img[..., 2] * 0.1140


def error_map(ref, img):
    """
    INPUT:
        ref, img - (h, w, 3) float [0, 1]
    OUTPUT:
        err      - (h, w) error absolut rata-rata kanal
    """
    return np.abs(ref - np.clip(img, 0, 1)).mean(axis=2)


def error_spectrum(ref, img):
    """
    Spektrum magnitudo (log) dari error grayscale, sudah di-fftshift.

    INPUT:
        ref, img - (h, w, 3) float [0, 1]
    OUTPUT:
        spec     - (h, w) log(1 + |F(error)|)
    """
    e = to_gray(ref) - to_gray(np.clip(img, 0, 1))
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(e))))


def radial_loss_profile(ref, img, n_bins=32):
    """
    Seberapa besar energi yang hilang per frekuensi radial:
    |F(error)|^2 / |F(ref)|^2, dirata-rata per cincin frekuensi.
    Nilai dekat 0 = frekuensi itu terjaga, dekat/lebih dari 1 = hilang/rusak.

    INPUT:
        ref, img - (h, w, 3) float [0, 1]
        n_bins   - jumlah cincin frekuensi
    OUTPUT:
        freqs    - (n_bins,) frekuensi ternormalisasi 0..0.5 (cycle/piksel)
        ratio    - (n_bins,) rasio energi error / energi asli
    """
    g_ref = to_gray(ref)
    e = g_ref - to_gray(np.clip(img, 0, 1))
    E = np.abs(np.fft.fftshift(np.fft.fft2(e))) ** 2
    R = np.abs(np.fft.fftshift(np.fft.fft2(g_ref - g_ref.mean()))) ** 2
    h, w = e.shape
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.linspace(0, 0.5, n_bins + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, n_bins - 1)
    mask = r <= 0.5
    e_sum = np.bincount(idx[mask], weights=E[mask], minlength=n_bins)
    r_sum = np.bincount(idx[mask], weights=R[mask], minlength=n_bins)
    freqs = 0.5 * (edges[:-1] + edges[1:])
    return freqs, e_sum / np.maximum(r_sum, 1e-12)
