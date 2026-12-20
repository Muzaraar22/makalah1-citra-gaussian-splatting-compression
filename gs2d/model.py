"""
Representasi citra pakai N Gaussian 2D (ala GaussianImage, ECCV 2024).
Tiap Gaussian punya 8 parameter fisik:
    x, y        - posisi pusat (piksel)
    l1, l2, l3  - faktor Cholesky kovarians, L = [[l1, 0], [l2, l3]], Sigma = L L^T
    r, g, b     - warna berbobot (opacity sudah dilebur ke warna)
Render = penjumlahan semua Gaussian (tanpa sorting kedalaman):
    C(p) = sum_i c_i * exp(-0.5 * ||L_i^{-1} (p - mu_i)||^2)
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

N_PARAM = 8  # jumlah parameter per Gaussian


def _render_chunk(xy, chol, col, px, py):
    """
    Render sebagian Gaussian ke semua piksel.

    INPUT:
        xy   - (n, 2) posisi pusat (piksel)
        chol - (n, 3) l1, l2, l3
        col  - (n, 3) warna berbobot
        px   - (P,) koordinat x tiap piksel
        py   - (P,) koordinat y tiap piksel
    OUTPUT:
        out  - (P, 3) kontribusi warna chunk ini
    """
    dx = px[None, :] - xy[:, 0:1]          # (n, P)
    dy = py[None, :] - xy[:, 1:2]
    l1, l2, l3 = chol[:, 0:1], chol[:, 1:2], chol[:, 2:3]
    # z = L^{-1} d, jadi d^T Sigma^{-1} d = |z|^2 (lebih stabil daripada invers langsung)
    z1 = dx / l1
    z2 = (dy - l2 * z1) / l3
    g = torch.exp(-0.5 * (z1 * z1 + z2 * z2))  # (n, P)
    return g.transpose(0, 1) @ col              # (P, 3)


def render(params, h, w, chunk=256, use_ckpt=False):
    """
    Render citra dari parameter fisik.

    INPUT:
        params   - (N, 8) tensor [x, y, l1, l2, l3, r, g, b]
        h, w     - ukuran citra output
        chunk    - jumlah Gaussian per potongan (hemat memori GPU)
        use_ckpt - pakai gradient checkpointing (true waktu training)
    OUTPUT:
        img      - (h, w, 3) tensor, BELUM di-clamp ke [0, 1]
    """
    dev = params.device
    ys, xs = torch.meshgrid(torch.arange(h, device=dev, dtype=params.dtype) + 0.5,
                            torch.arange(w, device=dev, dtype=params.dtype) + 0.5,
                            indexing="ij")
    px, py = xs.reshape(-1), ys.reshape(-1)
    out = torch.zeros(h * w, 3, device=dev, dtype=params.dtype)
    for s in range(0, params.shape[0], chunk):
        p = params[s:s + chunk]
        args = (p[:, 0:2], p[:, 2:5], p[:, 5:8], px, py)
        if use_ckpt:
            out = out + checkpoint(_render_chunk, *args, use_reentrant=False)
        else:
            out = out + _render_chunk(*args)
    return out.view(h, w, 3)


class GaussianImage2D(nn.Module):
    """
    Model yang di-optimasi. Parameter disimpan dalam bentuk "mentah" supaya
    batasannya aman (posisi tetap di dalam citra, skala selalu positif).

    INPUT (konstruktor):
        n        - jumlah Gaussian
        target   - (h, w, 3) tensor citra target [0, 1], buat inisialisasi warna
        min_std  - batas bawah skala (piksel), cegah Gaussian jadi terlalu kecil
        seed     - seed random biar eksperimen bisa diulang
    """

    def __init__(self, n, target, min_std=0.3, seed=0):
        super().__init__()
        h, w, _ = target.shape
        self.h, self.w, self.n, self.min_std = h, w, n, min_std
        dev = target.device
        gen = torch.Generator(device="cpu").manual_seed(seed)

        # posisi random uniform (inisialisasi random sesuai rencana makalah)
        u = torch.rand(n, 2, generator=gen) * 2 - 1
        self._xy = nn.Parameter(torch.atanh(u.clamp(-0.999, 0.999)).to(dev))

        # skala awal ~ jarak antar Gaussian kalau disebar merata
        spacing = math.sqrt(h * w / n)
        self.std0 = 0.6 * spacing
        chol = torch.zeros(n, 3)
        chol[:, 0] = math.log(self.std0)  # log l1
        chol[:, 1] = 0.0                  # l2 / std0
        chol[:, 2] = math.log(self.std0)  # log l3
        self._chol = nn.Parameter(chol.to(dev))

        # warna awal = warna citra di posisi Gaussian, dibagi rata-rata tumpukan
        with torch.no_grad():
            xy = self._pos()
            ix = xy[:, 0].long().clamp(0, w - 1)
            iy = xy[:, 1].long().clamp(0, h - 1)
            col = target[iy, ix, :].clone()
            ones = torch.cat([xy, self._scale(), torch.ones(n, 3, device=dev)], dim=1)
            coverage = render(ones, h, w)[..., 0].mean().clamp(min=1e-6)
            col = col / coverage
        self._col = nn.Parameter(col)

    def _pos(self):
        wh = torch.tensor([self.w, self.h], device=self._xy.device, dtype=self._xy.dtype)
        return (torch.tanh(self._xy) + 1) * 0.5 * wh

    def _scale(self):
        l1 = torch.exp(self._chol[:, 0:1]).clamp(min=self.min_std)
        l2 = self._chol[:, 1:2] * self.std0
        l3 = torch.exp(self._chol[:, 2:3]).clamp(min=self.min_std)
        return torch.cat([l1, l2, l3], dim=1)

    def physical(self):
        """
        OUTPUT:
            params - (N, 8) [x, y, l1, l2, l3, r, g, b] dalam satuan fisik
        """
        return torch.cat([self._pos(), self._scale(), self._col], dim=1)

    def forward(self):
        return render(self.physical(), self.h, self.w, use_ckpt=True)
