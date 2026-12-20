"""
Optimasi Gaussian ke satu citra (gradient descent, loss MSE).
"""
import math
import time

import torch

from .model import GaussianImage2D


def fit_image(img, n, iters=3000, lr_xy=5e-3, lr_chol=1e-2, lr_col=1e-2,
              device="cuda", seed=0, log_every=50, verbose=True):
    """
    Fit N Gaussian ke satu citra.

    INPUT:
        img       - (h, w, 3) numpy float32 [0, 1]
        n         - jumlah Gaussian
        iters     - jumlah iterasi (tetap, sama untuk semua citra)
        lr_*      - learning rate untuk posisi, skala, warna
        device    - 'cuda' atau 'cpu'
        seed      - seed inisialisasi
        log_every - catat PSNR tiap berapa iterasi
        verbose   - print progres
    OUTPUT:
        params    - (N, 8) tensor parameter fisik (float32, di CPU)
        history   - list dict {iter, loss, psnr, time_s} buat kurva konvergensi
        fit_time  - total waktu fitting (detik)
    """
    target = torch.from_numpy(img).float().to(device)
    model = GaussianImage2D(n, target, seed=seed).to(device)
    opt = torch.optim.Adam([
        {"params": [model._xy], "lr": lr_xy},
        {"params": [model._chol], "lr": lr_chol},
        {"params": [model._col], "lr": lr_col},
    ])
    # cosine decay sampai 10% lr awal
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / iters)))

    history = []
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for it in range(1, iters + 1):
        opt.zero_grad(set_to_none=True)
        out = model()
        loss = torch.mean((out - target) ** 2)
        loss.backward()
        opt.step()
        sched.step()

        if it % log_every == 0 or it == 1 or it == iters:
            with torch.no_grad():
                mse = torch.mean((out.clamp(0, 1) - target) ** 2).item()
            psnr = 10 * math.log10(1.0 / max(mse, 1e-12))
            history.append({"iter": it, "loss": loss.item(), "psnr": psnr,
                            "time_s": time.time() - t0})
            if verbose and (it % (log_every * 10) == 0 or it == iters):
                print(f"    iter {it:5d}/{iters}  PSNR {psnr:6.2f} dB")
    if device == "cuda":
        torch.cuda.synchronize()
    fit_time = time.time() - t0

    with torch.no_grad():
        params = model.physical().detach().float().cpu()
    return params, history, fit_time
