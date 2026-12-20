"""
Visualisasi detail untuk satu citra (bahan gambar di Bab Hasil & Analisis):
    1_perbandingan.png - asli, GS, JPEG, JPEG2000 di bpp sama + zoom + error map
    2_gaussian.png     - sebaran & bentuk Gaussian (elips 2 sigma) di atas citra asli
    3_spektrum.png     - spektrum error (FFT) + profil energi yang hilang per frekuensi
    4_konvergensi.png  - PSNR vs iterasi untuk semua N yang sudah di-fit

Pakai:
    python scripts/04_visualize.py --image kodak_kodim23 --n 1000
    python scripts/04_visualize.py --image kodak_kodim23 --n 1000 --crop 100 60 64
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import EllipseCollection  # noqa: E402

from common.io_utils import PROC_DIR, RES_DIR, load_image  # noqa: E402
from common.karakteristik import hitung_fitur, klasifikasi  # noqa: E402
from common.metrics import error_map, error_spectrum, psnr, radial_loss_profile, ssim  # noqa: E402


def auto_crop(img, size):
    """
    Pilih patch dengan gradien paling besar (area paling susah dikompres).

    INPUT:
        img  - (h, w, 3) float
        size - sisi patch
    OUTPUT:
        (x, y) - pojok kiri atas patch
    """
    g = img.mean(axis=2)
    mag = np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1, :]
    best, pos = -1, (0, 0)
    step = max(1, size // 4)
    for y in range(0, mag.shape[0] - size, step):
        for x in range(0, mag.shape[1] - size, step):
            s = mag[y:y + size, x:x + size].sum()
            if s > best:
                best, pos = s, (x, y)
    return pos


def gaussian_ellipses(params):
    """
    Ubah parameter Cholesky jadi elips 2 sigma.

    INPUT:
        params - (N, 8) [x, y, l1, l2, l3, r, g, b]
    OUTPUT:
        xy, widths, heights, angles(derajat), size (sqrt det Sigma)
    """
    l1, l2, l3 = params[:, 2], params[:, 3], params[:, 4]
    a, b, c = l1 ** 2, l1 * l2, l2 ** 2 + l3 ** 2   # Sigma = [[a, b], [b, c]]
    tr, det = a + c, a * c - b ** 2
    disc = np.sqrt(np.maximum((tr / 2) ** 2 - det, 0))
    lam1, lam2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-8)
    ang = np.degrees(0.5 * np.arctan2(2 * b, a - c))
    return (params[:, :2], 4 * np.sqrt(lam1), 4 * np.sqrt(lam2), ang,
            np.sqrt(np.maximum(det, 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="nama citra (tanpa .png)")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--mode", default="fp16", choices=["fp16", "q8"])
    ap.add_argument("--crop", type=int, nargs=3, metavar=("X", "Y", "SIZE"), default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    suf = "_smoke" if args.smoke else ""

    name = args.image
    ref = load_image(PROC_DIR / f"{name}.png")
    h, w, _ = ref.shape
    gs_dir = RES_DIR / "gs" / name / f"N{args.n}"
    gs_rec = load_image(gs_dir / f"recon_{args.mode}.png")
    params = np.load(gs_dir / "params.npy")

    # cari hasil kodek pada bpp yang sama dengan GS ini
    gs = pd.read_csv(RES_DIR / f"gs_results{suf}.csv")
    target = gs[(gs["image"] == name) & (gs["n"] == args.n) & (gs["mode"] == args.mode)]["bpp"].iloc[0]
    cd_dir = RES_DIR / "codecs" / name
    recs = {"Asli": ref, f"GS-{args.mode}": gs_rec}
    for codec in ["JPEG", "JPEG2000"]:
        recs[codec] = load_image(cd_dir / f"{codec}_{target:.3f}.png")
    cd = pd.read_csv(RES_DIR / f"codec_results{suf}.csv")
    bpps = {f"GS-{args.mode}": target}
    for codec in ["JPEG", "JPEG2000"]:
        c = cd[(cd["image"] == name) & (cd["method"] == codec) & np.isclose(cd["target_bpp"], target)]
        bpps[codec] = c["bpp"].iloc[0]

    tonal, spasial = klasifikasi(hitung_fitur(ref))
    out_dir = RES_DIR / "figures" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cx, cy, cs = args.crop if args.crop else (*auto_crop(ref, 64), 64)

    # 1) perbandingan visual
    names = list(recs)
    errs = {k: error_map(ref, v) for k, v in recs.items() if k != "Asli"}
    vmax = max(e.max() for e in errs.values())
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    for j, k in enumerate(names):
        img = recs[k]
        t = k if k == "Asli" else (f"{k}\n{bpps[k]:.2f} bpp | PSNR {psnr(ref, img):.2f} | "
                                   f"SSIM {ssim(ref, img):.3f}")
        axes[0, j].imshow(img)
        axes[0, j].add_patch(plt.Rectangle((cx, cy), cs, cs, fill=False, ec="yellow", lw=1.5))
        axes[0, j].set_title(t, fontsize=9)
        axes[1, j].imshow(img[cy:cy + cs, cx:cx + cs], interpolation="nearest")
        axes[1, j].set_title("zoom", fontsize=9)
        if k == "Asli":
            axes[2, j].imshow(ref.mean(axis=2), cmap="gray")
            axes[2, j].set_title(f"tonal: {tonal} | spasial: {spasial}", fontsize=9)
        else:
            im = axes[2, j].imshow(errs[k], cmap="inferno", vmin=0, vmax=vmax)
            axes[2, j].set_title("error absolut", fontsize=9)
    fig.colorbar(im, ax=axes[2, :].tolist(), shrink=0.8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"{name}  (N={args.n})")
    fig.savefig(out_dir / "1_perbandingan.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) sebaran & bentuk Gaussian
    xy, wd, ht, ang, size = gaussian_ellipses(params)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(ref)
    axes[0].set_title("Asli")
    axes[1].imshow(ref, alpha=0.35)
    ls = np.log(size)
    warna = plt.cm.viridis((ls - ls.min()) / max(ls.max() - ls.min(), 1e-9))  # kecil=ungu, besar=kuning
    ec = EllipseCollection(wd, ht, ang, units="xy", offsets=xy, offset_transform=axes[1].transData,
                           facecolors="none", edgecolors=warna, linewidths=0.4)
    axes[1].add_collection(ec)
    axes[1].set_xlim(0, w)
    axes[1].set_ylim(h, 0)
    axes[1].set_title(f"{len(params)} Gaussian (elips 2 sigma)")
    axes[2].hist(size, bins=40, color="#1f77b4")
    axes[2].set_xlabel("ukuran Gaussian = sqrt(det Sigma) (piksel^2)")
    axes[2].set_ylabel("jumlah")
    axes[2].set_title("Distribusi ukuran Gaussian")
    for ax in axes[:2]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "2_gaussian.png", dpi=150)
    plt.close(fig)

    # 3) spektrum error
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    axes[0].imshow(ref)
    axes[0].set_title("Asli")
    axes[0].axis("off")
    for j, k in enumerate([n for n in names if n != "Asli"], start=1):
        axes[j].imshow(error_spectrum(ref, recs[k]), cmap="magma")
        axes[j].set_title(f"spektrum error {k}")
        axes[j].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "3_spektrum.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for k in [n for n in names if n != "Asli"]:
        f, r = radial_loss_profile(ref, recs[k])
        ax.plot(f, r, label=k)
    ax.set_yscale("log")
    ax.set_xlabel("frekuensi radial (cycle/piksel)")
    ax.set_ylabel("energi error / energi asli")
    ax.set_title("Frekuensi mana yang hilang")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "3b_profil_frekuensi.png", dpi=150)
    plt.close(fig)

    # 4) konvergensi semua N
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in sorted((RES_DIR / "gs" / name).glob("N*"), key=lambda p: int(p.name[1:])):
        hist = pd.read_csv(d / "history.csv")
        ax.plot(hist["iter"], hist["psnr"], label=d.name.replace("N", "N="))
    ax.set_xlabel("iterasi")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title(f"Konvergensi {name}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "4_konvergensi.png", dpi=150)
    plt.close(fig)

    print(f"Gambar disimpan di {out_dir}")


if __name__ == "__main__":
    main()
