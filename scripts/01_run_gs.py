"""
Fit 2D Gaussian Splatting ke setiap citra untuk setiap N, lalu evaluasi
dua mode penyimpanan (fp16 dan q8).

Output per citra & N di results/gs/<citra>/N<n>/:
    params.npy        - parameter fisik float32 (N x 8)
    recon_fp16.png    - rekonstruksi dari parameter fp16
    recon_q8.png      - rekonstruksi dari parameter 8-bit
    history.csv       - kurva konvergensi (PSNR per iterasi)
Ringkasan semua run: results/gs_results.csv (bisa dilanjut kalau terputus).

Pakai:
    python scripts/01_run_gs.py --smoke          # cek cepat: 1 citra, N=100, 200 iterasi
    python scripts/01_run_gs.py                  # semua citra, N = 250 500 1000 2000
    python scripts/01_run_gs.py --subset         # hanya citra di results/subset.csv
    python scripts/01_run_gs.py --n 500 --only kodak_kodim23
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common.io_utils import RES_DIR, list_processed, load_image, save_image  # noqa: E402
from common.metrics import psnr, ssim  # noqa: E402
from gs2d import bpp, fit_image, quantize, render  # noqa: E402

MODES = ["fp16", "q8"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[250, 500, 1000, 2000])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--only", type=str, default=None, help="nama citra (tanpa .png)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tes cepat pipeline")
    ap.add_argument("--redo", action="store_true", help="ulang walau hasil sudah ada")
    ap.add_argument("--subset", action="store_true",
                    help="hanya citra di results/subset.csv (buat dulu pakai 00b_pilih_subset.py)")
    args = ap.parse_args()

    paths = list_processed()
    if args.subset:
        sub_csv = RES_DIR / "subset.csv"
        if not sub_csv.exists():
            print("results/subset.csv belum ada. Jalankan dulu scripts/00b_pilih_subset.py")
            return
        pilih = set(pd.read_csv(sub_csv)["image"])
        paths = [p for p in paths if p.stem in pilih]
    if args.only:
        paths = [p for p in paths if p.stem == args.only]
    if args.smoke:
        paths, args.n, args.iters = paths[:1], [100], 200
    if not paths:
        print("Tidak ada citra. Jalankan dulu scripts/00_prepare_data.py")
        return
    print(f"device={args.device}  citra={len(paths)}  N={args.n}  iters={args.iters}")

    csv_path = RES_DIR / ("gs_results_smoke.csv" if args.smoke else "gs_results.csv")
    done = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    rows = done.to_dict("records")

    for p in paths:
        img = load_image(p)
        h, w, _ = img.shape
        for n in args.n:
            key_done = (not done.empty and not args.redo and
                        ((done["image"] == p.stem) & (done["n"] == n)).any())
            if key_done:
                print(f"[skip] {p.stem} N={n} (sudah ada)")
                continue
            print(f"[fit ] {p.stem} N={n}")
            params, hist, t = fit_image(img, n, iters=args.iters,
                                        device=args.device, seed=args.seed)
            out_dir = RES_DIR / "gs" / p.stem / f"N{n}"
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / "params.npy", params.numpy())
            pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)

            rows = [r for r in rows if not (r["image"] == p.stem and r["n"] == n)]
            for mode in MODES:
                with torch.no_grad():
                    q = quantize(params.to(args.device), mode)
                    rec = render(q, h, w).clamp(0, 1).cpu().numpy()
                save_image(rec, out_dir / f"recon_{mode}.png")
                rows.append({
                    "image": p.stem, "n": n, "mode": mode, "method": f"GS-{mode}",
                    "bpp": bpp(n, h, w, mode), "psnr": psnr(img, rec),
                    "ssim": ssim(img, rec), "fit_time_s": t, "iters": args.iters,
                })
                print(f"       {mode:5s} bpp={rows[-1]['bpp']:.3f}  "
                      f"PSNR={rows[-1]['psnr']:.2f}  SSIM={rows[-1]['ssim']:.4f}")
            RES_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(csv_path, index=False)  # simpan tiap run (aman kalau putus)

    print(f"\nSelesai. Ringkasan: {csv_path}")


if __name__ == "__main__":
    main()
