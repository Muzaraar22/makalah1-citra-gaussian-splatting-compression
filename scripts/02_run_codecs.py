"""
Jalankan JPEG dan JPEG2000 pada bpp yang SAMA dengan setiap hasil GS
(dibaca dari results/gs_results.csv), plus sapuan bpp tambahan supaya
kurva rate-distortion lebih mulus.

Output:
    results/codecs/<citra>/<kodek>_<bpp target>.png
    results/codec_results.csv

Pakai:
    python scripts/02_run_codecs.py
    python scripts/02_run_codecs.py --sweep 0.25 0.5 1 2 4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from common.codecs import jp2_at_bpp, jpeg_at_bpp  # noqa: E402
from common.io_utils import PROC_DIR, RES_DIR, load_image, save_image, to_uint8  # noqa: E402
from common.metrics import psnr, ssim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", type=float, nargs="*", default=[0.25, 0.5, 1.0, 2.0, 4.0],
                    help="bpp tambahan di luar bpp hasil GS")
    ap.add_argument("--smoke", action="store_true", help="pakai hasil gs_results_smoke.csv")
    args = ap.parse_args()

    gs_csv = RES_DIR / ("gs_results_smoke.csv" if args.smoke else "gs_results.csv")
    if not gs_csv.exists():
        print(f"{gs_csv} belum ada. Jalankan dulu scripts/01_run_gs.py")
        return
    gs = pd.read_csv(gs_csv)

    rows = []
    for name, g in gs.groupby("image"):
        img = load_image(PROC_DIR / f"{name}.png")
        u8 = to_uint8(img)
        # target = bpp tiap hasil GS (ditandai matched) + sapuan
        targets = [(b, True) for b in sorted(g["bpp"].unique())]
        targets += [(b, False) for b in args.sweep
                    if not any(abs(b - t) < 1e-6 for t, _ in targets)]
        for target, matched in targets:
            for codec, fn in (("JPEG", jpeg_at_bpp), ("JPEG2000", jp2_at_bpp)):
                rec, b, setting = fn(u8, target)
                save_image(rec, RES_DIR / "codecs" / name / f"{codec}_{target:.3f}.png")
                rows.append({"image": name, "method": codec, "target_bpp": target,
                             "bpp": b, "setting": setting, "matched_gs": matched,
                             "psnr": psnr(img, rec), "ssim": ssim(img, rec)})
        print(f"{name}: {len(targets)} titik bpp x 2 kodek")

    out = RES_DIR / ("codec_results_smoke.csv" if args.smoke else "codec_results.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSelesai. Ringkasan: {out}")


if __name__ == "__main__":
    main()
