"""
Gabungkan hasil GS + kodek + karakteristik citra, lalu buat tabel & grafik utama makalah:
    results/tables/matched.csv           - perbandingan per citra pada bpp yang sama (+ selisih PSNR)
    results/tables/ringkasan_tonal.csv   - rata-rata per kategori tonal x metode x bpp
    results/tables/ringkasan_spasial.csv - rata-rata per kategori spasial x metode x bpp
    results/figures/rd_<sumbu>_<metrik>.png  - kurva rate-distortion per kategori
    results/figures/scatter_delta.png        - selisih PSNR (GS - kodek) vs entropi & gradien

Karakteristik diambil dari results/karakteristik.csv (MATLAB). Kalau belum ada,
dihitung pakai common/karakteristik.py (hasil disimpan ke karakteristik_py.csv).

Pakai:
    python scripts/03_evaluate.py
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

from common.io_utils import PROC_DIR, RES_DIR, load_image  # noqa: E402
from common.karakteristik import hitung_fitur, klasifikasi  # noqa: E402

METHOD_STYLE = {
    "GS-fp16": dict(color="#1f77b4", marker="o"),
    "GS-q8": dict(color="#17becf", marker="o", linestyle="--"),
    "JPEG": dict(color="#d62728", marker="s"),
    "JPEG2000": dict(color="#2ca02c", marker="^"),
}
URUTAN = {
    "tonal": ["gelap", "kontras_rendah", "normal", "kontras_tinggi"],
    "spasial": ["sewarna", "sedang", "bervariasi"],
}


def load_karakteristik(images):
    """
    INPUT:
        images - list nama citra yang dipakai
    OUTPUT:
        kar    - DataFrame karakteristik per citra
    """
    mat_csv = RES_DIR / "karakteristik.csv"
    if mat_csv.exists():
        print(f"Karakteristik dari MATLAB: {mat_csv}")
        return pd.read_csv(mat_csv)
    print("karakteristik.csv (MATLAB) belum ada -> hitung pakai Python")
    rows = []
    for name in images:
        f = hitung_fitur(load_image(PROC_DIR / f"{name}.png"))
        tonal, spasial = klasifikasi(f)
        rows.append({"image": name, **f, "tonal": tonal, "spasial": spasial})
    kar = pd.DataFrame(rows)
    kar.to_csv(RES_DIR / "karakteristik_py.csv", index=False)
    return kar


def plot_rd(df, sumbu, metrik, out):
    """
    Kurva rate-distortion: satu subplot per kategori, satu garis per metode.

    INPUT:
        df     - data gabungan (punya kolom sumbu, method, target_bpp, bpp, metrik)
        sumbu  - 'tonal' atau 'spasial'
        metrik - 'psnr' atau 'ssim'
        out    - path file gambar
    """
    kats = [k for k in URUTAN[sumbu] if k in set(df[sumbu])]
    if not kats:
        return
    fig, axes = plt.subplots(1, len(kats), figsize=(4.2 * len(kats), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, kat in zip(axes, kats):
        d = df[df[sumbu] == kat]
        n_img = d["image"].nunique()
        for method, style in METHOD_STYLE.items():
            m = d[d["method"] == method]
            if m.empty:
                continue
            g = m.groupby("target_bpp").agg(bpp=("bpp", "mean"), val=(metrik, "mean"))
            ax.plot(g["bpp"], g["val"], label=method, **style)
        ax.set_xscale("log", base=2)
        ax.set_title(f"{kat.replace('_', ' ')} ({n_img} citra)")
        ax.set_xlabel("bpp")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PSNR (dB)" if metrik == "psnr" else "SSIM")
    axes[0].legend()
    fig.suptitle(f"Rate-distortion per kategori {sumbu} ({metrik.upper()})")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_scatter(matched, out, mode="fp16"):
    """
    Selisih PSNR GS vs kodek terhadap entropi & gradien (analisis kontinu,
    tetap valid walau kategori tidak bersih).

    INPUT:
        matched - DataFrame hasil perbandingan matched
        out     - path file gambar
        mode    - mode GS yang diplot
    """
    m = matched[matched["mode"] == mode]
    if m.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for row, codec in enumerate(["JPEG", "JPEG2000"]):
        col = f"dpsnr_vs_{codec}"
        for c, fitur in enumerate(["entropi", "gradien"]):
            ax = axes[row, c]
            for n, g in m.groupby("n"):
                r = np.corrcoef(g[fitur], g[col])[0, 1] if len(g) > 2 else np.nan
                ax.scatter(g[fitur], g[col], s=18, label=f"N={n} (r={r:.2f})")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xlabel(fitur)
            ax.set_ylabel(f"PSNR GS-{mode} - {codec} (dB)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle("Positif = GS lebih baik pada bpp yang sama")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    suf = "_smoke" if args.smoke else ""

    gs_csv, cd_csv = RES_DIR / f"gs_results{suf}.csv", RES_DIR / f"codec_results{suf}.csv"
    if not gs_csv.exists() or not cd_csv.exists():
        print("Butuh gs_results.csv dan codec_results.csv. Jalankan skrip 01 & 02 dulu.")
        return
    gs = pd.read_csv(gs_csv)
    cd = pd.read_csv(cd_csv)
    gs["target_bpp"] = gs["bpp"]
    gs["matched_gs"] = True

    kar = load_karakteristik(sorted(gs["image"].unique()))
    allr = pd.concat([gs, cd], ignore_index=True).merge(
        kar[["image", "entropi", "gradien", "tonal", "spasial"]], on="image", how="left")

    tab_dir, fig_dir = RES_DIR / "tables", RES_DIR / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1) perbandingan matched: tiap hasil GS vs JPEG/JPEG2000 di target bpp yang sama
    rows = []
    for _, r in gs.iterrows():
        row = {k: r[k] for k in ["image", "n", "mode", "bpp", "psnr", "ssim"]}
        for codec in ["JPEG", "JPEG2000"]:
            c = cd[(cd["image"] == r["image"]) & (cd["method"] == codec) &
                   (np.isclose(cd["target_bpp"], r["bpp"]))]
            if c.empty:
                continue
            c = c.iloc[0]
            row[f"{codec}_bpp"], row[f"{codec}_psnr"] = c["bpp"], c["psnr"]
            row[f"{codec}_ssim"] = c["ssim"]
            row[f"dpsnr_vs_{codec}"] = r["psnr"] - c["psnr"]
            row[f"dssim_vs_{codec}"] = r["ssim"] - c["ssim"]
        rows.append(row)
    matched = pd.DataFrame(rows).merge(kar, on="image", how="left")
    matched.to_csv(tab_dir / "matched.csv", index=False)

    # 2) ringkasan per kategori
    for sumbu in ["tonal", "spasial"]:
        ring = (allr.groupby([sumbu, "method", "target_bpp"])
                .agg(n_citra=("image", "nunique"), bpp=("bpp", "mean"),
                     psnr=("psnr", "mean"), psnr_std=("psnr", "std"),
                     ssim=("ssim", "mean"))
                .reset_index())
        ring.to_csv(tab_dir / f"ringkasan_{sumbu}.csv", index=False)
        for metrik in ["psnr", "ssim"]:
            plot_rd(allr, sumbu, metrik, fig_dir / f"rd_{sumbu}_{metrik}.png")

    # 3) scatter analisis kontinu
    plot_scatter(matched, fig_dir / "scatter_delta.png")

    # ringkasan singkat di terminal
    print("\nRata-rata selisih PSNR GS-fp16 vs JPEG (positif = GS menang):")
    m = matched[matched["mode"] == "fp16"]
    if "dpsnr_vs_JPEG" in m:
        for sumbu in ["tonal", "spasial"]:
            print(m.groupby([sumbu, "n"])["dpsnr_vs_JPEG"].mean().unstack().round(2), "\n")
    print(f"Tabel di {tab_dir}\nGrafik di {fig_dir}")


if __name__ == "__main__":
    main()
