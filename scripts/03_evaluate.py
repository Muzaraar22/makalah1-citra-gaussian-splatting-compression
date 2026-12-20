"""
Gabungkan hasil GS + kodek + karakteristik citra, lalu buat tabel & grafik utama makalah:
    results/tables/matched.csv           - perbandingan per citra pada bpp yang sama (+ selisih PSNR)
    results/tables/ringkasan_tonal.csv   - rata-rata per kategori tonal x metode x bpp
    results/tables/ringkasan_spasial.csv - rata-rata per kategori spasial x metode x bpp
    results/tables/menang_<sumbu>.csv    - per kategori x N: rata-rata tiap metode + siapa yang menang
    results/figures/rd_<sumbu>_<metrik>.png  - kurva rate-distortion per kategori
    results/figures/scatter_delta.png        - selisih PSNR (GS - kodek) vs entropi & gradien
    results/figures/bar_<sumbu>_<mode>.png   - rata-rata PSNR & SSIM GS vs JPEG vs JPEG2000 per kategori
    results/figures/galeri_<sumbu>.png       - 1 citra wakil per kategori: asli | GS | JPEG | JPEG2000
    results/figures/rd_gelap_vs_terang.png   - pasangan LOL: adegan sama, gelap (low_) vs terang (high_)

Karakteristik diambil dari results/karakteristik.csv (MATLAB). Kalau belum ada,
dihitung pakai common/karakteristik.py (hasil disimpan ke karakteristik_py.csv).

Pakai:
    python scripts/03_evaluate.py
    python scripts/03_evaluate.py --galeri-n 500     # galeri pakai hasil N=500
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
from common.karakteristik import muat_karakteristik  # noqa: E402

# palet kategorikal tervalidasi (aman buta warna), urutan tetap: GS biru, JPEG oranye,
# JPEG2000 aqua; GS-q8 kuning + garis putus-putus (pembeda kedua selain warna)
WARNA = {"GS-fp16": "#257de0", "JPEG": "#f47230", "JPEG2000": "#00b894", "GS-q8": "#f2a600"}
TEKS, TEKS2, GRID = "#191919", "#666666", "#e6e6e6"
METHOD_STYLE = {
    "GS-fp16": dict(color=WARNA["GS-fp16"], marker="o", lw=2, ms=6),
    "GS-q8": dict(color=WARNA["GS-q8"], marker="o", lw=2, ms=6, linestyle="--"),
    "JPEG": dict(color=WARNA["JPEG"], marker="s", lw=2, ms=6),
    "JPEG2000": dict(color=WARNA["JPEG2000"], marker="^", lw=2, ms=6),
}
URUTAN = {
    "tonal": ["gelap", "kontras_rendah", "normal", "kontras_tinggi"],
    "spasial": ["sewarna", "sedang", "bervariasi"],
}
PASANGAN = ("low_", "high_")  # citra gelap LOL & pasangan terangnya (adegan sama)


def gaya_sumbu(ax):
    """Grid & sumbu tipis supaya data yang menonjol."""
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEKS2, labelsize=8)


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


def kolom_metode(mode):
    """
    INPUT:
        mode - 'fp16' atau 'q8'
    OUTPUT:
        list (nama metode, kolom psnr, kolom ssim) di tabel matched
    """
    return [(f"GS-{mode}", "psnr", "ssim"),
            ("JPEG", "JPEG_psnr", "JPEG_ssim"),
            ("JPEG2000", "JPEG2000_psnr", "JPEG2000_ssim")]


def tabel_menang(matched, sumbu, mode="fp16"):
    """
    Per kategori x N: rata-rata PSNR/SSIM tiap metode, metode terbaik, dan
    berapa citra yang GS-nya menang dari KEDUA kodek.

    INPUT:
        matched - DataFrame hasil perbandingan matched
        sumbu   - 'tonal' atau 'spasial'
        mode    - mode GS
    OUTPUT:
        tab     - DataFrame ringkasan
    """
    m = matched[(matched["mode"] == mode)].dropna(subset=["JPEG_psnr", "JPEG2000_psnr"])
    rows = []
    for (kat, n), d in m.groupby([sumbu, "n"]):
        row = {sumbu: kat, "n": n, "bpp": d["bpp"].mean(), "n_citra": len(d)}
        for meth, cp, cs in kolom_metode(mode):
            row[f"{meth}_psnr"], row[f"{meth}_ssim"] = d[cp].mean(), d[cs].mean()
        row["terbaik_psnr"] = max(kolom_metode(mode), key=lambda t: row[f"{t[0]}_psnr"])[0]
        row["terbaik_ssim"] = max(kolom_metode(mode), key=lambda t: row[f"{t[0]}_ssim"])[0]
        row["GS_menang_psnr"] = int((d["psnr"] > d[["JPEG_psnr", "JPEG2000_psnr"]].max(axis=1)).sum())
        rows.append(row)
    tab = pd.DataFrame(rows)
    if not tab.empty:
        tab["_u"] = tab[sumbu].map({k: i for i, k in enumerate(URUTAN[sumbu])})
        tab = tab.sort_values(["_u", "n"]).drop(columns="_u")
    return tab


def plot_bar(matched, sumbu, mode, out):
    """
    Bar chart: rata-rata PSNR (atas) & SSIM (bawah) per kategori, GS vs JPEG vs JPEG2000
    di bpp yang sama. Satu kolom subplot per N (= satu tingkat bpp).
    Garis kecil di atas batang = simpangan baku antar citra.

    INPUT:
        matched - DataFrame hasil perbandingan matched
        sumbu   - 'tonal' atau 'spasial'
        mode    - mode GS ('fp16' / 'q8')
        out     - path file gambar
    """
    m = matched[matched["mode"] == mode].dropna(subset=["JPEG_psnr", "JPEG2000_psnr"])
    kats = [k for k in URUTAN[sumbu] if k in set(m[sumbu])]
    ns = sorted(m["n"].unique())
    if not kats or not ns:
        return
    metode = kolom_metode(mode)
    lebar = 0.27
    fig, axes = plt.subplots(2, len(ns), figsize=(max(3.6, 1.25 * len(kats)) * len(ns), 7.2),
                             squeeze=False, sharey="row")
    for j, n in enumerate(ns):
        d = m[m["n"] == n]
        for i, (metrik, fmt) in enumerate([("psnr", "{:.1f}"), ("ssim", "{:.2f}")]):
            ax = axes[i, j]
            x = np.arange(len(kats))
            for k, (meth, cp, cs) in enumerate(metode):
                col = cp if metrik == "psnr" else cs
                g = [d[d[sumbu] == kat][col] for kat in kats]
                val = np.array([v.mean() if len(v) else np.nan for v in g])
                sd = np.array([v.std(ddof=0) if len(v) > 1 else 0 for v in g])
                xs = x + (k - 1) * lebar
                ax.bar(xs, val, lebar, color=WARNA[meth], edgecolor="white", lw=1.5,
                       label=meth if (i == 0 and j == 0) else None)
                ax.errorbar(xs, val, yerr=sd, fmt="none", ecolor="#8c8c8c", lw=0.8, capsize=2)
                for xx, v, s in zip(xs, val, sd):
                    if np.isfinite(v):
                        ax.text(xx, v + s, fmt.format(v), ha="center", va="bottom",
                                fontsize=6.5, color=TEKS)
            n_img = [int((d[sumbu] == kat).sum()) for kat in kats]
            ax.set_xticks(x)
            ax.set_xticklabels([f"{k.replace('_', ' ')}\n(n={c})" for k, c in zip(kats, n_img)],
                               fontsize=8, color=TEKS)
            gaya_sumbu(ax)
            if i == 0:
                ax.set_title(f"N={n}  (≈{d['bpp'].mean():.2f} bpp)", fontsize=10, color=TEKS)
            if j == 0:
                ax.set_ylabel("PSNR (dB)" if metrik == "psnr" else "SSIM", color=TEKS)
        axes[1, j].set_ylim(0, 1.08)
    axes[0, 0].set_ylim(0, axes[0, 0].get_ylim()[1] * 1.06)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.suptitle(f"Rata-rata per kategori {sumbu} pada bpp yang sama (GS-{mode})",
                 y=1.04, color=TEKS)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def pilih_wakil(d, sumbu):
    """
    Citra wakil satu kategori: yang selisih PSNR (GS - JPEG2000)-nya paling dekat
    median kategori. Citra dari data/raw/bebas (ilustrasi orang lain) dihindari kalau
    ada pilihan lain, karena makalah dipublikasikan. Di sumbu spasial citra gelap juga
    dihindari (sama dengan aturan subset), supaya contoh "sewarna" bukan citra gelap.

    INPUT:
        d     - baris matched satu kategori (satu N & mode)
        sumbu - 'tonal' atau 'spasial'
    OUTPUT:
        baris yang terpilih (Series)
    """
    pilihan = d[~d["image"].str.startswith("bebas_")]
    if sumbu == "spasial":
        pilihan = pilihan[pilihan["tonal"] != "gelap"]
    if pilihan.empty:
        pilihan = d
    jarak = (pilihan["dpsnr_vs_JPEG2000"] - d["dpsnr_vs_JPEG2000"].median()).abs()
    return pilihan.loc[jarak.idxmin()]


def plot_galeri(matched, sumbu, n, mode, out):
    """
    Galeri: satu baris per kategori (citra wakil), kolom asli | GS | JPEG | JPEG2000,
    angka bpp / PSNR / SSIM di atas tiap citra. Metode dengan PSNR tertinggi ditandai.

    INPUT:
        matched - DataFrame hasil perbandingan matched
        sumbu   - 'tonal' atau 'spasial'
        n       - jumlah Gaussian yang ditampilkan
        mode    - mode GS
        out     - path file gambar
    """
    m = matched[(matched["mode"] == mode) & (matched["n"] == n)].dropna(
        subset=["JPEG_psnr", "JPEG2000_psnr"])
    kats = [k for k in URUTAN[sumbu] if k in set(m[sumbu])]
    if not kats:
        return
    fig, axes = plt.subplots(len(kats), 4, figsize=(12, 3.35 * len(kats)), squeeze=False)
    for i, kat in enumerate(kats):
        r = pilih_wakil(m[m[sumbu] == kat], sumbu)
        name, gs_bpp = r["image"], r["bpp"]
        panel = [("Asli", load_image(PROC_DIR / f"{name}.png"), None)]
        panel.append((f"GS-{mode}", load_image(RES_DIR / "gs" / name / f"N{n}" / f"recon_{mode}.png"),
                      (gs_bpp, r["psnr"], r["ssim"])))
        for codec in ["JPEG", "JPEG2000"]:
            panel.append((codec, load_image(RES_DIR / "codecs" / name / f"{codec}_{gs_bpp:.3f}.png"),
                          (r[f"{codec}_bpp"], r[f"{codec}_psnr"], r[f"{codec}_ssim"])))
        best = max((p for p in panel if p[2]), key=lambda p: p[2][1])[0]
        for j, (judul, img, angka) in enumerate(panel):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if angka is None:
                ax.set_title(f"Asli — {kat.replace('_', ' ')}\n{name}", fontsize=9, color=TEKS,
                             fontweight="bold")
            else:
                tanda = "  ★ terbaik" if judul == best else ""
                ax.set_title(f"{judul}{tanda}\n{angka[0]:.2f} bpp | PSNR {angka[1]:.2f} | "
                             f"SSIM {angka[2]:.3f}", fontsize=8.5, color=TEKS,
                             fontweight="bold" if tanda else "normal")
    fig.suptitle(f"Contoh per kategori {sumbu} (N={n}, bpp sama untuk tiap baris)",
                 color=TEKS, y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rd_pasangan(allr, matched, metrik, out, mode="fp16"):
    """
    Perbandingan terkontrol gelap vs terang: pasangan LOL (low_<id> & high_<id>,
    adegan sama, beda pencahayaan). Kiri/tengah: kurva RD rata-rata pasangan;
    kanan: selisih GS - kodek di gelap (garis penuh) vs terang (putus-putus).

    INPUT:
        allr    - data gabungan GS + kodek
        matched - DataFrame hasil perbandingan matched
        metrik  - 'psnr' atau 'ssim'
        out     - path file gambar
        mode    - mode GS untuk panel selisih
    """
    imgs = set(matched["image"])
    a, b = PASANGAN
    ids = sorted(x[len(a):] for x in imgs if x.startswith(a) and b + x[len(a):] in imgs)
    if not ids:
        return
    label_y = "PSNR (dB)" if metrik == "psnr" else "SSIM"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, pre, judul in [(axes[0], a, "Gelap (LOL low)"), (axes[1], b, "Terang (LOL high, adegan sama)")]:
        d = allr[allr["image"].isin([pre + i for i in ids])]
        for method, style in METHOD_STYLE.items():
            mm = d[d["method"] == method]
            if mm.empty:
                continue
            g = mm.groupby("target_bpp").agg(bpp=("bpp", "mean"), val=(metrik, "mean"))
            ax.plot(g["bpp"], g["val"], label=method, **style)
        ax.set_xscale("log", base=2)
        ax.set_title(f"{judul} — {len(ids)} pasangan", fontsize=10, color=TEKS)
        ax.set_xlabel("bpp", color=TEKS)
        ax.set_ylabel(label_y, color=TEKS)
        gaya_sumbu(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
    lo = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
    hi = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for ax in axes[:2]:
        ax.set_ylim(lo, hi)
    axes[0].legend(fontsize=8, frameon=False)

    ax = axes[2]
    mm = matched[matched["mode"] == mode]
    for codec in ["JPEG", "JPEG2000"]:
        col = f"d{metrik}_vs_{codec}"
        for pre, ls, ket in [(a, "-", "gelap"), (b, "--", "terang")]:
            d = mm[mm["image"].isin([pre + i for i in ids])].groupby("n").agg(
                bpp=("bpp", "mean"), val=(col, "mean"))
            ax.plot(d["bpp"], d["val"], color=WARNA[codec], ls=ls, marker="o", lw=2, ms=6,
                    label=f"vs {codec} ({ket})")
    ax.axhline(0, color=TEKS2, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("bpp", color=TEKS)
    ax.set_ylabel(f"{label_y} GS-{mode} − kodek", color=TEKS)
    ax.set_title("Selisih (positif = GS lebih baik)", fontsize=10, color=TEKS)
    gaya_sumbu(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle(f"Pengaruh pencahayaan: adegan sama, gelap vs terang ({metrik.upper()})", color=TEKS)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--galeri-n", type=int, default=1000, help="N yang ditampilkan di galeri")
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

    kar = muat_karakteristik(sorted(gs["image"].unique()))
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

    # 4) per kategori: siapa yang menang, bar chart, galeri contoh
    ns = sorted(gs["n"].unique())
    galeri_n = min(ns, key=lambda n: abs(n - args.galeri_n))
    for sumbu in ["tonal", "spasial"]:
        tabel_menang(matched, sumbu).to_csv(tab_dir / f"menang_{sumbu}.csv", index=False)
        for mode in ["fp16", "q8"]:
            plot_bar(matched, sumbu, mode, fig_dir / f"bar_{sumbu}_{mode}.png")
        plot_galeri(matched, sumbu, galeri_n, "fp16", fig_dir / f"galeri_{sumbu}.png")

    # 5) pasangan gelap vs terang (LOL)
    for metrik in ["psnr", "ssim"]:
        plot_rd_pasangan(allr, matched, metrik, fig_dir / f"rd_gelap_vs_terang_{metrik}.png")

    # ringkasan singkat di terminal
    pd.set_option("display.width", 200)
    for sumbu in ["tonal", "spasial"]:
        t = tabel_menang(matched, sumbu)
        if t.empty:
            continue
        print(f"\nPer kategori {sumbu} (PSNR rata-rata, GS-fp16 vs kodek di bpp sama):")
        print(t[[sumbu, "n", "n_citra", "GS-fp16_psnr", "JPEG_psnr", "JPEG2000_psnr",
                 "terbaik_psnr", "GS_menang_psnr"]].round(2).to_string(index=False))
    print(f"\nTabel di {tab_dir}\nGrafik di {fig_dir}")


if __name__ == "__main__":
    main()
