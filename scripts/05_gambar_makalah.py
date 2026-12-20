"""
Gambar & tabel ringkas khusus makalah (dua kolom), dibuat dari hasil 03_evaluate.py.
Output langsung ke makalah/gambar/ dan makalah/ supaya \includegraphics / \input
selalu memakai angka terbaru:
    makalah/gambar/fig_selisih_kategori.png - selisih PSNR GS-fp16 dengan kodek terbaik
                                              per kategori vs bpp (tonal | spasial)
    makalah/gambar/fig_gelap_terang.png     - pasangan LOL: selisih GS - kodek, gelap vs terang
    makalah/gambar/fig_scatter_fitur.png    - selisih per citra vs kecerahan & gradien (+ r)
    makalah/gambar/galeri_spasial.png       - galeri wakil kategori spasial (versi cetak)
    makalah/tabel_kategori.tex              - rata-rata PSNR/SSIM per kategori di satu N

Pakai:
    python scripts/05_gambar_makalah.py
    python scripts/05_gambar_makalah.py --n-tabel 500
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.io_utils import ROOT, RES_DIR  # noqa: E402

MAK = ROOT / "makalah"
GBR = MAK / "gambar"
URUTAN = {
    "tonal": ["gelap", "kontras_rendah", "normal", "kontras_tinggi"],
    "spasial": ["sewarna", "sedang", "bervariasi"],
}
# kategori pakai slot palet 5-8 (slot 1-3 sudah dipakai metode: GS biru, JPEG oranye,
# JPEG2000 aqua) supaya warna tidak bentrok arti antar-gambar; penanda beda = pembeda kedua
WARNA_KAT = ["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PENANDA = ["o", "s", "^", "D"]
WARNA_KODEK = {"JPEG": "#f47230", "JPEG2000": "#00b894"}
TEKS, TEKS2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "axes.formatter.use_locale": False})
FMT_KOMA = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "\u2212"))


def gaya(ax):
    """Grid & sumbu tipis, angka sumbu pakai koma desimal."""
    ax.yaxis.set_major_formatter(FMT_KOMA)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEKS2, labelsize=7)


def muat(mode="fp16"):
    """
    OUTPUT:
        m - matched.csv untuk satu mode GS, plus kolom selisih ke kodek terbaik
    """
    m = pd.read_csv(RES_DIR / "tables" / "matched.csv")
    m = m[m["mode"] == mode].dropna(subset=["JPEG_psnr", "JPEG2000_psnr"]).copy()
    m["kodek_terbaik_psnr"] = m[["JPEG_psnr", "JPEG2000_psnr"]].max(axis=1)
    m["d_terbaik"] = m["psnr"] - m["kodek_terbaik_psnr"]
    return m


def fig_selisih(m, out):
    """
    Dua panel (tonal | spasial): rata-rata selisih PSNR GS dengan kodek terbaik per
    kategori terhadap bpp. Label kategori ditulis langsung di ujung garis.

    INPUT:
        m   - DataFrame dari muat()
        out - path gambar
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
    for ax, sumbu in zip(axes, ["tonal", "spasial"]):
        ujung = []
        for k, kat in enumerate(URUTAN[sumbu]):
            d = m[m[sumbu] == kat].groupby("n").agg(bpp=("bpp", "mean"), val=("d_terbaik", "mean"),
                                                    n_img=("image", "nunique"))
            if d.empty:
                continue
            ax.plot(d["bpp"], d["val"], color=WARNA_KAT[k], marker=PENANDA[k], lw=1.6, ms=4.5)
            ujung.append([d["val"].iloc[-1], d["bpp"].iloc[-1],
                          f"{kat.replace('_', ' ')} ({d['n_img'].max()})"])
        # label langsung di ujung garis, digeser supaya tidak bertumpuk (jarak min 0,8 dB)
        ujung.sort(reverse=True)
        for i in range(1, len(ujung)):
            ujung[i][0] = min(ujung[i][0], ujung[i - 1][0] - 0.8)
        for y, x, teks in ujung:
            ax.text(x * 1.1, y, teks, va="center", fontsize=7, color=TEKS)
        ax.axhline(0, color=TEKS2, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.49, 0.98, 1.95, 3.91])
        ax.set_xticklabels(["0,49", "0,98", "1,95", "3,91"])
        ax.set_xlim(0.4, 9)
        ax.set_xlabel("bpp (GS-fp16: N = 250, 500, 1000, 2000)", color=TEKS)
        ax.set_title(f"Sumbu {sumbu}", color=TEKS)
        gaya(ax)
    axes[0].set_ylabel("PSNR GS $-$ kodek terbaik (dB)", color=TEKS)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_gelap_terang(m, out):
    """
    Pasangan LOL (adegan sama): selisih PSNR GS-fp16 dengan JPEG dan JPEG2000,
    garis penuh = versi gelap, putus-putus = versi terang.

    INPUT:
        m   - DataFrame dari muat()
        out - path gambar
    """
    imgs = set(m["image"])
    ids = sorted(x[4:] for x in imgs if x.startswith("low_") and "high_" + x[4:] in imgs)
    if not ids:
        return 0
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for codec in ["JPEG", "JPEG2000"]:
        for pre, ls, mk, ket in [("low_", "-", "o", "gelap"), ("high_", "--", "s", "terang")]:
            d = m[m["image"].isin([pre + i for i in ids])].groupby("n").agg(
                bpp=("bpp", "mean"), val=(f"dpsnr_vs_{codec}", "mean"))
            ax.plot(d["bpp"], d["val"], color=WARNA_KODEK[codec], ls=ls, marker=mk, lw=1.6, ms=4,
                    label=f"vs {codec}, {ket}")
    ax.axhline(0, color=TEKS2, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.49, 0.98, 1.95, 3.91])
    ax.set_xticklabels(["0,49", "0,98", "1,95", "3,91"])
    ax.set_xlabel("bpp", color=TEKS)
    ax.set_ylabel("PSNR GS $-$ kodek (dB)", color=TEKS)
    gaya(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return len(ids)


def fig_scatter(m, n, out):
    """
    Selisih PSNR GS dengan kodek terbaik per citra terhadap fitur tonal (rata-rata
    intensitas) dan fitur spasial (gradien Sobel), dengan koefisien korelasi Pearson r.

    INPUT:
        m   - DataFrame dari muat()
        n   - jumlah Gaussian yang diplot
        out - path gambar
    OUTPUT:
        dict fitur -> r
    """
    d = m[m["n"] == n]
    fitur = [("rataRata", "Rata-rata intensitas $\\mu$"), ("gradien", "Rata-rata gradien Sobel $G$")]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
    hasil = {}
    for ax, (f, label) in zip(axes, fitur):
        r = np.corrcoef(d[f], d["d_terbaik"])[0, 1]
        hasil[f] = r
        ax.scatter(d[f], d["d_terbaik"], s=11, color="#257de0", edgecolor="white", lw=0.4)
        ax.set_xlabel(label, color=TEKS, fontsize=7)
        ax.xaxis.set_major_formatter(FMT_KOMA)
        ax.set_title(f"$r = {r:.2f}$".replace(".", "{,}"), color=TEKS, fontsize=7.5)
        gaya(ax)
    axes[0].set_ylabel("PSNR GS $-$ kodek\nterbaik (dB)", color=TEKS, fontsize=7)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return hasil


def fig_galeri(n, out, mode="fp16"):
    """
    Galeri versi makalah: satu baris per kategori spasial (citra wakil sama dengan
    galeri di 03), kolom asli | GS | JPEG | JPEG2000, angka PSNR & SSIM di atas tiap
    citra, metode terbaik ditebalkan dan diberi bintang.

    INPUT:
        n    - jumlah Gaussian
        out  - path gambar
        mode - mode GS
    OUTPUT:
        list nama citra yang ditampilkan
    """
    import importlib
    sys.path.insert(0, str(ROOT / "scripts"))
    ev = importlib.import_module("03_evaluate")
    from common.io_utils import PROC_DIR, load_image

    m = pd.read_csv(RES_DIR / "tables" / "matched.csv")
    m = m[(m["mode"] == mode) & (m["n"] == n)].dropna(subset=["JPEG_psnr", "JPEG2000_psnr"])
    kats = [k for k in URUTAN["spasial"] if k in set(m["spasial"])]
    fig, axes = plt.subplots(len(kats), 4, figsize=(7.0, 1.95 * len(kats)), squeeze=False)
    nama = []
    for i, kat in enumerate(kats):
        r = ev.pilih_wakil(m[m["spasial"] == kat], "spasial")
        nama.append(r["image"])
        panel = [("Asli", load_image(PROC_DIR / f"{r['image']}.png"), None)]
        panel.append(("GS", load_image(RES_DIR / "gs" / r["image"] / f"N{n}" / f"recon_{mode}.png"),
                      (r["psnr"], r["ssim"])))
        for codec in ["JPEG", "JPEG2000"]:
            panel.append((codec, load_image(RES_DIR / "codecs" / r["image"] /
                                            f"{codec}_{r['bpp']:.3f}.png"),
                          (r[f"{codec}_psnr"], r[f"{codec}_ssim"])))
        best = max((p for p in panel if p[2]), key=lambda p: p[2][0])[0]
        for j, (judul, img, angka) in enumerate(panel):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if angka is None:
                ax.set_title(f"Asli ({kat})", fontsize=7.5, color=TEKS, fontweight="bold")
            else:
                tebal = judul == best
                bintang = r" $\bigstar$" if tebal else ""  # glyph ★ tidak ada di Times, pakai STIX
                psnr_s = koma(angka[0]).replace("{,}", ",")
                ssim_s = koma(angka[1], 3).replace("{,}", ",")
                ax.set_title(f"{judul}{bintang}: {psnr_s} dB / {ssim_s}", fontsize=7.5, color=TEKS,
                             fontweight="bold" if tebal else "normal")
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return nama


def koma(x, d=2):
    """Angka desimal pakai koma (bahasa Indonesia)."""
    return f"{x:.{d}f}".replace(".", "{,}")


def tabel(m, n, out):
    """
    Tabel LaTeX: per kategori, rata-rata PSNR & SSIM GS-fp16, JPEG, JPEG2000 di N tertentu,
    nilai terbaik per baris ditebalkan.

    INPUT:
        m   - DataFrame dari muat()
        n   - jumlah Gaussian
        out - path .tex
    """
    d = m[m["n"] == n]
    bpp = d["bpp"].mean()
    baris = []
    for sumbu in ["tonal", "spasial"]:
        baris.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{Sumbu {sumbu}}}}}\\")
        for kat in URUTAN[sumbu]:
            e = d[d[sumbu] == kat]
            if e.empty:
                continue
            grup = [(kat.replace("_", " ").capitalize(), e)]
            if sumbu == "spasial" and kat == "sewarna":
                # sewarna dirinci: hasilnya berlawanan antara citra gelap dan terang
                grup += [(r"\quad gelap", e[e["tonal"] == "gelap"]),
                         (r"\quad terang", e[e["tonal"] != "gelap"])]
            for nama, g in grup:
                if g.empty:
                    continue
                ps = [g["psnr"].mean(), g["JPEG_psnr"].mean(), g["JPEG2000_psnr"].mean()]
                ss = [g["ssim"].mean(), g["JPEG_ssim"].mean(), g["JPEG2000_ssim"].mean()]
                sel = [rf"\textbf{{{koma(v)}}}" if v == max(ps) else koma(v) for v in ps]
                sel += [rf"\textbf{{{koma(v, 3)}}}" if v == max(ss) else koma(v, 3) for v in ss]
                baris.append(f"{nama} & {len(g)} & " + " & ".join(sel) + r"\\")
    isi = "\n".join([
        r"\begin{table*}[!t]",
        rf"\caption{{Rata-rata PSNR (dB) dan SSIM per Kategori pada $N={n}$ ($\approx${koma(bpp)} bpp)}}",
        r"\label{tab:hasil}",
        r"\centering",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{PSNR} & \multicolumn{3}{c}{SSIM}\\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
        r"Kategori & $n$ & GS & JPEG & JPEG2000 & GS & JPEG & JPEG2000\\",
        r"\midrule",
        *baris,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    out.write_text(isi + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tabel", type=int, default=1000, help="N yang ditampilkan di tabel")
    args = ap.parse_args()
    GBR.mkdir(parents=True, exist_ok=True)

    m = muat("fp16")
    fig_selisih(m, GBR / "fig_selisih_kategori.png")
    n_pas = fig_gelap_terang(m, GBR / "fig_gelap_terang.png")
    r = fig_scatter(m, args.n_tabel, GBR / "fig_scatter_fitur.png")
    print("korelasi selisih vs fitur (N=%d):" % args.n_tabel, {k: round(v, 2) for k, v in r.items()})
    tabel(m, args.n_tabel, MAK / "tabel_kategori.tex")
    print("galeri:", fig_galeri(args.n_tabel, GBR / "galeri_spasial.png"))

    # ringkasan angka buat ditulis di teks makalah
    pd.set_option("display.width", 200)
    print(f"{m['image'].nunique()} citra, {n_pas} pasangan LOL\n")
    for sumbu in ["tonal", "spasial"]:
        t = m.groupby([sumbu, "n"])["d_terbaik"].agg(["mean", "std", "min", "max"]).round(2)
        print(f"Selisih PSNR GS - kodek terbaik, sumbu {sumbu}:\n{t}\n")
    q8 = pd.read_csv(RES_DIR / "tables" / "matched.csv")
    q8 = q8[q8["mode"] == "q8"].groupby("n")["psnr"].mean().round(2)
    print(f"PSNR rata-rata GS-q8 per N:\n{q8}\n")
    print(f"Gambar & tabel di {GBR} dan {MAK / 'tabel_kategori.tex'}")


if __name__ == "__main__":
    main()
