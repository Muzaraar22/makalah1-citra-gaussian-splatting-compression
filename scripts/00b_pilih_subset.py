"""
Pilih subset citra: maksimal K citra baru per kategori (tonal & spasial), supaya
run GS tidak terlalu lama. Dipakai oleh `01_run_gs.py --subset`.
Pembatasan jumlah citra ini KETERBATASAN yang harus ditulis di makalah
(kesimpulan per kategori belum kuat secara statistik).

Aturan:
    - tiap kategori di sumbu tonal, lalu di sumbu spasial, diisi sampai >= K citra
      (citra yang sudah terpilih dari sumbu lain ikut dihitung)
    - di sumbu spasial citra GELAP tidak dihitung: tiap kategori spasial harus punya K citra
      terang, supaya efek "polos" tidak tercampur efek "gelap" (citra gelap mudah sewarna)
    - dalam satu kategori dipilih merata menurut entropi (bukan cuma yang paling ekstrem)
    - kalau citra gelap low_<id> terpilih, pasangan terangnya high_<id> (adegan sama,
      dataset LOL) ikut dimasukkan -> perbandingan gelap vs terang yang terkontrol

Output:
    results/subset.csv - image, tonal, spasial, alasan

Pakai:
    python scripts/00b_pilih_subset.py          # K = 5
    python scripts/00b_pilih_subset.py --k 3
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.io_utils import RES_DIR, list_processed  # noqa: E402
from common.karakteristik import muat_karakteristik  # noqa: E402

URUTAN = {
    "tonal": ["gelap", "kontras_rendah", "normal", "kontras_tinggi"],
    "spasial": ["sewarna", "sedang", "bervariasi"],
}
PASANGAN = ("low_", "high_")  # prefix citra gelap & pasangan terangnya


def pilih_merata(kandidat, k):
    """
    Ambil k citra yang tersebar merata menurut entropi.

    INPUT:
        kandidat - DataFrame citra (punya kolom image, entropi)
        k        - jumlah yang diambil
    OUTPUT:
        nama     - list nama citra
    """
    if k <= 0 or kandidat.empty:
        return []
    d = kandidat.sort_values(["entropi", "image"]).reset_index(drop=True)
    if k >= len(d):
        return list(d["image"])
    idx = np.unique(np.round(np.linspace(0, len(d) - 1, k)).astype(int))
    return list(d.loc[idx, "image"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="target citra per kategori")
    args = ap.parse_args()

    names = [p.stem for p in list_processed()]
    kar = muat_karakteristik(names)
    kar = kar[kar["image"].isin(names)]

    alasan = {}
    for sumbu in ["tonal", "spasial"]:
        for kat in URUTAN[sumbu]:
            d = kar[kar[sumbu] == kat]
            if sumbu == "spasial":
                d = d[d["tonal"] != "gelap"]  # efek gelap sudah diwakili sumbu tonal + pasangan LOL
            sudah = d["image"].isin(alasan).sum()
            sisa = d[~d["image"].isin(alasan)]
            for n in pilih_merata(sisa, args.k - sudah):
                alasan[n] = f"{sumbu}={kat}"

    # pasangan gelap/terang LOL
    semua = set(names)
    for n in list(alasan):
        for a, b in (PASANGAN, PASANGAN[::-1]):
            if n.startswith(a):
                pas = b + n[len(a):]
                if pas in semua and pas not in alasan:
                    alasan[pas] = f"pasangan {n}"

    sub = kar[kar["image"].isin(alasan)][["image", "tonal", "spasial"]].copy()
    sub["alasan"] = sub["image"].map(alasan)
    sub = sub.sort_values("image")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    sub.to_csv(RES_DIR / "subset.csv", index=False)

    print(f"{len(sub)} dari {len(names)} citra terpilih -> {RES_DIR / 'subset.csv'}\n")
    print(pd.crosstab(sub["tonal"], sub["spasial"], margins=True, margins_name="total"))
    kurang = [f"{s}={k} ({(sub[s] == k).sum()})" for s in URUTAN for k in URUTAN[s]
              if (sub[s] == k).sum() < 3]
    if kurang:
        print("\nKategori dengan < 3 citra (tambah citra di data/raw):", ", ".join(kurang))


if __name__ == "__main__":
    main()
