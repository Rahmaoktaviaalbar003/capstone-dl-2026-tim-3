"""Audit data validasi dan penyelarasan label tanpa evaluasi split uji.

Jalankan dari akar repo: ``python -m src.protokol.mutu``.
"""
from __future__ import annotations

from pathlib import Path

from src.common import manifest, split

AKAR = Path(__file__).resolve().parents[2]


def main() -> None:
    """Tulis bukti jumlah pasangan sebelum/sesudah pergeseran label +2."""
    # Import helper eksperimen Sprint 2 tanpa menyalin implementasi pembacaan WAV.
    tl_dir = AKAR / "models" / "123450003"
    import sys

    sys.path.insert(0, str(tl_dir))
    from eksperimen_sprint2 import muat_dataset_dengan_geser

    sidik = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    expected = manifest.baca().get("data_hash")
    if sidik != expected:
        raise SystemExit(f"data_hash tidak cocok: terhitung {sidik}, MANIFEST {expected}")

    rows = []
    for geser in (0, 2):
        Xtr, uc_tr, Xva, uc_va = muat_dataset_dengan_geser(geser)
        rows.append({
            "geser": geser,
            "n_train": len(Xtr),
            "n_val": len(Xva),
            "positif_train": int((uc_tr == "HALO MEJA").sum()),
            "positif_val": int((uc_va == "HALO MEJA").sum()),
            "pengecoh_val": int((uc_va == "halo teman").sum() + (uc_va == "meja makan").sum()),
            "latar_val": int((uc_va == "(diam)").sum()),
        })

    lines = [
        "# Pemeriksaan mutu data Sprint 2", "",
        f"`data_hash`: `{sidik}` (sesuai MANIFEST); `split seed`: `{split.SEED_SPLIT}`.",
        "",
        "Audit ini hanya memeriksa jumlah pasangan label/audio dan komposisi latih/validasi. "
        "Tidak melatih model dan tidak menghitung metrik pada split uji.",
        "",
        "| Geser label | N latih | N validasi | Positif latih | Positif validasi | Pengecoh validasi | Latar validasi |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| +{row['geser']} | {row['n_train']} | {row['n_val']} | {row['positif_train']} | "
            f"{row['positif_val']} | {row['pengecoh_val']} | {row['latar_val']} |"
        )
    lines += [
        "",
        "Pergeseran `+2` dilakukan dalam blok peserta; dua kondisi batas tiap peserta tidak dipasangkan. "
        "Karena itu jumlah validasi turun dari 32 menjadi 30. Ini bukti ukuran data, bukan verifikasi akustik manual.",
        "",
    ]
    out = AKAR / "reports" / "mutu-data.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"audit mutu selesai: {out.relative_to(AKAR)} | data_hash={sidik}")


if __name__ == "__main__":
    main()
