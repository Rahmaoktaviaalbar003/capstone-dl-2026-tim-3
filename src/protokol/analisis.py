"""Buat ringkasan metrik validasi yang sudah tersimpan; tidak membuka split uji.

Jalankan setelah ``python run_all.py --seeds 1 2 3`` dengan
``python -m src.protokol.analisis``.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.common import manifest, split

AKAR = Path(__file__).resolve().parents[2]


def main() -> None:
    expected = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    rows = []
    for p in sorted((AKAR / "results").glob("*/metrics.json")):
        hasil = json.loads(p.read_text(encoding="utf-8"))
        if hasil.get("data_hash") != expected:
            raise SystemExit(f"{p.relative_to(AKAR)} memiliki data_hash berbeda dari MANIFEST")
        metrik = hasil.get("metrik", {})
        rows.append((
            p.parent.name,
            hasil.get("model", ""),
            hasil.get("seed", "—"),
            hasil.get("n_val", "—"),
            metrik.get("val_acc"),
            metrik.get("val_macro_f1"),
            metrik.get("val_recall"),
            metrik.get("val_salah_picu_pengecoh"),
        ))

    lines = [
        "# Ringkasan analisis hasil tersimpan", "",
        f"`data_hash`: `{expected}`. Ringkasan ini membaca `metrics.json` yang tersedia; "
        "tidak membaca prediksi atau label split uji.",
        "",
        "| NIM | Model | Seed terakhir | N validasi | Akurasi | Macro-F1 | Recall | Salah picu pengecoh |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nim, model, seed, n_val, acc, f1, recall, fp in rows:
        fmt = lambda value: "—" if value is None else f"{float(value):.4f}"
        lines.append(f"| {nim} | {model} | {seed} | {n_val} | {fmt(acc)} | {fmt(f1)} | {fmt(recall)} | {fmt(fp)} |")
    lines += [
        "",
        "Metrik yang tidak tersedia pada `metrics.json` ditampilkan sebagai `—`. Angka ini adalah "
        "snapshot seed terakhir, bukan rerata tiga seed; gunakan `reports/hasil_komparasi.md` untuk tabel per-seed.",
        "",
    ]
    out = AKAR / "reports" / "analisis-hasil.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"ringkasan hasil: {out.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
