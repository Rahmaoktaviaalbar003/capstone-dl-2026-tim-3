"""Eksperimen Sprint 2 jalur RNN (BiGRU) — NIM 123450124.

Menjalankan tiga ablation dari daftar pembimbing pada seed 1 (tanpa membuka data uji):
1. A0 vs A1: sebelum (geser=0) vs sesudah koreksi label (+2).
2. K0 vs K1: biner (Halo Meja vs semua negatif) vs tiga kelas tegas (Halo Meja / pengecoh / latar).
3. T0 vs T1: sweep ambang probabilitas (0.10..0.90) untuk menekan salah picu pengecoh <= 0.40.

Hasil disimpan ke results/123450124/ablation_sprint2.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as rnn_run  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
OUT = AKAR / "results" / NIM
AMBANG_SWEEP = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sidik = data.sidik_data()
    print(f"data_hash: {sidik}", flush=True)

    print("Memuat dataset primer A0 (geser=0) dan A1 (geser=2) — tanpa uji...", flush=True)
    ds_a0 = data.muat_primer(geser=0, sertakan_uji=False)
    ds_a1 = data.muat_primer(geser=2, sertakan_uji=False)

    # 1. Ablation A0 vs A1 (seed=1, biner, ambang 0.50)
    print("\n=== Ablation 1: Sebelum (A0) vs Sesudah Koreksi Label +2 (A1) [seed=1] ===", flush=True)
    _, _, r_a0, prob_a0, uc_a0 = rnn_run.latih_satu_run(
        seed=1, final=False, geser=0, mode_kelas="biner", ambang=0.50, dataset_preloaded=ds_a0
    )
    _, _, r_a1, prob_a1, uc_a1 = rnn_run.latih_satu_run(
        seed=1, final=False, geser=2, mode_kelas="biner", ambang=0.50, dataset_preloaded=ds_a1
    )

    # 2. Ablation K0 (biner) vs K1 (3 kelas tegas: latar / Halo Meja / pengecoh) [seed=1, A1]
    print("\n=== Ablation 2: Biner (K0) vs Tiga Kelas Tegas (K1) [seed=1, A1] ===", flush=True)
    _, _, r_k1, prob_k1, uc_k1 = rnn_run.latih_satu_run(
        seed=1, final=False, geser=2, mode_kelas="3kelas", ambang=0.50, dataset_preloaded=ds_a1
    )

    # 3. Ablation Sweep Ambang (T0=0.50 vs T1 terbaik dengan salah_picu_pengecoh <= 0.40)
    print("\n=== Ablation 3: Sweep Ambang Keputusan (K0 & K1, seed=1, A1) ===", flush=True)
    sweep_k0 = [rnn_run.ukur_pada_ambang(prob_a1, uc_a1, t) for t in AMBANG_SWEEP]
    sweep_k1 = [rnn_run.ukur_pada_ambang(prob_k1, uc_k1, t) for t in AMBANG_SWEEP]

    def _pilih_t1(rows: list[dict]) -> dict:
        layak = [r for r in rows if r["val_salah_picu_pengecoh"] <= 0.40]
        kandidat = layak if layak else rows
        return max(
            kandidat,
            key=lambda r: (
                r["val_recall"],
                -r["val_salah_picu_pengecoh"],
                -r["val_salah_picu_latar"],
                r["val_macro_f1"],
                -abs(r["ambang"] - 0.50),
            ),
        )

    t1_k0 = _pilih_t1(sweep_k0)
    t1_k1 = _pilih_t1(sweep_k1)

    for label, rows in (("K0 (biner)", sweep_k0), ("K1 (3kelas)", sweep_k1)):
        print(f"  Sweep {label}:", flush=True)
        for r in rows:
            print(
                f"    thr={r['ambang']:.2f} | rec={r['val_recall_jumlah']}/{r['val_recall_total']} "
                f"({r['val_recall']:.2%}) | fp_peng={r['val_salah_picu_pengecoh_jumlah']}/"
                f"{r['val_salah_picu_pengecoh_total']} ({r['val_salah_picu_pengecoh']:.2%}) | "
                f"fp_lat={r['val_salah_picu_latar_jumlah']}/{r['val_salah_picu_latar_total']} | "
                f"acc={r['val_acc']:.4f} f1={r['val_macro_f1']:.4f}",
                flush=True,
            )

    print("\nTerbaik K0 (salah picu <= 0.40):", t1_k0, flush=True)
    print("Terbaik K1 (salah picu <= 0.40):", t1_k1, flush=True)

    # Pilih konfigurasi akhir di antara K0@T1 dan K1@T1 pada validasi seed 1
    kandidat_akhir = [
        {"mode_kelas": "biner", **t1_k0},
        {"mode_kelas": "3kelas", **t1_k1},
    ]
    konfig_terpilih = max(
        kandidat_akhir,
        key=lambda r: (
            r["val_recall"],
            -r["val_salah_picu_pengecoh"],
            -r["val_salah_picu_latar"],
            r["val_macro_f1"],
            -abs(r["ambang"] - 0.50),
        ),
    )
    print("\n>> Konfigurasi akhir terpilih (validasi seed 1):", konfig_terpilih, flush=True)

    keluaran = {
        "data_hash": sidik,
        "seed_ablation": 1,
        "ablation_label": {
            "A0": r_a0,
            "A1": r_a1,
        },
        "ablation_kelas": {
            "K0_ambang_0.5": r_a1,
            "K1_ambang_0.5": r_k1,
            "K0_T1_terbaik": t1_k0,
            "K1_T1_terbaik": t1_k1,
        },
        "ablation_ambang": {
            "K0_sweep": sweep_k0,
            "K1_sweep": sweep_k1,
            "K0_T1": t1_k0,
            "K1_T1": t1_k1,
        },
        "konfigurasi_akhir_terpilih": {
            "geser": 2,
            "mode_kelas": konfig_terpilih["mode_kelas"],
            "ambang": konfig_terpilih["ambang"],
            "metrik_seed1": konfig_terpilih,
        },
    }
    out_path = OUT / "ablation_sprint2.json"
    out_path.write_text(json.dumps(keluaran, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nHasil ablation Sprint 2 disimpan ke {out_path}", flush=True)


if __name__ == "__main__":
    main()
