"""Skrip eksperimen terstruktur untuk NIM 123450124 (jalur RNN -> LSTM/GRU).

Menjalankan:
1. Verifikasi kecocokan parameter analitik vs PyTorch (ala Modul 08).
2. Pencarian hyperparameter (BiGRU + mean_max, 8 kandidat x 3 seed).
3. Ablation 1: BiRNN vs BiGRU vs BiLSTM dengan anggaran parameter setara (<= 1%).
4. Ablation 2: Arah & temporal pooling (Bi+mean_max vs Bi+mean vs Bi+last vs Uni+last).
5. Ablation 3: Regularisasi (tanpa augmentasi, tanpa dropout+WD, tanpa clipping, tanpa class weight).
6. Analisis kesalahan per jenis ucapan & kondisi kipas pada data validasi (tanpa menyentuh data uji).

Hasil disimpan ke models/123450124/hasil_eksperimen.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as model_run  # noqa: E402
from src.protokol import data  # noqa: E402

SEEDS = [1, 2, 3]
OUT_JSON = Path(__file__).resolve().parent / "hasil_eksperimen.json"


def _agregat(runs: list[dict]) -> dict:
    def _ms(key: str) -> tuple[float, float]:
        vals = [float(r[key]) for r in runs]
        return round(float(np.mean(vals)), 6), round(float(np.std(vals, ddof=0)), 6)

    acc_m, acc_s = _ms("val_acc")
    f1_m, f1_s = _ms("val_macro_f1")
    loss_m, loss_s = _ms("val_loss")
    rec_m, rec_s = _ms("val_recall")
    fpr_m, fpr_s = _ms("val_fpr")
    gn_m, _ = _ms("grad_norm_mean")
    gnx_m, _ = _ms("grad_norm_max")
    dur_m, _ = _ms("durasi_detik")

    first = runs[0]
    return {
        "sel": first["sel"],
        "hidden": first["hidden"],
        "bidirectional": first["bidirectional"],
        "pooling": first["pooling"],
        "epochs": first["epochs"],
        "lr": first["lr"],
        "dropout": first["dropout"],
        "weight_decay": first["weight_decay"],
        "clip": first["clip"],
        "pakai_aug": first["pakai_aug"],
        "pakai_class_weight": first["pakai_class_weight"],
        "encoder_params": first["encoder_params"],
        "head_params": first["head_params"],
        "total_params": first["total_params"],
        "val_acc_mean": acc_m,
        "val_acc_std": acc_s,
        "val_macro_f1_mean": f1_m,
        "val_macro_f1_std": f1_s,
        "val_loss_mean": loss_m,
        "val_loss_std": loss_s,
        "val_recall_mean": rec_m,
        "val_recall_std": rec_s,
        "val_fpr_mean": fpr_m,
        "val_fpr_std": fpr_s,
        "grad_norm_mean": round(gn_m, 4),
        "grad_norm_max_mean": round(gnx_m, 4),
        "durasi_mean_s": round(dur_m, 2),
        "runs": runs,
    }


def verifikasi_parameter() -> None:
    """Pastikan rumus parameter_teori sama persis dengan parameter aktual PyTorch."""
    for sel in ("rnn", "gru", "lstm"):
        for bi in (True, False):
            for pool in ("mean_max", "mean", "last"):
                h = 32
                teori = model_run.parameter_teori(sel, h, bidirectional=bi, pooling=pool)
                m = model_run._bangun_model(sel, h, dropout=0.3, bidirectional=bi, pooling=pool)
                enc_p = sum(p.numel() for p in m.encoder.parameters())
                head_p = sum(p.numel() for p in m.input_norm.parameters()) + sum(
                    p.numel() for p in m.head.parameters()
                )
                tot_p = sum(p.numel() for p in m.parameters())
                assert (enc_p, head_p, tot_p) == teori, (
                    f"Selisih {sel} bi={bi} pool={pool}: {(enc_p, head_p, tot_p)} != {teori}"
                )
    print("Verifikasi rumus parameter PyTorch vs teori: COCOK 100%.", flush=True)


def jalankan_grup(nama: str, cfg: dict) -> dict:
    runs = []
    for s in SEEDS:
        _, _, r = model_run.latih_satu_run(seed=s, final=False, verbose=False, **cfg)
        runs.append(r)
    agg = _agregat(runs)
    agg["nama"] = nama
    print(
        f"  {nama:34s} | params={agg['total_params']:>7,} | "
        f"f1={agg['val_macro_f1_mean']:.4f}±{agg['val_macro_f1_std']:.4f} | "
        f"acc={agg['val_acc_mean']:.4f}±{agg['val_acc_std']:.4f} | "
        f"loss={agg['val_loss_mean']:.4f} | {agg['durasi_mean_s']:.2f}s",
        flush=True,
    )
    return agg


def main() -> None:
    verifikasi_parameter()
    if not hasattr(data, "info_split"):
        raise RuntimeError(
            "src.protokol.data.info_split() hanya tersedia saat protokol audio asli WAV aktif."
        )
    split_meta = data.info_split()
    print("Split partisipan:", split_meta["partisipan"], "| ukuran:", split_meta["ukuran"], flush=True)

    # ---- Fase A: Pencarian Hyperparameter (BiGRU + mean_max, 8 kandidat x 3 seed) ----
    print("\n=== Fase A: Pencarian Hyperparameter (BiGRU, 8 kandidat x 3 seed) ===", flush=True)
    kandidat = [
        ("H32_lr1e-3_do0.3_wd1e-2_ep45", dict(sel="gru", hidden=32, lr=1e-3, dropout=0.3, weight_decay=1e-2, epochs=45)),
        ("H48_lr1e-3_do0.3_wd1e-2_ep45", dict(sel="gru", hidden=48, lr=1e-3, dropout=0.3, weight_decay=1e-2, epochs=45)),
        ("H64_lr1e-3_do0.3_wd1e-2_ep45", dict(sel="gru", hidden=64, lr=1e-3, dropout=0.3, weight_decay=1e-2, epochs=45)),
        ("H48_lr5e-4_do0.3_wd1e-2_ep45", dict(sel="gru", hidden=48, lr=5e-4, dropout=0.3, weight_decay=1e-2, epochs=45)),
        ("H48_lr2e-3_do0.3_wd1e-2_ep45", dict(sel="gru", hidden=48, lr=2e-3, dropout=0.3, weight_decay=1e-2, epochs=45)),
        ("H48_lr1e-3_do0.2_wd1e-3_ep45", dict(sel="gru", hidden=48, lr=1e-3, dropout=0.2, weight_decay=1e-3, epochs=45)),
        ("H48_lr1e-3_do0.4_wd1e-2_ep35", dict(sel="gru", hidden=48, lr=1e-3, dropout=0.4, weight_decay=1e-2, epochs=35)),
        ("H48_lr1e-3_do0.3_wd1e-2_ep60", dict(sel="gru", hidden=48, lr=1e-3, dropout=0.3, weight_decay=1e-2, epochs=60)),
    ]
    hasil_tuning = [jalankan_grup(nama, cfg) for nama, cfg in kandidat]
    terbaik = max(
        hasil_tuning,
        key=lambda x: (x["val_macro_f1_mean"], x["val_acc_mean"], -x["val_loss_mean"]),
    )
    print(
        f"\n>> Konfigurasi tuning terbaik: {terbaik['nama']} "
        f"(F1={terbaik['val_macro_f1_mean']:.4f}, Acc={terbaik['val_acc_mean']:.4f})",
        flush=True,
    )

    base_cfg = {
        "sel": "gru",
        "hidden": terbaik["hidden"],
        "lr": terbaik["lr"],
        "dropout": terbaik["dropout"],
        "weight_decay": terbaik["weight_decay"],
        "epochs": terbaik["epochs"],
        "batch_size": 32,
        "clip": 1.0,
        "pooling": "mean_max",
        "bidirectional": True,
        "pakai_aug": True,
        "pakai_class_weight": True,
    }

    # ---- Fase B: Ablation 1 — Penyetaraan Parameter BiRNN vs BiGRU vs BiLSTM ----
    print("\n=== Fase B: Ablation 1 — Penyetaraan Parameter BiRNN vs BiGRU vs BiLSTM ===", flush=True)
    target_budget = model_run.parameter_teori("gru", base_cfg["hidden"], bidirectional=True, pooling="mean_max")[2]
    h_rnn = model_run.hidden_terdekat("rnn", target_budget, bidirectional=True, pooling="mean_max")
    h_lstm = model_run.hidden_terdekat("lstm", target_budget, bidirectional=True, pooling="mean_max")

    gru_ref = dict(terbaik)
    gru_ref["nama"] = f"Bi-GRU (H={base_cfg['hidden']})"
    gru_ref["selisih_budget_pct"] = 0.0

    rnn_res = jalankan_grup(f"Bi-RNN (H={h_rnn})", {**base_cfg, "sel": "rnn", "hidden": h_rnn})
    rnn_res["selisih_budget_pct"] = round(100.0 * (rnn_res["total_params"] - target_budget) / target_budget, 2)

    lstm_res = jalankan_grup(f"Bi-LSTM (H={h_lstm})", {**base_cfg, "sel": "lstm", "hidden": h_lstm})
    lstm_res["selisih_budget_pct"] = round(100.0 * (lstm_res["total_params"] - target_budget) / target_budget, 2)
    ablation_sel = [rnn_res, gru_ref, lstm_res]

    # ---- Fase C: Ablation 2 — Arah Sekuens & Temporal Pooling ----
    print("\n=== Fase C: Ablation 2 — Arah Sekuens & Temporal Pooling ===", flush=True)
    utama_pool = dict(terbaik)
    utama_pool["nama"] = "BiGRU + mean_max (utama)"
    ablation_pool = [
        utama_pool,
        jalankan_grup("BiGRU + mean", {**base_cfg, "bidirectional": True, "pooling": "mean"}),
        jalankan_grup("BiGRU + last", {**base_cfg, "bidirectional": True, "pooling": "last"}),
        jalankan_grup("UniGRU + last (h_n[-1])", {**base_cfg, "bidirectional": False, "pooling": "last"}),
    ]

    # ---- Fase D: Ablation 3 — Regularisasi, Augmentasi, Class Weight, Gradient Clipping ----
    print("\n=== Fase D: Ablation 3 — Regularisasi, Augmentasi, Class Weight & Clipping ===", flush=True)
    utama_reg = dict(terbaik)
    utama_reg["nama"] = "Konfigurasi Penuh"
    ablation_reg = [
        utama_reg,
        jalankan_grup("Tanpa SpecAugment", {**base_cfg, "pakai_aug": False}),
        jalankan_grup("Tanpa Dropout & Weight Decay", {**base_cfg, "dropout": 0.0, "weight_decay": 0.0}),
        jalankan_grup("Tanpa Gradient Clipping", {**base_cfg, "clip": None}),
        jalankan_grup("Tanpa Class Weight", {**base_cfg, "pakai_class_weight": False}),
    ]

    # ---- Analisis Kesalahan Validasi (Konfigurasi Terbaik, 3 seed) ----
    ucapan_va = split_meta["val_ucapan"]
    kipas_va = split_meta["val_kipas"]
    y_va = split_meta["val_y"]
    analisis_error = []
    for s in SEEDS:
        p_va, _, r = model_run.latih_satu_run(seed=s, final=False, verbose=False, **base_cfg)
        salah_per_ucapan = {}
        for uc in sorted(set(ucapan_va.tolist())):
            m = ucapan_va == uc
            salah_per_ucapan[uc] = {
                "n": int(m.sum()),
                "salah": int((p_va[m] != y_va[m]).sum()),
            }
        salah_per_kipas = {}
        for kp in (0, 255):
            m = kipas_va == kp
            salah_per_kipas[str(kp)] = {
                "n": int(m.sum()),
                "acc": round(float((p_va[m] == y_va[m]).mean()), 4),
                "salah": int((p_va[m] != y_va[m]).sum()),
            }
        analisis_error.append(
            {
                "seed": s,
                "tp": r["tp"],
                "fp": r["fp"],
                "fn": r["fn"],
                "tn": r["tn"],
                "per_ucapan": salah_per_ucapan,
                "per_kipas": salah_per_kipas,
            }
        )

    keluaran = {
        "split_info": {
            "partisipan": split_meta["partisipan"],
            "ukuran": split_meta["ukuran"],
            "positif": split_meta["positif"],
        },
        "konfig_terbaik": base_cfg,
        "target_budget_params": target_budget,
        "tuning": hasil_tuning,
        "ablation_sel": ablation_sel,
        "ablation_pool": ablation_pool,
        "ablation_reg": ablation_reg,
        "analisis_error": analisis_error,
    }
    OUT_JSON.write_text(json.dumps(keluaran, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSemua hasil eksperimen disimpan ke {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
