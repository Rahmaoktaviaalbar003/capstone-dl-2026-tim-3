"""Eksperimen AE Sprint 2: koreksi label +2, hard negatives, dan tiga seed akhir.

Memakai arsip Sprint 1 yang sudah tersimpan. Tidak membaca atau mengevaluasi split uji.
Jalankan dari akar repo: python models/123450099/eksperimen_sprint2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import manifest, split  # noqa: E402
import run as ae_run  # noqa: E402

NIM = Path(__file__).resolve().parent.name
OUT = ROOT / "results" / NIM
DATA_HASH = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())


def _args(seed: int, *flags: str):
    return ae_run.bangun_parser().parse_args(["--seed", str(seed), *flags])


def _jalankan_ablation(label: str, flags: list[str]) -> dict:
    args = _args(1, *flags)
    pred, _, info = ae_run.latih_dan_prediksi(args)
    record = {"varian": label, "seed": 1, "flags": flags, **info}
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def main() -> None:
    ablations = [
        _jalankan_ablation("A0: label/audio tanpa koreksi", ["--geser", "0"]),
        _jalankan_ablation("A1 / K0: label dikoreksi +2, biner", ["--geser", "2"]),
        _jalankan_ablation(
            "K1: +2, loss negatif pengecoh berbobot 2x",
            ["--geser", "2", "--bobot-pengecoh", "2"],
        ),
    ]
    (OUT / "ablation_sprint2.json").write_text(
        json.dumps({"data_hash": DATA_HASH, "ablation": ablations},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    final_runs = []
    for seed in (1, 2, 3):
        args = _args(seed, "--geser", "2")
        pred, _, info = ae_run.latih_dan_prediksi(args)
        OUT.mkdir(parents=True, exist_ok=True)
        pred_path = OUT / "pred_val.npy"
        np.save(pred_path, pred)
        metrics = {
            "metrik": {
                "val_acc": round(info["val_acc"], 6),
                "val_macro_f1": round(info["val_macro_f1"], 6),
                "val_recall": round(info["val_recall"], 6),
                "val_salah_picu_pengecoh": round(info["val_salah_picu_pengecoh"], 6),
            },
            "seed": seed,
            "data_hash": DATA_HASH,
            "perangkat": "cpu laptop",
            "model": "ae",
            "n_val": int(info["n_val"]),
            "n_test": 0,
            "durasi_detik": info["durasi_detik"],
        }
        (OUT / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        final_runs.append({"info": info, **metrics})
        print(json.dumps({"final_seed": seed, **metrics, **info}, ensure_ascii=False), flush=True)

    (OUT / "sprint2_3seed.json").write_text(
        json.dumps({"data_hash": DATA_HASH,
                    "konfigurasi": {"geser": 2, "kelas": "biner", "threshold": 0.5},
                    "runs": final_runs}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
