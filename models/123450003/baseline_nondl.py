"""Pembanding Non-DL Sprint 2 — Tim 3 (Kata bangun 'Halo Meja').

Melengkapi pembanding starter ``src/common/baseline.py`` (yang tidak diubah) dengan:
1. Ablation fitur (flatten log-mel vs statistik log-mel vs MFCC+delta vs CMVN+MFCC temporal)
2. Ablation bobot kelas (None vs balanced) pada model klasik ringan (LogReg, SVM-RBF, RandomForest)
3. Evaluasi 3 seed (1, 2, 3) pada konfigurasi akhir melalui ``src.common.evaluate --nim baseline --model baseline``

Jalankan dari akar repo:
    python models/123450003/baseline_nondl.py --ablation
    python models/123450003/baseline_nondl.py --seed 1
    python models/123450003/baseline_nondl.py --tiga-seed
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.fft import dct
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as tl_run  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402

HASIL_BASELINE = ROOT / "results" / "baseline"

# Konfigurasi akhir default (diisi/dikunci dari hasil ablation Sprint 2)
DEFAULT_FITUR = "mfcc_delta"
DEFAULT_MODEL = "svm_rbf"
DEFAULT_CLASS_WEIGHT = "balanced"


def ekstrak_fitur(X: np.ndarray, jenis: str) -> np.ndarray:
    """Ekstrak fitur tabular dari spektrogram log-mel (N, 64, 100) atau (N, 1, 64, 100)."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Bentuk X tidak dikenali: {arr.shape}")

    if jenis == "flatten_raw":
        return arr.reshape(len(arr), -1)

    if jenis == "logmel_stats":
        mu = arr.mean(axis=2)
        sd = arr.std(axis=2)
        return np.hstack([mu, sd])

    if jenis == "mfcc_delta":
        # DCT-II sepanjang sumbu mel menghasilkan koefisien MFCC
        mfcc = dct(arr, type=2, axis=1, norm="ortho")[:, :20, :]
        delta = np.gradient(mfcc, axis=2)
        return np.hstack([
            mfcc.mean(axis=2),
            mfcc.std(axis=2),
            delta.mean(axis=2),
            delta.std(axis=2),
        ])

    if jenis == "cmvn_mfcc_temp":
        # CMVN per-sampel untuk meredam bias energi latar kipas, lalu MFCC + 3 segmen temporal
        m = arr.mean(axis=(1, 2), keepdims=True)
        s = arr.std(axis=(1, 2), keepdims=True) + 1e-6
        cmvn = (arr - m) / s
        mfcc = dct(cmvn, type=2, axis=1, norm="ortho")[:, :20, :]
        t_len = mfcc.shape[2]
        t1, t2 = t_len // 3, (2 * t_len) // 3
        return np.hstack([
            mfcc.mean(axis=2),
            mfcc.std(axis=2),
            mfcc[:, :, :t1].mean(axis=2),
            mfcc[:, :, t1:t2].mean(axis=2),
            mfcc[:, :, t2:].mean(axis=2),
        ])

    raise ValueError(f"Jenis fitur tidak dikenal: {jenis}")


def bangun_classifier(nama_model: str, class_weight: str | None, seed: int):
    cw = None if class_weight in (None, "none", "None") else "balanced"
    if nama_model == "logreg":
        return LogisticRegression(
            C=0.1,
            max_iter=2000,
            class_weight=cw,
            random_state=seed,
        )
    if nama_model == "svm_rbf":
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight=cw,
            random_state=seed,
        )
    if nama_model == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            class_weight=cw,
            random_state=seed,
        )
    raise ValueError(f"Model non-DL tidak dikenal: {nama_model}")


def jalankan_satu(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    ucapan_va: np.ndarray,
    jenis_fitur: str,
    nama_model: str,
    class_weight: str | None,
    seed: int,
) -> tuple[dict, np.ndarray]:
    t0 = time.perf_counter()
    F_tr = ekstrak_fitur(X_tr, jenis_fitur)
    F_va = ekstrak_fitur(X_va, jenis_fitur)

    scaler = StandardScaler()
    F_tr_s = scaler.fit_transform(F_tr)
    F_va_s = scaler.transform(F_va)

    clf = bangun_classifier(nama_model, class_weight, seed)
    clf.fit(F_tr_s, y_tr)
    pred_va = clf.predict(F_va_s).astype(np.int64)
    durasi = time.perf_counter() - t0

    m = tl_run.hitung_metrik_detail(y_va, pred_va, detik_per_sampel=1.0, ucapan=ucapan_va)
    ringkasan = {
        "fitur": jenis_fitur,
        "dim_fitur": int(F_tr.shape[1]),
        "model": nama_model,
        "class_weight": class_weight or "none",
        "seed": int(seed),
        "val_acc": round(float(m["acc"]), 6),
        "val_macro_f1": round(float(m["macro_f1"]), 6),
        "val_recall": round(float(m["recall"]), 6),
        "val_fpr": round(float(m["fpr"]), 6),
        "val_salah_picu_pengecoh": round(float(m["salah_picu_pengecoh"]), 6),
        "val_fp_pengecoh": int(m["fp_pengecoh"]),
        "val_n_pengecoh": int(m["n_pengecoh"]),
        "val_salah_picu_latar": round(float(m["salah_picu_latar"]), 6),
        "durasi_detik": round(float(durasi), 4),
    }
    return ringkasan, pred_va


def evaluasi_dan_simpan(pred_val: np.ndarray, seed: int, durasi: float) -> dict:
    HASIL_BASELINE.mkdir(parents=True, exist_ok=True)
    pred_path = HASIL_BASELINE / "pred_val.npy"
    np.save(pred_path, pred_val.astype(np.int64))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.common.evaluate",
            "--nim",
            "baseline",
            "--model",
            "baseline",
            "--seed",
            str(seed),
            "--pred-val",
            str(pred_path),
            "--durasi",
            f"{max(durasi, 0.1):.1f}",
            "--perangkat",
            "cpu laptop",
        ],
        check=True,
        cwd=ROOT,
    )
    return json.loads((HASIL_BASELINE / "metrics.json").read_text("utf-8"))


def jalankan_ablation(seed: int = 1) -> dict:
    X_tr, y_tr, X_va, y_va, _, _ = protokol_data.muat()
    y_tr = np.asarray(y_tr, dtype=np.int64).ravel()
    y_va = np.asarray(y_va, dtype=np.int64).ravel()
    _, ucapan_va, _ = tl_run.muat_meta_ucapan()

    # Referensi starter (src/common/baseline.py) pada seed yang sama
    from src.common import baseline as starter_bl
    t0 = time.perf_counter()
    F_tr_st, F_va_st = starter_bl._standar(starter_bl._rata(X_tr), starter_bl._rata(X_va))
    pred_st = starter_bl.logistik(F_tr_st, y_tr, F_va_st, seed).astype(np.int64)
    dur_st = time.perf_counter() - t0
    m_st = tl_run.hitung_metrik_detail(y_va, pred_st, 1.0, ucapan=ucapan_va)
    ref_starter = {
        "fitur": "starter_flatten_raw",
        "dim_fitur": int(F_tr_st.shape[1]),
        "model": "starter_numpy_logreg",
        "class_weight": "none",
        "seed": seed,
        "val_acc": round(float(m_st["acc"]), 6),
        "val_macro_f1": round(float(m_st["macro_f1"]), 6),
        "val_recall": round(float(m_st["recall"]), 6),
        "val_fpr": round(float(m_st["fpr"]), 6),
        "val_salah_picu_pengecoh": round(float(m_st["salah_picu_pengecoh"]), 6),
        "val_fp_pengecoh": int(m_st["fp_pengecoh"]),
        "val_n_pengecoh": int(m_st["n_pengecoh"]),
        "val_salah_picu_latar": round(float(m_st["salah_picu_latar"]), 6),
        "durasi_detik": round(float(dur_st), 4),
    }

    daftar_fitur = ["flatten_raw", "logmel_stats", "mfcc_delta", "cmvn_mfcc_temp"]
    daftar_model = ["logreg", "svm_rbf", "rf"]
    daftar_cw = ["none", "balanced"]

    hasil_semua = []
    print("=== Ablation Non-DL Sprint 2 (seed=1, N_tr=160, N_val=32) ===", flush=True)
    print(
        f"  [Starter] {ref_starter['model']:20s} | dim={ref_starter['dim_fitur']:4d} | "
        f"acc={ref_starter['val_acc']:.4f} | f1={ref_starter['val_macro_f1']:.4f} | "
        f"rec={ref_starter['val_recall']:.4f} | picu={ref_starter['val_salah_picu_pengecoh']:.4f}",
        flush=True,
    )

    for mdl in daftar_model:
        for feat in daftar_fitur:
            for cw in daftar_cw:
                r, _ = jalankan_satu(X_tr, y_tr, X_va, y_va, ucapan_va, feat, mdl, cw, seed)
                hasil_semua.append(r)
                print(
                    f"  {mdl:8s} | {feat:15s} (d={r['dim_fitur']:4d}) | cw={cw:8s} | "
                    f"acc={r['val_acc']:.4f} | f1={r['val_macro_f1']:.4f} | "
                    f"rec={r['val_recall']:.4f} | picu={r['val_salah_picu_pengecoh']:.4f}",
                    flush=True,
                )

    terbaik = max(
        hasil_semua,
        key=lambda r: (r["val_macro_f1"], r["val_acc"], r["val_recall"], -r["val_salah_picu_pengecoh"]),
    )
    ringkasan = {
        "seed_ablation": seed,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "referensi_starter": ref_starter,
        "semua_eksperimen": hasil_semua,
        "konfigurasi_terbaik": terbaik,
    }
    HASIL_BASELINE.mkdir(parents=True, exist_ok=True)
    out_ab = HASIL_BASELINE / "sprint2_ablation.json"
    out_ab.write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n[Terbaik] {terbaik['model']} + {terbaik['fitur']} (cw={terbaik['class_weight']}) -> "
        f"val_acc={terbaik['val_acc']:.4f}, val_macro_f1={terbaik['val_macro_f1']:.4f}, "
        f"val_recall={terbaik['val_recall']:.4f}",
        flush=True,
    )
    print(f"[Simpan] -> {out_ab}", flush=True)
    return ringkasan


def jalankan_tiga_seed(fitur: str, model: str, class_weight: str, seeds: list[int]) -> dict:
    X_tr, y_tr, X_va, y_va, _, _ = protokol_data.muat()
    y_tr = np.asarray(y_tr, dtype=np.int64).ravel()
    y_va = np.asarray(y_va, dtype=np.int64).ravel()
    _, ucapan_va, _ = tl_run.muat_meta_ucapan()

    per_seed = []
    print(f"\n=== Evaluasi 3 Seed Non-DL ({model} + {fitur}, cw={class_weight}) ===", flush=True)
    for s in seeds:
        r, pred_va = jalankan_satu(X_tr, y_tr, X_va, y_va, ucapan_va, fitur, model, class_weight, s)
        eval_json = evaluasi_dan_simpan(pred_va, seed=s, durasi=r["durasi_detik"])
        assert eval_json["seed"] == s
        assert abs(eval_json["metrik"]["val_acc"] - r["val_acc"]) < 1e-5
        assert abs(eval_json["metrik"]["val_macro_f1"] - r["val_macro_f1"]) < 1e-5
        r["metrics_json_valid"] = True
        r["data_hash"] = eval_json["data_hash"]
        per_seed.append(r)
        print(
            f"  seed={s} | val_acc={r['val_acc']:.4f} | val_macro_f1={r['val_macro_f1']:.4f} | "
            f"val_recall={r['val_recall']:.4f} | picu={r['val_salah_picu_pengecoh']:.4f} | valid={r['metrics_json_valid']}",
            flush=True,
        )

    accs = [r["val_acc"] for r in per_seed]
    f1s = [r["val_macro_f1"] for r in per_seed]
    recs = [r["val_recall"] for r in per_seed]
    picus = [r["val_salah_picu_pengecoh"] for r in per_seed]
    ringkas_3seed = {
        "konfigurasi": {"fitur": fitur, "model": model, "class_weight": class_weight},
        "seeds": seeds,
        "per_seed": per_seed,
        "rata_rata": {
            "val_acc": round(float(np.mean(accs)), 6),
            "val_macro_f1": round(float(np.mean(f1s)), 6),
            "val_recall": round(float(np.mean(recs)), 6),
            "val_salah_picu_pengecoh": round(float(np.mean(picus)), 6),
        },
        "std_populasi": {
            "val_acc": round(float(np.std(accs)), 6),
            "val_macro_f1": round(float(np.std(f1s)), 6),
            "val_recall": round(float(np.std(recs)), 6),
            "val_salah_picu_pengecoh": round(float(np.std(picus)), 6),
        },
    }
    out_3s = HASIL_BASELINE / "sprint2_3seed.json"
    out_3s.write_text(json.dumps(ringkas_3seed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n[Rerata ± SB] acc={ringkas_3seed['rata_rata']['val_acc']:.4f} ± {ringkas_3seed['std_populasi']['val_acc']:.4f} | "
        f"f1={ringkas_3seed['rata_rata']['val_macro_f1']:.4f} ± {ringkas_3seed['std_populasi']['val_macro_f1']:.4f}",
        flush=True,
    )
    print(f"[Simpan] -> {out_3s}", flush=True)
    return ringkas_3seed


def main() -> None:
    ap = argparse.ArgumentParser(description="Pembanding Non-DL Sprint 2 (Ablation + 3 Seed)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fitur", default=DEFAULT_FITUR, choices=["flatten_raw", "logmel_stats", "mfcc_delta", "cmvn_mfcc_temp"])
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=["logreg", "svm_rbf", "rf"])
    ap.add_argument("--class-weight", default=DEFAULT_CLASS_WEIGHT, choices=["none", "balanced"])
    ap.add_argument("--ablation", action="store_true", help="jalankan seluruh ablation fitur & bobot kelas pada seed=1")
    ap.add_argument("--tiga-seed", action="store_true", help="jalankan seed 1, 2, 3 dan tulis metrics.json via evaluate.py")
    args = ap.parse_args()

    if args.ablation:
        jalankan_ablation(seed=args.seed)
    elif args.tiga_seed:
        jalankan_tiga_seed(args.fitur, args.model, args.class_weight, [1, 2, 3])
    else:
        X_tr, y_tr, X_va, y_va, _, _ = protokol_data.muat()
        y_tr = np.asarray(y_tr, dtype=np.int64).ravel()
        y_va = np.asarray(y_va, dtype=np.int64).ravel()
        _, ucapan_va, _ = tl_run.muat_meta_ucapan()
        r, pred_va = jalankan_satu(X_tr, y_tr, X_va, y_va, ucapan_va, args.fitur, args.model, args.class_weight, args.seed)
        evaluasi_dan_simpan(pred_va, seed=args.seed, durasi=r["durasi_detik"])


if __name__ == "__main__":
    main()
