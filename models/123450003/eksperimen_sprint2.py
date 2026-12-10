"""Suite eksperimen & ablation Sprint 2 — Jalur TL (NIM 123450003).

Menjalankan 4 ablation pada seed=1 dengan checkpoint bertahap (tahan restart):
1. (Utama) Sebelum vs sesudah koreksi label (+2 per partisipan): A0 vs A1
2. (Utama) Kelas biner vs pengecoh tegas (3 kelas): K0 vs K1
3. Sweep ambang keputusan: T0 (0.5 / argmax) vs T1 (target salah picu pengecoh <= 0.40)
4. Kepala saja / fine-tune hemat vs Sprint 1: L0 (partial 10 ep) vs L1a (frozen) vs L1b (partial 5 ep)
+ Pengukuran ukuran berkas ONNX (KB) dan latensi inferensi CPU (ms).

Jalankan dari akar repo:
    python models/123450003/eksperimen_sprint2.py [--tahap 1|2|3|all]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import tarfile
import wave
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as tl_run  # noqa: E402
from src.common import split  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402

SEED_ABLATION = 1
TARGET_PENGECOH = 0.40
THRESHOLDS_SWEEP = [0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90]
CKPT_DIR = tl_run.HASIL / "_tmp_sprint2_ckpt"


def _load_ckpt() -> dict:
    p = CKPT_DIR / "state.json"
    if p.exists():
        return json.loads(p.read_text("utf-8"))
    return {}


def _save_ckpt(state: dict) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / "state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def muat_dataset_dengan_geser(geser: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bangun fitur log-mel langsung dari arsip asli dengan pergeseran kondisi `geser` per partisipan.

    geser=0 : label[i] -> audio[i] (32 kondisi/partisipan)
    geser=2 : label[i] -> audio[i+2] dalam blok partisipan yang sama (30 kondisi/partisipan)
    """
    with tarfile.open(protokol_data.SESI_TAR, "r:gz") as ts:
        f_lbl = ts.extractfile("sesi-20261116-150602/label.csv")
        labels = list(csv.DictReader(io.TextIOWrapper(f_lbl, encoding="utf-8")))

    with tarfile.open(protokol_data.WEB_TAR, "r:") as tw:
        m_idx = [m for m in tw.getmembers() if m.name == "audio_index.csv"][-1]
        aidx = list(csv.DictReader(io.TextIOWrapper(tw.extractfile(m_idx), encoding="utf-8")))
        chunks: list[tuple[float, int, np.ndarray]] = []
        for row in aidx:
            with wave.open(tw.extractfile("audio/" + row["berkas"]), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            chunks.append((float(row["t_mulai_host"]), sr, pcm))

    blok_per_p: dict[str, list[dict[str, str]]] = {}
    for row in labels:
        blok_per_p.setdefault(row["partisipan"].strip(), []).append(row)

    mel_fb = protokol_data._buat_filterbank_mel()
    X_list, u_list, p_list = [], [], []
    for p_id, rows_p in blok_per_p.items():
        batas = len(rows_p) - geser if geser > 0 else len(rows_p)
        for i in range(batas):
            row_lbl = rows_p[i]
            row_aud = rows_p[i + geser]
            seg, sr_asal = protokol_data._ambil_potongan(
                chunks, float(row_aud["t_mulai_host"]), float(row_aud["t_selesai_host"])
            )
            audio_16k = protokol_data._resample(seg, sr_asal, protokol_data.SR_TARGET)
            ucapan = row_lbl["ucapan"].strip()
            win_1s = protokol_data._ekstrak_window_1s(audio_16k, is_diam=(ucapan == "(diam)"))
            X_list.append(protokol_data._log_mel_64(win_1s, mel_fb))
            u_list.append(ucapan)
            p_list.append(p_id)

    X = np.stack(X_list).astype(np.float32)
    ucapan_arr = np.asarray(u_list)
    partisipan = np.asarray(p_list)

    unik_peserta = np.sort(np.unique(partisipan))
    urutan = np.random.default_rng(split.SEED_SPLIT).permutation(unik_peserta)
    m_tr = np.isin(partisipan, urutan[:5].tolist())
    m_va = np.isin(partisipan, urutan[5:6].tolist())
    return X[m_tr], ucapan_arr[m_tr], X[m_va], ucapan_arr[m_va]


def sweep_ambang(
    prob_val: np.ndarray,
    y_va_bin: np.ndarray,
    ucapan_va: np.ndarray,
    detik_per_sampel: float = 1.0,
    target_pengecoh: float = TARGET_PENGECOH,
) -> tuple[list[dict], dict]:
    """Lakukan sweep ambang pada prob_val[:, 1] dan pilih T1 terbaik di validasi."""
    kurva = []
    for thr in THRESHOLDS_SWEEP:
        pred_bin = tl_run.prediksi_biner_dari_prob(prob_val, threshold=thr)
        m = tl_run.hitung_metrik_detail(y_va_bin, pred_bin, detik_per_sampel, ucapan=ucapan_va)
        kurva.append({
            "threshold": round(thr, 2),
            "val_recall": round(m["recall"], 4),
            "val_salah_picu_pengecoh": round(m["salah_picu_pengecoh"], 4),
            "val_fp_pengecoh": int(m["fp_pengecoh"]),
            "val_n_pengecoh": int(m["n_pengecoh"]),
            "val_salah_picu_latar": round(m["salah_picu_latar"], 4),
            "val_fpr": round(m["fpr"], 4),
            "val_acc": round(m["acc"], 4),
            "val_macro_f1": round(m["macro_f1"], 4),
            "val_fah": round(m["fah"], 2),
        })

    memenuhi = [r for r in kurva if r["val_salah_picu_pengecoh"] <= target_pengecoh]
    kandidat = memenuhi if memenuhi else kurva
    terbaik = max(
        kandidat,
        key=lambda r: (
            r["val_recall"],
            r["val_macro_f1"],
            -r["val_salah_picu_pengecoh"],
            r["val_acc"],
        ),
    )
    return kurva, terbaik


def _eval_ambang(
    prob_val: np.ndarray,
    y_va_bin: np.ndarray,
    ucapan_va: np.ndarray,
    threshold: float | None,
) -> dict[str, float]:
    pred_bin = tl_run.prediksi_biner_dari_prob(prob_val, threshold=threshold)
    m = tl_run.hitung_metrik_detail(y_va_bin, pred_bin, 1.0, ucapan=ucapan_va)
    return {
        "threshold": "argmax" if threshold is None else round(float(threshold), 2),
        "val_recall": round(m["recall"], 4),
        "val_salah_picu_pengecoh": round(m["salah_picu_pengecoh"], 4),
        "val_fp_pengecoh": int(m["fp_pengecoh"]),
        "val_n_pengecoh": int(m["n_pengecoh"]),
        "val_salah_picu_latar": round(m["salah_picu_latar"], 4),
        "val_acc": round(m["acc"], 4),
        "val_macro_f1": round(m["macro_f1"], 4),
        "val_fah": round(m["fah"], 2),
    }


def jalankan_tahap_1(state: dict, bobot, mean, std, sisi: int, perangkat: torch.device) -> None:
    print("\n=== Ablation 1 (Utama): Sebelum vs Sesudah Koreksi Protokol (+2 & Peristiwa Ucapan) ===", flush=True)
    ab1 = state.setdefault("ablation_1", {})
    X_tr0, _, X_va0, _, u_tr0, u_va0 = protokol_data.muat_sebelum_koreksi()
    X_tr1, _, X_va1, _, _, _ = tl_run.muat()
    u_tr1, u_va1, _ = tl_run.muat_meta_ucapan()
    datasets = [
        ("A0-sebelum-koreksi", X_tr0, u_tr0, X_va0, u_va0),
        ("A1-sesudah-koreksi", X_tr1, u_tr1, X_va1, u_va1),
    ]
    for label_a, X_tr_g, u_tr_g, X_va_g, u_va_g in datasets:
        if label_a in ab1:
            r = ab1[label_a]
            print(f"  [ckpt] {label_a:18s} | recall={r['val_recall']:.4f} | picu_pengecoh={r['val_salah_picu_pengecoh']:.4f}", flush=True)
            continue
        y_tr_g = tl_run.petakan_label_kelas(u_tr_g, "biner")
        y_va_g = tl_run.petakan_label_kelas(u_va_g, "biner")
        X_tr_gt = tl_run.siapkan_x_3kanal(X_tr_g, mean, std, sisi)
        X_va_gt = tl_run.siapkan_x_3kanal(X_va_g, mean, std, sisi)
        _, _, ring, _, _ = tl_run.latih_satu_run(
            seed=SEED_ABLATION,
            strategi="partial",
            bobot=bobot,
            pralatih=True,
            X_tr_t=X_tr_gt,
            y_tr=y_tr_g,
            X_va_t=X_va_gt,
            y_va=y_va_g,
            epoch=10,
            batch=16,
            lr=0.01,
            optimizer_name="sgd",
            weight_decay=1e-4,
            dropout=0.3,
            augmentasi="tanpa",
            patience=6,
            perangkat=perangkat,
            detik_per_sampel=1.0,
            num_classes=2,
            threshold=None,
            ucapan_va=u_va_g,
            label_run=label_a,
            verbose=True,
        )
        ring["n_train"] = len(y_tr_g)
        ring["n_val"] = len(y_va_g)
        ab1[label_a] = ring
        _save_ckpt(state)
        print(
            f"  {label_a:18s} | n_tr={len(y_tr_g)} n_val={len(y_va_g)} | "
            f"recall={ring['val_recall']:.4f} | picu_pengecoh={ring['val_salah_picu_pengecoh']:.4f} "
            f"({ring['val_fp_pengecoh']}/{ring['val_n_pengecoh']}) | "
            f"f1={ring['val_macro_f1']:.4f} | acc={ring['val_acc']:.4f} | {ring['runtime_s']:.1f}s",
            flush=True,
        )


def _muat_protokol_tensor(mean, std, sisi: int):
    X_tr, y_tr_bin, X_va, y_va_bin, _, _ = tl_run.muat()
    y_tr_bin = np.asarray(y_tr_bin, dtype=np.int64).ravel()
    y_va_bin = np.asarray(y_va_bin, dtype=np.int64).ravel()
    u_tr, u_va, _ = tl_run.muat_meta_ucapan()
    assert np.array_equal((u_tr == "HALO MEJA").astype(np.int64), y_tr_bin)
    assert np.array_equal((u_va == "HALO MEJA").astype(np.int64), y_va_bin)
    X_tr_t = tl_run.siapkan_x_3kanal(X_tr, mean, std, sisi)
    X_va_t = tl_run.siapkan_x_3kanal(X_va, mean, std, sisi)
    return X_tr_t, u_tr, y_tr_bin, X_va_t, u_va, y_va_bin


def jalankan_tahap_2(state: dict, bobot, mean, std, sisi: int, perangkat: torch.device) -> None:
    print("\n=== Ablation 2 (Utama) & 3: K0 (Biner) vs K1 (3-Kelas) + Sweep Ambang ===", flush=True)
    X_tr_t, u_tr, _, X_va_t, u_va, y_va_bin = _muat_protokol_tensor(mean, std, sisi)
    ab2 = state.setdefault("ablation_2", {})
    kurva_k = state.setdefault("kurva_k", {})
    t1_k = state.setdefault("t1_k", {})

    for label_k, mode_kelas, n_cls in [("K0-biner", "biner", 2), ("K1-tiga-kelas", "tiga_kelas", 3)]:
        if label_k in ab2:
            t1_b = t1_k[label_k]
            print(f"  [ckpt] {label_k:15s} | T1(thr={t1_b['threshold']}): rec={t1_b['val_recall']:.4f} picu={t1_b['val_salah_picu_pengecoh']:.4f}", flush=True)
            continue
        y_tr_k = tl_run.petakan_label_kelas(u_tr, mode_kelas)
        y_va_k = tl_run.petakan_label_kelas(u_va, mode_kelas)
        _, _, ring_k, _, prob_k = tl_run.latih_satu_run(
            seed=SEED_ABLATION,
            strategi="partial",
            bobot=bobot,
            pralatih=True,
            X_tr_t=X_tr_t,
            y_tr=y_tr_k,
            X_va_t=X_va_t,
            y_va=y_va_k,
            epoch=10,
            batch=16,
            lr=0.01,
            optimizer_name="sgd",
            weight_decay=1e-4,
            dropout=0.3,
            augmentasi="tanpa",
            patience=6,
            perangkat=perangkat,
            detik_per_sampel=1.0,
            num_classes=n_cls,
            threshold=None,
            ucapan_va=u_va,
            label_run=label_k,
            verbose=True,
        )
        m_thr05 = _eval_ambang(prob_k, y_va_bin, u_va, threshold=0.50)
        kurva, t1_best = sweep_ambang(prob_k, y_va_bin, u_va)
        ab2[label_k] = {
            "run": ring_k,
            "pada_argmax": _eval_ambang(prob_k, y_va_bin, u_va, threshold=None),
            "pada_thr_0.5": m_thr05,
            "pada_T1_terbaik": t1_best,
        }
        kurva_k[label_k] = kurva
        t1_k[label_k] = t1_best
        _save_ckpt(state)
        print(
            f"  {label_k:15s} | argmax: rec={ab2[label_k]['pada_argmax']['val_recall']:.4f} "
            f"picu={ab2[label_k]['pada_argmax']['val_salah_picu_pengecoh']:.4f} | "
            f"T1(thr={t1_best['threshold']}): rec={t1_best['val_recall']:.4f} "
            f"picu={t1_best['val_salah_picu_pengecoh']:.4f} f1={t1_best['val_macro_f1']:.4f}",
            flush=True,
        )


def jalankan_tahap_3(state: dict, bobot, mean, std, sisi: int, perangkat: torch.device) -> None:
    ab2 = list(state["ablation_2"].values())

    def _skor_k(e: dict) -> tuple:
        t1 = e["pada_T1_terbaik"]
        ok = 1 if t1["val_salah_picu_pengecoh"] <= TARGET_PENGECOH else 0
        return (ok, t1["val_macro_f1"], t1["val_recall"], -t1["val_salah_picu_pengecoh"])

    best_k_entri = max(ab2, key=_skor_k)
    best_k_label = best_k_entri["run"]["run_id"]
    best_mode_kelas = "tiga_kelas" if best_k_label == "K1-tiga-kelas" else "biner"
    best_n_cls = 3 if best_mode_kelas == "tiga_kelas" else 2
    thr_sel = float(best_k_entri["pada_T1_terbaik"]["threshold"])
    print(f"\n=== Ablation 4: L0 vs L1a (frozen) vs L1b (partial 5 ep) pada {best_k_label} (thr={thr_sel}) ===", flush=True)

    X_tr_t, u_tr, _, X_va_t, u_va, y_va_bin = _muat_protokol_tensor(mean, std, sisi)
    y_tr_sel = tl_run.petakan_label_kelas(u_tr, best_mode_kelas)
    y_va_sel = tl_run.petakan_label_kelas(u_va, best_mode_kelas)

    ab4 = state.setdefault("ablation_4", {})
    kandidat_l = [
        ("L0-partial-10ep", "partial", 10, "sgd", 0.01, 6),
        ("L1a-frozen-sgd-10ep", "frozen", 10, "sgd", 0.01, 6),
        ("L1b-partial-5ep", "partial", 5, "sgd", 0.01, 0),
    ]
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for label_l, strat, ep, opt_n, lr_l, pat in kandidat_l:
        pt_path = CKPT_DIR / f"{label_l}.pt"
        if label_l in ab4 and pt_path.exists():
            r = ab4[label_l]
            print(f"  [ckpt] {label_l:20s} | durasi={r['runtime_s']:.1f}s | rec={r['val_recall']:.4f} picu={r['val_salah_picu_pengecoh']:.4f}", flush=True)
            continue
        net_l, _, ring_l, _, prob_l = tl_run.latih_satu_run(
            seed=SEED_ABLATION,
            strategi=strat,
            bobot=bobot,
            pralatih=True,
            X_tr_t=X_tr_t,
            y_tr=y_tr_sel,
            X_va_t=X_va_t,
            y_va=y_va_sel,
            epoch=ep,
            batch=16,
            lr=lr_l,
            optimizer_name=opt_n,
            weight_decay=1e-4,
            dropout=0.3,
            augmentasi="tanpa",
            patience=pat,
            perangkat=perangkat,
            detik_per_sampel=1.0,
            num_classes=best_n_cls,
            threshold=thr_sel,
            ucapan_va=u_va,
            label_run=label_l,
            verbose=True,
        )
        _, t1_l = sweep_ambang(prob_l, y_va_bin, u_va)
        ring_l["t1_optimal_sendiri"] = t1_l
        torch.save(net_l.state_dict(), pt_path)
        ab4[label_l] = ring_l
        _save_ckpt(state)
        print(
            f"  {label_l:20s} | trainable={ring_l['parameter_terlatih']:>9,} | "
            f"durasi={ring_l['runtime_s']:>5.1f}s | thr={thr_sel}: rec={ring_l['val_recall']:.4f} "
            f"picu={ring_l['val_salah_picu_pengecoh']:.4f} f1={ring_l['val_macro_f1']:.4f} acc={ring_l['val_acc']:.4f}",
            flush=True,
        )

    best_l_ring = max(
        ab4.values(),
        key=lambda r: (
            1 if r["val_salah_picu_pengecoh"] <= TARGET_PENGECOH else 0,
            r["val_macro_f1"],
            r["val_recall"],
            -r["val_salah_picu_pengecoh"],
            -r["runtime_s"],
        ),
    )
    best_l_label = best_l_ring["run_id"]
    net_best, _ = tl_run.bangun_model(bobot, pralatih=False, dropout=0.3, num_classes=best_n_cls)
    net_best.load_state_dict(torch.load(CKPT_DIR / f"{best_l_label}.pt", map_location="cpu", weights_only=True))

    tmp_onnx = tl_run.HASIL / "_tmp_resnet18_tl.onnx"
    onnx_info = tl_run.ukur_onnx(net_best, sisi, tmp_onnx)
    if tmp_onnx.exists():
        tmp_onnx.unlink()
    print(f"\n[ONNX {best_l_label}] {json.dumps(onnx_info, ensure_ascii=False)}", flush=True)

    ringkasan_akhir = {
        "seed": SEED_ABLATION,
        "target_salah_picu_pengecoh": TARGET_PENGECOH,
        "ablation_1_label_shift": [state["ablation_1"]["A0-sebelum-koreksi"], state["ablation_1"]["A1-sesudah-koreksi"]],
        "ablation_2_kelas": [state["ablation_2"]["K0-biner"], state["ablation_2"]["K1-tiga-kelas"]],
        "ablation_3_sweep_ambang": state["kurva_k"],
        "ablation_3_t1_terpilih": state["t1_k"],
        "ablation_4_finetune_hemat": [ab4["L0-partial-10ep"], ab4["L1a-frozen-sgd-10ep"], ab4["L1b-partial-5ep"]],
        "konfigurasi_akhir_terpilih": {
            "label": best_l_label,
            "mode_kelas": best_mode_kelas,
            "strategi": best_l_ring["strategi"],
            "epoch": 5 if "5ep" in best_l_label else 10,
            "patience": int(best_l_ring["patience"]),
            "optimizer": best_l_ring["optimizer"],
            "lr": float(best_l_ring["lr"]),
            "batch": int(best_l_ring["batch"]),
            "threshold": thr_sel,
        },
        "onnx_benchmark": onnx_info,
    }
    out_path = tl_run.HASIL / "sprint2_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ringkasan_akhir, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.rmtree(CKPT_DIR, ignore_errors=True)
    print(f"\n[Simpan] semua hasil ablation Sprint 2 -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tahap", choices=["1", "2", "3", "all"], default="all")
    args = ap.parse_args()

    perangkat = torch.device("cpu")
    bobot, _, mean, std, sisi = tl_run.ambil_transform_pralatih(izinkan_unduh=True)
    state = _load_ckpt()

    if args.tahap in ("1", "all"):
        jalankan_tahap_1(state, bobot, mean, std, sisi, perangkat)
    if args.tahap in ("2", "all"):
        jalankan_tahap_2(state, bobot, mean, std, sisi, perangkat)
    if args.tahap in ("3", "all"):
        jalankan_tahap_3(state, bobot, mean, std, sisi, perangkat)


if __name__ == "__main__":
    main()
