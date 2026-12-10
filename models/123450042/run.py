"""CNN Modul 5 untuk klasifikasi label Halo Meja dari audio log-mel (NIM 123450042).

    python models/123450042/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import evaluate, manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"
BATCH = 16
EPOCH = 15
DEFAULT_THRESHOLD = 0.55


def _siapkan_4d(X: np.ndarray) -> np.ndarray:
    """Pastikan masukan berbentuk (N, C_cuplikan, 64, T) untuk pemrosesan seragam."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 3:
        return arr[:, None, :, :]
    if arr.ndim == 4:
        return arr
    raise ValueError(f"Bentuk X tidak dikenali: {arr.shape}")


def latih_dan_prediksi(
    seed: int,
    dataset,
    final: bool,
    *,
    epochs: int = EPOCH,
    batch_size: int = BATCH,
    lr: float = 1e-3,
    dropout: float = 0.3,
    weight_decay: float = 1e-4,
    pakai_bobot_kelas: bool = True,
    threshold: float = DEFAULT_THRESHOLD,
    ukur_onnx: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict]:
    """Latih CNN 2D biner dan kembalikan (pred_val, pred_test, prob_val, info)."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr, Xva, _, Xte, _ = dataset
    X = torch.as_tensor(_siapkan_4d(Xtr), dtype=torch.float32)
    Xva_4d = torch.as_tensor(_siapkan_4d(Xva), dtype=torch.float32)
    Xte_4d = torch.as_tensor(_siapkan_4d(Xte), dtype=torch.float32) if (final and Xte is not None) else None
    y = np.asarray(ytr, dtype=np.int64).ravel()
    if y.shape != (len(X),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Split latih harus memuat label biner 0 dan 1.")

    # Statistik per pita mel dihitung dari split latih saja.
    mean = X.mean(dim=(0, 1, 3), keepdim=True)
    std = X.std(dim=(0, 1, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
    latih = DataLoader(
        TensorDataset((X - mean) / std, torch.as_tensor(y, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    h_out = X.shape[-2] // 4
    w_out = X.shape[-1] // 4
    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(64 * h_out * w_out, 128),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(128, 2),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if pakai_bobot_kelas:
        bobot = len(y) / (2.0 * np.bincount(y, minlength=2))
        loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(bobot, dtype=torch.float32))
    else:
        loss_fn = nn.CrossEntropyLoss()

    def logits_interval(xb: torch.Tensor) -> torch.Tensor:
        if xb.shape[1] == 1:
            return model(xb)
        logits = model(xb.flatten(0, 1).unsqueeze(1)).reshape(len(xb), xb.shape[1], 2)
        skor = (logits[..., 1] - logits[..., 0]).amax(dim=1)
        return torch.stack((torch.zeros_like(skor), skor), dim=1)

    model.train()
    for _ in range(epochs):
        for xb, yb in latih:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(logits_interval(xb), yb)
            loss.backward()
            opt.step()

    def prediksi_prob(fitur: torch.Tensor) -> np.ndarray:
        if fitur.shape[1:] != X.shape[1:]:
            raise ValueError("Ukuran fitur evaluasi harus sama dengan fitur latih.")
        probs = []
        for xb in fitur.split(batch_size):
            lg = logits_interval((xb - mean) / std)
            probs.append(torch.softmax(lg, dim=1)[:, 1])
        return torch.cat(probs).numpy()

    model.eval()
    with torch.inference_mode():
        prob_val = prediksi_prob(Xva_4d)
        pred_val = (prob_val >= float(threshold)).astype(np.int64)
        if Xte_4d is not None:
            prob_test = prediksi_prob(Xte_4d)
            pred_test = (prob_test >= float(threshold)).astype(np.int64)
        else:
            pred_test = None

    info: dict = {
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "threshold": float(threshold),
    }
    if ukur_onnx:
        tmp_onnx = AKAR / "results" / NIM / "_tmp_cnn.onnx"
        info["onnx"] = data.ukur_onnx_cpu(model, (1, 1, X.shape[-2], X.shape[-1]), tmp_onnx)
        if tmp_onnx.exists():
            tmp_onnx.unlink()
    return pred_val, pred_test, prob_val, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--epochs", type=int, default=EPOCH)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--tanpa-bobot-kelas", action="store_true")
    ap.add_argument("--sebelum-koreksi", action="store_true", help="ablation: pakai protokol Sprint 1 sebelum koreksi")
    ap.add_argument("--ukur-onnx", action="store_true")
    a = ap.parse_args()

    sidik = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    if sidik != manifest.baca()["data_hash"]:
        raise ValueError("Sidik arsip primer berbeda dari data_hash dalam MANIFEST.json.")

    t0 = time.perf_counter()
    if a.sebelum_koreksi:
        Xtr, ytr, Xva, yva, _, ucapan_va = data.muat_sebelum_koreksi()
        dataset = (Xtr, ytr, Xva, yva, None, None)
    else:
        dataset = data.muat_arsip()
        _, ucapan_va, _ = data.muat_meta()

    pred_val, pred_test, _, info = latih_dan_prediksi(
        a.seed,
        dataset,
        a.final,
        epochs=a.epochs,
        batch_size=a.batch,
        lr=a.lr,
        dropout=a.dropout,
        weight_decay=a.weight_decay,
        pakai_bobot_kelas=not a.tanpa_bobot_kelas,
        threshold=a.threshold,
        ukur_onnx=a.ukur_onnx,
    )
    durasi = time.perf_counter() - t0
    _, _, _, y_val, _, _ = dataset
    m_s2 = data.hitung_metrik_sprint2(y_val, pred_val, ucapan=ucapan_va, detik_per_sampel=1.0)
    print(
        f"[CNN-123450042] params={info['n_params']:,} thr={a.threshold:.2f} | "
        f"val_recall={m_s2['recall']:.4f} | salah_picu_pengecoh={m_s2['salah_picu_pengecoh']:.4f} "
        f"({m_s2['fp_pengecoh']}/{m_s2['n_pengecoh']}) | val_acc={m_s2['acc']:.4f} | val_f1={m_s2['macro_f1']:.4f}",
        flush=True,
    )
    if "onnx" in info:
        print(f"[ONNX CNN] {json.dumps(info['onnx'], ensure_ascii=False)}", flush=True)

    if a.sebelum_koreksi:
        return

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val.astype(np.int64))
    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        NIM,
        "--model",
        JALUR,
        "--seed",
        str(a.seed),
        "--pred-val",
        str(out / "pred_val.npy"),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", pred_test.astype(np.int64))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
