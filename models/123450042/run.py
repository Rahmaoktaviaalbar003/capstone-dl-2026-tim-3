"""CNN Modul 5 untuk klasifikasi label Halo Meja dari audio log-mel.

    python models/<nim>/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import evaluate  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "cnn"
BATCH = 16
EPOCH = 10


def latih_dan_prediksi(seed: int, dataset, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih CNN biner dan kembalikan prediksi sesuai urutan split tim."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr, Xva, _, Xte, _ = dataset
    if Xtr.ndim == 3:  # Protokol primer bersama memuat satu klip per interval.
        Xtr = Xtr[:, None]
        Xva = Xva[:, None]
        Xte = Xte[:, None] if Xte is not None else None
    X = torch.as_tensor(Xtr, dtype=torch.float32)
    # The team loader returns (N, mel, time); Conv2d expects a channel axis.
    if X.ndim == 3:
        X = X.unsqueeze(1)
    elif X.ndim != 4:
        raise ValueError(f"Fitur CNN harus berdimensi 3 atau 4, didapat {tuple(X.shape)}")
    y = np.asarray(ytr)
    if y.shape != (len(X),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Split latih harus memuat label biner 0 dan 1.")

    # Statistik per pita mel dihitung dari split latih.
    mean = X.mean(dim=(0, 1, 3), keepdim=True)
    std = X.std(dim=(0, 1, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
    latih = DataLoader(
        TensorDataset((X - mean) / std, torch.as_tensor(y, dtype=torch.long)),
        batch_size=BATCH,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * (X.shape[-2] // 4) * (X.shape[-1] // 4), 128), nn.ReLU(),
        nn.Linear(128, 2),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bobot = len(y) / (2 * np.bincount(y.astype(np.int64)))
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(bobot, dtype=torch.float32))

    def logits_interval(xb: torch.Tensor) -> torch.Tensor:
        # Label berlaku untuk seluruh interval. Satu cuplikan positif cukup.
        logits = model(xb.flatten(0, 1).unsqueeze(1)).reshape(len(xb), xb.shape[1], 2)
        skor = (logits[..., 1] - logits[..., 0]).amax(dim=1)
        return torch.stack((torch.zeros_like(skor), skor), dim=1)

    for _ in range(EPOCH):
        for xb, yb in latih:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(logits_interval(xb), yb)
            loss.backward()
            opt.step()

    def prediksi(fitur: np.ndarray) -> np.ndarray:
        fitur = torch.as_tensor(fitur, dtype=torch.float32)
        if fitur.ndim == 3:
            fitur = fitur.unsqueeze(1)
        if fitur.shape[1:] != X.shape[1:]:
            raise ValueError("Ukuran fitur evaluasi harus sama dengan fitur latih.")
        return torch.cat([
            logits_interval((xb - mean) / std).argmax(dim=1)
            for xb in fitur.split(BATCH)
        ]).numpy()

    model.eval()
    with torch.inference_mode():
        pred_val = prediksi(Xva)
        pred_test = prediksi(Xte) if final and Xte is not None else None
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    t0 = time.perf_counter()
    dataset = data.muat_arsip(sertakan_uji=a.final)
    sidik = data.sidik_data()
    pred_val, pred_test = latih_dan_prediksi(a.seed, dataset, a.final)
    durasi = time.perf_counter() - t0
    _, _, _, y_val, _, y_test = dataset
    metrik = {f"val_{k}": v for k, v in evaluate.metrik_klasifikasi(y_val, pred_val).items()}
    _, ucapan_val, _ = data.muat_meta_ucapan()
    metrik.update(data.metrik_ucapan(ucapan_val, pred_val))
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val)
    if pred_test is not None:
        np.save(out / "pred_test.npy", pred_test)
        metrik.update({f"test_{k}": v for k, v in evaluate.metrik_klasifikasi(y_test, pred_test).items()})
    elif a.final:
        print("Arsip sesi ini hanya menyediakan split latih dan validasi.")
    hasil = {
        "metrik": {k: round(v, 6) for k, v in metrik.items()},
        "seed": a.seed,
        "data_hash": sidik,
        "geser": data.mode_geser(),
        "perangkat": a.perangkat,
        "model": JALUR,
        "n_val": len(y_val),
        "n_test": len(pred_test) if pred_test is not None else 0,
        "durasi_detik": round(durasi, 1),
    }
    (out / "metrics.json").write_text(json.dumps(hasil, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(hasil["metrik"]), "->", out.relative_to(AKAR) / "metrics.json")


if __name__ == "__main__":
    main()
