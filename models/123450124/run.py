"""Jalur RNN -> LSTM/GRU untuk deteksi kata bangun 'Halo Meja' — NIM 123450124 (Sprint 2).

Mengadaptasi protokol M07/M08 (penyetaraan anggaran parameter & gradient clipping)
serta penyempurnaan Sprint 2:
- Koreksi pasangan label-audio +2 (A1 bawaan via src.protokol.data; A0 via --geser 0)
- Skema kelas biner (K0) vs tiga kelas tegas Halo Meja / pengecoh / latar (K1)
- Pemilihan ambang probabilitas berbasis validasi untuk menekan salah picu pengecoh (T0 vs T1)

    python models/123450124/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import copy
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name  # 123450124
JALUR = "rnn"                                # cnn | tl | rnn | trf | ae
FAKTOR_GERBANG = {"rnn": 1, "gru": 3, "lstm": 4}


def seed_everything(seed: int) -> None:
    """Tetapkan seluruh generator acak agar eksperimen deterministik."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parameter_teori(
    jenis: str,
    hidden: int,
    input_dim: int = 64,
    num_classes: int = 2,
    bidirectional: bool = True,
    pooling: str = "mean_max",
    num_layers: int = 1,
    use_input_norm: bool = True,
) -> tuple[int, int, int]:
    """Hitung jumlah parameter analitik (encoder, head, total) ala Modul 08."""
    g = FAKTOR_GERBANG[jenis]
    dirs = 2 if bidirectional else 1
    encoder = 0
    for layer_idx in range(num_layers):
        in_sz = input_dim if layer_idx == 0 else hidden * dirs
        encoder += dirs * g * hidden * (in_sz + hidden + 2)
    feat_dim = (2 if pooling == "mean_max" else 1) * hidden * dirs
    in_norm_params = (2 * input_dim) if use_input_norm else 0
    head = in_norm_params + (2 * feat_dim) + (feat_dim * num_classes + num_classes)
    return encoder, head, encoder + head


def hidden_terdekat(
    jenis: str,
    target_budget: int,
    input_dim: int = 64,
    num_classes: int = 2,
    bidirectional: bool = True,
    pooling: str = "mean_max",
    num_layers: int = 1,
    use_input_norm: bool = True,
    batas: int = 256,
) -> int:
    """Cari hidden size integer terdekat dengan anggaran parameter target."""
    return min(
        range(4, batas + 1),
        key=lambda h: abs(
            parameter_teori(
                jenis,
                h,
                input_dim=input_dim,
                num_classes=num_classes,
                bidirectional=bidirectional,
                pooling=pooling,
                num_layers=num_layers,
                use_input_norm=use_input_norm,
            )[2]
            - target_budget
        ),
    )


def _bangun_model(
    sel: str,
    hidden: int,
    dropout: float,
    bidirectional: bool,
    pooling: str,
    num_layers: int = 1,
    input_dim: int = 64,
    num_classes: int = 2,
):
    import torch
    from torch import nn

    class AudioSequenceClassifier(nn.Module):
        """Pengklasifikasi deret spektrogram Log-Mel berbasis RNN / GRU / LSTM."""

        def __init__(self) -> None:
            super().__init__()
            self.sel = sel
            self.hidden = hidden
            self.bidirectional = bidirectional
            self.pooling = pooling
            self.num_layers = num_layers

            self.input_norm = nn.LayerNorm(input_dim)
            cls_map = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}
            if sel not in cls_map:
                raise ValueError(f"Jenis sel tidak dikenal: {sel}")
            self.encoder = cls_map[sel](
                input_size=input_dim,
                hidden_size=hidden,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            dirs = 2 if bidirectional else 1
            feat_dim = (2 if pooling == "mean_max" else 1) * hidden * dirs
            self.head = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(dropout),
                nn.Linear(feat_dim, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T=100, E=64)
            z = self.input_norm(x)
            out, state = self.encoder(z)  # out: (B, T, H*dirs)
            if self.pooling == "mean_max":
                wakil = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
            elif self.pooling == "mean":
                wakil = out.mean(dim=1)
            elif self.pooling == "last":
                h_n = state[0] if self.sel == "lstm" else state
                if self.bidirectional:
                    wakil = torch.cat([h_n[-2], h_n[-1]], dim=1)
                else:
                    wakil = h_n[-1]
            else:
                raise ValueError(f"Mode pooling tidak dikenal: {self.pooling}")
            return self.head(wakil)

    return AudioSequenceClassifier()


def _siapkan_fitur(
    Xtr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Standarkan per pita mel hanya memakai statistik X_train, lalu transpos ke (N, T, F)."""
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6

    def _norm_dan_transpos(arr: np.ndarray) -> np.ndarray:
        z = (np.asarray(arr, dtype=np.float32) - mu) / sd
        return np.transpose(z, (0, 2, 1)).copy()  # (N, 64, 100) -> (N, 100, 64)

    Xtr_n = _norm_dan_transpos(Xtr)
    Xva_n = _norm_dan_transpos(Xva)
    Xte_n = _norm_dan_transpos(Xte) if Xte is not None else None
    return Xtr_n, Xva_n, Xte_n


def _petakan_target(ucapan: np.ndarray, mode_kelas: str) -> np.ndarray:
    """Petakan label teks ucapan ke kelas biner (K0) atau 3 kelas tegas (K1)."""
    if mode_kelas == "biner":
        return (ucapan == "HALO MEJA").astype(np.int64)
    if mode_kelas == "3kelas":
        # 0 = latar (diam), 1 = HALO MEJA (target), 2 = frasa pengecoh (halo teman / meja makan)
        y = np.zeros(len(ucapan), dtype=np.int64)
        y[ucapan == "HALO MEJA"] = 1
        y[np.isin(ucapan, data.FRASA_PENGECOH)] = 2
        return y
    raise ValueError(f"mode_kelas tidak dikenal: {mode_kelas}")


def _augmentasi_batch(xb, rng: np.random.Generator):
    """SpecAugment ringan + geser waktu kecil + noise Gaussian khusus saat pelatihan."""
    import torch

    b, t_len, f_len = xb.shape
    out = xb.clone()
    for i in range(b):
        shift = int(rng.integers(-8, 9))
        if shift > 0:
            out[i, shift:, :] = xb[i, :-shift, :]
            out[i, :shift, :] = 0.0
        elif shift < 0:
            s = -shift
            out[i, :-s, :] = xb[i, s:, :]
            out[i, -s:, :] = 0.0

        tw = int(rng.integers(0, 13))
        if tw > 0:
            t0 = int(rng.integers(0, max(1, t_len - tw + 1)))
            out[i, t0 : t0 + tw, :] = 0.0

        fw = int(rng.integers(0, 9))
        if fw > 0:
            f0 = int(rng.integers(0, max(1, f_len - fw + 1)))
            out[i, :, f0 : f0 + fw] = 0.0

    noise = torch.randn_like(out) * 0.05
    return out + noise


def _hitung_macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    f1s = []
    for c in (0, 1):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        f1s.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def ukur_pada_ambang(
    prob_val: np.ndarray,
    ucapan_va: np.ndarray,
    ambang: float,
) -> dict:
    """Hitung metrik biner + recall/salah picu pengecoh/latar pada ambang tertentu."""
    y_bin = (ucapan_va == "HALO MEJA").astype(np.int64)
    pred = (prob_val >= ambang).astype(np.int64)
    val_acc = float((pred == y_bin).mean())
    val_f1 = _hitung_macro_f1(y_bin, pred)
    mu = data.metrik_ucapan(ucapan_va, pred)
    return {
        "ambang": round(float(ambang), 4),
        "val_acc": round(val_acc, 6),
        "val_macro_f1": round(val_f1, 6),
        **{k: round(float(v), 6) if isinstance(v, float) else int(v) for k, v in mu.items()},
    }


def latih_satu_run(
    seed: int,
    final: bool = False,
    *,
    geser: int | None = None,
    mode_kelas: str = "biner",
    ambang: float = 0.5,
    sel: str = "gru",
    hidden: int = 64,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1e-3,
    dropout: float = 0.3,
    weight_decay: float = 1e-2,
    clip: float | None = 1.0,
    pooling: str = "mean_max",
    bidirectional: bool = True,
    num_layers: int = 1,
    pakai_aug: bool = True,
    pakai_class_weight: bool = True,
    dataset_preloaded: tuple | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, dict, np.ndarray, np.ndarray]:
    """Latih satu konfigurasi model pada satu seed dan kembalikan prediksi + ringkasan metrik."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(2)
    seed_everything(seed)
    device = torch.device("cpu")

    geser_aktif = data.mode_geser(geser)
    if dataset_preloaded is not None:
        (Xtr_raw, ucapan_tr), (Xva_raw, ucapan_va), (Xte_raw, _) = dataset_preloaded
    else:
        (Xtr_raw, ucapan_tr), (Xva_raw, ucapan_va), (Xte_raw, _) = data.muat_primer(
            geser=geser_aktif, sertakan_uji=final
        )

    Xtr, Xva, Xte = _siapkan_fitur(Xtr_raw, Xva_raw, Xte_raw if final else None)
    num_classes = 3 if mode_kelas == "3kelas" else 2
    ytr_arr = _petakan_target(ucapan_tr, mode_kelas)
    yva_arr = _petakan_target(ucapan_va, mode_kelas)

    ds_tr = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr_arr))
    gen = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    model = _bangun_model(
        sel=sel,
        hidden=hidden,
        dropout=dropout,
        bidirectional=bidirectional,
        pooling=pooling,
        num_layers=num_layers,
        input_dim=Xtr.shape[2],
        num_classes=num_classes,
    ).to(device)

    if pakai_class_weight:
        counts = np.bincount(ytr_arr, minlength=num_classes).astype(np.float32)
        weights = len(ytr_arr) / (float(num_classes) * np.maximum(counts, 1.0))
        w_t = torch.tensor(weights, device=device)
        kriteria = nn.CrossEntropyLoss(weight=w_t)
        kriteria_val = nn.CrossEntropyLoss(weight=w_t)
    else:
        kriteria = nn.CrossEntropyLoss()
        kriteria_val = nn.CrossEntropyLoss()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    aug_rng = np.random.default_rng(seed + 1000)

    Xva_t = torch.from_numpy(Xva).to(device)
    yva_t = torch.from_numpy(yva_arr).to(device)

    best_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    grad_norms: list[float] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            if pakai_aug:
                xb = _augmentasi_batch(xb, aug_rng)
            opt.zero_grad(set_to_none=True)
            loss = kriteria(model(xb), yb)
            loss.backward()
            norma = torch.sqrt(
                sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)
            ).item()
            grad_norms.append(float(norma))
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits_va = model(Xva_t)
            val_loss = kriteria_val(logits_va, yva_t).item()
            pred_va_ep = logits_va.argmax(dim=1).cpu().numpy()
            n_uniq = len(np.unique(pred_va_ep))
            skor_seleksi = val_loss + (0.25 if n_uniq < 2 and ep < epochs // 2 else 0.0)
            if skor_seleksi < best_loss:
                best_loss = skor_seleksi
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())

    durasi = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits_va = model(Xva_t)
        val_loss_final = kriteria_val(logits_va, yva_t).item()
        prob_val = torch.softmax(logits_va, dim=1)[:, 1].cpu().numpy().astype(np.float32)
        pred_val = (prob_val >= ambang).astype(np.int64)
        if final and Xte is not None:
            logits_te = model(torch.from_numpy(Xte).to(device))
            prob_te = torch.softmax(logits_te, dim=1)[:, 1].cpu().numpy()
            pred_test = (prob_te >= ambang).astype(np.int64)
        else:
            pred_test = None

    metrik_va = ukur_pada_ambang(prob_val, ucapan_va, ambang)
    enc_p = sum(p.numel() for p in model.encoder.parameters())
    head_p = sum(p.numel() for p in model.input_norm.parameters()) + sum(
        p.numel() for p in model.head.parameters()
    )
    tot_p = sum(p.numel() for p in model.parameters())

    ringkas = {
        "geser": geser_aktif,
        "mode_kelas": mode_kelas,
        "sel": sel,
        "hidden": hidden,
        "bidirectional": bidirectional,
        "pooling": pooling,
        "num_layers": num_layers,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "lr": lr,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "clip": clip,
        "pakai_aug": pakai_aug,
        "pakai_class_weight": pakai_class_weight,
        "seed": seed,
        "n_train": int(len(Xtr)),
        "n_val": int(len(Xva)),
        "encoder_params": enc_p,
        "head_params": head_p,
        "total_params": tot_p,
        "val_loss": round(float(val_loss_final), 6),
        **metrik_va,
        "grad_norm_mean": round(float(np.mean(grad_norms)), 4),
        "grad_norm_max": round(float(np.max(grad_norms)), 4),
        "durasi_detik": round(float(durasi), 2),
    }
    if verbose:
        print(
            f"[{sel.upper()} H={hidden} geser=+{geser_aktif} kelas={mode_kelas} "
            f"thr={ambang:.2f} seed={seed}] best_ep={best_epoch}/{epochs} "
            f"acc={metrik_va['val_acc']:.4f} f1={metrik_va['val_macro_f1']:.4f} "
            f"rec={metrik_va['val_recall_jumlah']}/{metrik_va['val_recall_total']} "
            f"({metrik_va['val_recall']:.2%}) "
            f"fp_peng={metrik_va['val_salah_picu_pengecoh_jumlah']}/{metrik_va['val_salah_picu_pengecoh_total']} "
            f"({metrik_va['val_salah_picu_pengecoh']:.2%}) "
            f"fp_lat={metrik_va['val_salah_picu_latar_jumlah']}/{metrik_va['val_salah_picu_latar_total']} "
            f"({durasi:.1f}s)",
            flush=True,
        )
    return pred_val, pred_test, ringkas, prob_val, ucapan_va


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Kembalikan (pred_val, pred_test|None) dengan konfigurasi akhir terpilih."""
    pred_val, pred_test, _, _, _ = latih_satu_run(seed=seed, final=final)
    return pred_val, pred_test


def bangun_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--geser", type=int, default=None, choices=[0, 2])
    ap.add_argument("--mode-kelas", default="biner", choices=["biner", "3kelas"])
    ap.add_argument("--ambang", type=float, default=0.5)
    ap.add_argument("--sel", default="gru", choices=["rnn", "gru", "lstm"])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--tanpa-clip", action="store_true")
    ap.add_argument("--pooling", default="mean_max", choices=["mean_max", "mean", "last"])
    ap.add_argument("--unidirectional", action="store_true")
    ap.add_argument("--tanpa-aug", action="store_true")
    ap.add_argument("--tanpa-class-weight", action="store_true")
    return ap


def main() -> None:
    a = bangun_parser().parse_args()
    geser_aktif = data.mode_geser(a.geser)

    t0 = time.time()
    pred_val, pred_test, _, _, _ = latih_satu_run(
        seed=a.seed,
        final=a.final,
        geser=geser_aktif,
        mode_kelas=a.mode_kelas,
        ambang=a.ambang,
        sel=a.sel,
        hidden=a.hidden,
        epochs=a.epochs,
        batch_size=a.batch,
        lr=a.lr,
        dropout=a.dropout,
        weight_decay=a.weight_decay,
        clip=None if a.tanpa_clip else a.clip,
        pooling=a.pooling,
        bidirectional=not a.unidirectional,
        pakai_aug=not a.tanpa_aug,
        pakai_class_weight=not a.tanpa_class_weight,
    )
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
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
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    env = dict(os.environ, HALOMEJA_GESER=str(geser_aktif))
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


if __name__ == "__main__":
    main()
