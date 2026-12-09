"""Model Autoencoder (jalur 'ae') — Tim 3, deteksi kata bangun 'Halo Meja'.

Arsitektur:
    2D Convolutional Denoising Autoencoder pada spektrogram Log-mel (64 pita x T frame)
    -> representasi laten z + statistik error rekonstruksi (MSE, MAE)
    -> classifier head terregularisasi untuk klasifikasi biner (1 = HALO MEJA, 0 = bukan).

Pemakaian:
    python models/123450099/run.py --seed 1
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import manifest, split  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "ae"


def atur_seed(seed: int) -> None:
    """Tetapkan seed deterministik untuk Python, NumPy, dan PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def siapkan_x(X: np.ndarray) -> np.ndarray:
    """Konversi masukan ke bentuk (N, 1, n_mels, n_frames) float32."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] % 64 != 0:
            raise ValueError(f"Bentuk X 2D tidak habis dibagi 64 pita mel: {arr.shape}")
        arr = arr.reshape(len(arr), 64, -1)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    if arr.ndim != 4:
        raise ValueError(f"Bentuk X harus (N, 64, T) atau (N, 1, 64, T), didapat {arr.shape}")
    return arr


def siapkan_y(y: np.ndarray) -> np.ndarray:
    """Konversi label target menjadi vektor 1D int64."""
    return np.asarray(y, dtype=np.int64).ravel()


def ringkas_klasifikasi(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Hitung akurasi dan macro-F1 untuk target biner, termasuk kelas tanpa prediksi."""
    acc = float(np.mean(y_true == y_pred))
    f1 = []
    for kelas in (0, 1):
        tp = int(((y_true == kelas) & (y_pred == kelas)).sum())
        fp = int(((y_true != kelas) & (y_pred == kelas)).sum())
        fn = int(((y_true == kelas) & (y_pred != kelas)).sum())
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return acc, float(np.mean(f1))


def normalisasi_train_only(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Standarkan spektrogram menggunakan mean dan std dari X_train saja (cegah leakage)."""
    mu = float(X_tr.mean())
    sd = float(X_tr.std()) + 1e-6
    X_tr_n = (X_tr - mu) / sd
    X_va_n = (X_va - mu) / sd
    X_te_n = ((X_te - mu) / sd) if X_te is not None else None
    return X_tr_n, X_va_n, X_te_n


def korup_spektrogram(x: torch.Tensor, noise_std: float) -> torch.Tensor:
    """Tambahkan Gaussian noise dan SpecAugment masking ringan untuk Denoising AE."""
    out = x
    if noise_std > 0:
        out = out + noise_std * torch.randn_like(out)
    b, _, n_mels, n_frames = out.shape
    out = out.clone()
    max_f = max(1, min(8, n_mels // 8))
    max_t = max(1, min(12, n_frames // 8))
    for i in range(b):
        f_w = int(torch.randint(0, max_f + 1, (1,)).item())
        if f_w > 0 and n_mels > f_w:
            f0 = int(torch.randint(0, n_mels - f_w + 1, (1,)).item())
            out[i, :, f0 : f0 + f_w, :] = 0.0
        t_w = int(torch.randint(0, max_t + 1, (1,)).item())
        if t_w > 0 and n_frames > t_w:
            t0 = int(torch.randint(0, n_frames - t_w + 1, (1,)).item())
            out[i, :, :, t0 : t0 + t_w] = 0.0
    return out


class ConvAutoencoder2D(nn.Module):
    """2D Convolutional Autoencoder yang adaptif terhadap panjang frame T."""

    def __init__(self, latent_dim: int = 32, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc_enc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 4 * 4, latent_dim),
        )
        self.fc_dec = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.SiLU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.SiLU(),
        )
        self.decoder_head = nn.Conv2d(8, 1, kernel_size=3, padding=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_enc(self.encoder_conv(x))

    def decode(self, z: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, 64, 4, 4)
        h = self.decoder_conv(h)
        h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)
        return self.decoder_head(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z, (x.shape[2], x.shape[3]))
        return z, x_hat


class ClassifierHead(nn.Module):
    """Classifier MLP ringan di atas representasi laten AE dan fitur error rekonstruksi."""

    def __init__(self, in_dim: int, n_out: int = 1, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_out),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


def ekstrak_fitur_ae(
    ae: ConvAutoencoder2D,
    X_np: np.ndarray,
    batch: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ekstrak representasi laten z dan vektor error rekonstruksi [MSE, MAE]."""
    ae.eval()
    zs, errs = [], []
    with torch.no_grad():
        for i in range(0, len(X_np), batch):
            xb = torch.from_numpy(X_np[i : i + batch]).to(device)
            z, x_hat = ae(xb)
            err_mse = ((x_hat - xb) ** 2).mean(dim=(1, 2, 3), keepdim=True)
            err_mae = (x_hat - xb).abs().mean(dim=(1, 2, 3), keepdim=True)
            zs.append(z.cpu())
            errs.append(torch.cat([err_mse.squeeze(-1).squeeze(-1), err_mae.squeeze(-1).squeeze(-1)], dim=1).cpu())
    return torch.cat(zs, dim=0), torch.cat(errs, dim=0)


def rakit_fitur(
    z: torch.Tensor,
    err: torch.Tensor,
    pakai_error: bool,
    err_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Gabungkan z dan error rekonstruksi yang sudah distandarkan pada split latih."""
    if not pakai_error:
        return z, err_stats
    if err_stats is None:
        mu = err.mean(dim=0, keepdim=True)
        sd = err.std(dim=0, keepdim=True) + 1e-6
        err_stats = (mu, sd)
    else:
        mu, sd = err_stats
    err_norm = (err - mu) / sd
    return torch.cat([z, err_norm], dim=1), err_stats


def latih_ae(
    ae: ConvAutoencoder2D,
    X_tr: np.ndarray,
    X_va: np.ndarray,
    epochs: int,
    batch: int,
    lr: float,
    weight_decay: float,
    noise_std: float,
    denoising: bool,
    patience: int,
    device: torch.device,
) -> float:
    """Tahap 1: Pra-latih 2D Conv-AE dengan early stopping pada val reconstruction loss."""
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr)), batch_size=batch, shuffle=True)
    va_tensor = torch.from_numpy(X_va)

    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=weight_decay)
    best_loss = float("inf")
    best_state = copy.deepcopy(ae.state_dict())
    no_improve = 0

    for ep in range(1, epochs + 1):
        ae.train()
        tr_sum, n_tr = 0.0, 0
        for (xb,) in tr_loader:
            xb = xb.to(device)
            x_in = korup_spektrogram(xb, noise_std) if denoising else xb
            opt.zero_grad()
            _, x_hat = ae(x_in)
            loss = F.mse_loss(x_hat, xb)
            loss.backward()
            opt.step()
            tr_sum += loss.item() * len(xb)
            n_tr += len(xb)

        ae.eval()
        va_sum, n_va = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va_tensor), batch):
                xb = va_tensor[i : i + batch].to(device)
                _, x_hat = ae(xb)
                va_sum += F.mse_loss(x_hat, xb, reduction="sum").item() / (xb.shape[2] * xb.shape[3])
                n_va += len(xb)
        val_loss = va_sum / max(n_va, 1)

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(ae.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"[AE] early stopping di epoch {ep}/{epochs} (best val_rec={best_loss:.4f})")
            break

    ae.load_state_dict(best_state)
    print(f"[AE] selesai pretrain, best val_rec_mse={best_loss:.4f}")
    return best_loss


def latih_classifier(
    clf: ClassifierHead,
    feat_tr: torch.Tensor,
    y_tr: torch.Tensor,
    feat_va: torch.Tensor,
    y_va: torch.Tensor,
    epochs: int,
    batch: int,
    lr: float,
    weight_decay: float,
    pos_weight: float,
    patience: int,
    device: torch.device,
    bobot_sampel: torch.Tensor | None = None,
) -> float:
    """Tahap 2: Latih classifier head pada representasi AE dengan early stopping."""
    loader = DataLoader(
        TensorDataset(feat_tr, y_tr, torch.arange(len(y_tr))), batch_size=batch, shuffle=True
    )
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)
    kriteria = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device), reduction="none")

    best_loss = float("inf")
    best_state = copy.deepcopy(clf.state_dict())
    no_improve = 0
    f_va_d = feat_va.to(device)
    y_va_d = y_va.float().to(device)
    w_tr = bobot_sampel.to(device) if bobot_sampel is not None else None

    for ep in range(1, epochs + 1):
        clf.train()
        for fb, yb, idx in loader:
            fb, yb = fb.to(device), yb.float().to(device)
            opt.zero_grad()
            loss_vec = kriteria(clf(fb).squeeze(1), yb)
            if w_tr is not None:
                loss_vec = loss_vec * w_tr[idx.to(device)]
            loss = loss_vec.mean()
            loss.backward()
            opt.step()

        clf.eval()
        with torch.no_grad():
            val_loss = float(kriteria(clf(f_va_d).squeeze(1), y_va_d).mean().item())

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(clf.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"[CLF] early stopping di epoch {ep}/{epochs} (best val_bce={best_loss:.4f})")
            break

    clf.load_state_dict(best_state)
    return best_loss


def joint_finetune_model(
    ae: ConvAutoencoder2D,
    clf: ClassifierHead,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    err_stats: tuple[torch.Tensor, torch.Tensor] | None,
    pakai_error: bool,
    epochs: int,
    batch: int,
    lr: float,
    weight_decay: float,
    pos_weight: float,
    patience: int,
    device: torch.device,
) -> None:
    """Opsional (ablation): fine-tuning bersama encoder+decoder+classifier."""
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch,
        shuffle=True,
    )
    opt = torch.optim.AdamW(
        list(ae.parameters()) + list(clf.parameters()),
        lr=lr * 0.3,
        weight_decay=weight_decay,
    )
    kriteria = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    best_loss = float("inf")
    best_ae = copy.deepcopy(ae.state_dict())
    best_clf = copy.deepcopy(clf.state_dict())
    no_improve = 0

    mu_d = err_stats[0].to(device) if err_stats is not None else None
    sd_d = err_stats[1].to(device) if err_stats is not None else None

    def _forward_joint(xb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z, x_hat = ae(xb)
        loss_rec = F.mse_loss(x_hat, xb)
        if pakai_error:
            err_mse = ((x_hat - xb) ** 2).mean(dim=(1, 2, 3))
            err_mae = (x_hat - xb).abs().mean(dim=(1, 2, 3))
            err = torch.stack([err_mse, err_mae], dim=1)
            err = (err - mu_d) / sd_d
            feat = torch.cat([z, err], dim=1)
        else:
            feat = z
        logits = clf(feat).squeeze(1)
        return logits, loss_rec

    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).float().to(device)

    for ep in range(1, epochs + 1):
        ae.train()
        clf.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.float().to(device)
            opt.zero_grad()
            logits, loss_rec = _forward_joint(xb)
            loss = kriteria(logits, yb) + 0.5 * loss_rec
            loss.backward()
            opt.step()

        ae.eval()
        clf.eval()
        with torch.no_grad():
            logits_va, loss_rec_va = _forward_joint(X_va_t)
            val_loss = float((kriteria(logits_va, y_va_t) + 0.5 * loss_rec_va).item())

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_ae = copy.deepcopy(ae.state_dict())
            best_clf = copy.deepcopy(clf.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"[JOINT] early stopping di epoch {ep}/{epochs}")
            break

    ae.load_state_dict(best_ae)
    clf.load_state_dict(best_clf)


def latih_dan_prediksi(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray | None, dict[str, float]]:
    """Latih 2D Conv-AE + Classifier Head dan kembalikan (pred_val, pred_test, info)."""
    t0 = time.perf_counter()
    atur_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Sprint 2 memakai arsip Sprint 1 apa adanya. `geser=2` menerapkan
    # penyelarasan label kondisi terhadap audio yang ditetapkan di Sprint 1.
    jalur_tl = str(AKAR / "models" / "123450003")
    if jalur_tl not in sys.path:
        sys.path.insert(0, jalur_tl)
    # Modul AE dan TL sama-sama bernama `run`; lepaskan alias AE sementara agar
    # helper koreksi label memuat fungsi pemroses milik runner TL yang benar.
    run_ae = sys.modules.pop("run", None)
    try:
        helper_shift = importlib.import_module("eksperimen_sprint2")
    finally:
        if run_ae is not None:
            sys.modules["run"] = run_ae
    Xtr, uc_tr, Xva, uc_va = helper_shift.muat_dataset_dengan_geser(args.geser)
    X_tr = siapkan_x(Xtr)
    X_va = siapkan_x(Xva)
    X_te = None

    X_tr, X_va, X_te = normalisasi_train_only(X_tr, X_va, X_te)
    y_tr = np.asarray([int(u == "HALO MEJA") for u in uc_tr], dtype=np.int64)
    y_va = np.asarray([int(u == "HALO MEJA") for u in uc_va], dtype=np.int64)

    n_pos = max(int((y_tr == 1).sum()), 1)
    n_neg = max(int((y_tr == 0).sum()), 1)
    pos_weight = n_neg / n_pos

    ae = ConvAutoencoder2D(latent_dim=args.latent_dim, dropout=args.dropout).to(device)
    n_params_ae = sum(p.numel() for p in ae.parameters())

    latih_ae(
        ae=ae,
        X_tr=X_tr,
        X_va=X_va,
        epochs=args.epoch_ae,
        batch=args.batch,
        lr=args.lr_ae,
        weight_decay=args.weight_decay,
        noise_std=args.noise_std,
        denoising=not args.tanpa_denoising,
        patience=args.patience,
        device=device,
    )

    z_tr, err_tr = ekstrak_fitur_ae(ae, X_tr, args.batch, device)
    z_va, err_va = ekstrak_fitur_ae(ae, X_va, args.batch, device)

    pakai_error = not args.tanpa_error
    feat_tr, err_stats = rakit_fitur(z_tr, err_tr, pakai_error=pakai_error, err_stats=None)
    feat_va, _ = rakit_fitur(z_va, err_va, pakai_error=pakai_error, err_stats=err_stats)

    clf = ClassifierHead(in_dim=feat_tr.shape[1], n_out=1, dropout=args.dropout).to(device)
    n_params_clf = sum(p.numel() for p in clf.parameters())

    bobot_sampel = None
    if args.bobot_pengecoh > 1.0:
        bobot_sampel = torch.as_tensor(
            [args.bobot_pengecoh if u in {"halo teman", "meja makan"} else 1.0 for u in uc_tr],
            dtype=torch.float32,
        )
        # Dataset TensorDataset membawa indeks untuk menjaga bobot sejajar saat shuffle.
        # Bobot diintegrasikan melalui loss berbobot dalam helper di bawah.
    latih_classifier(
        clf=clf,
        feat_tr=feat_tr,
        y_tr=torch.from_numpy(y_tr),
        feat_va=feat_va,
        y_va=torch.from_numpy(y_va),
        epochs=args.epoch_clf,
        batch=args.batch,
        lr=args.lr_clf,
        weight_decay=args.weight_decay,
        pos_weight=pos_weight,
        patience=args.patience,
        device=device,
        bobot_sampel=bobot_sampel,
    )

    if args.joint_finetune:
        joint_finetune_model(
            ae=ae,
            clf=clf,
            X_tr=X_tr,
            y_tr=y_tr,
            X_va=X_va,
            y_va=y_va,
            err_stats=err_stats,
            pakai_error=pakai_error,
            epochs=max(10, args.epoch_clf // 2),
            batch=args.batch,
            lr=args.lr_clf,
            weight_decay=args.weight_decay,
            pos_weight=pos_weight,
            patience=args.patience,
            device=device,
        )
        z_va, err_va = ekstrak_fitur_ae(ae, X_va, args.batch, device)
        feat_va, _ = rakit_fitur(z_va, err_va, pakai_error=pakai_error, err_stats=err_stats)

    clf.eval()
    with torch.no_grad():
        prob_val = torch.sigmoid(clf(feat_va.to(device)).squeeze(1)).cpu().numpy()
        pred_val = (prob_val >= 0.5).astype(np.int64)

        pred_test = None

    # Statistik batas rekonstruksi & metrik Tim 3 (recall + FAH)
    err_pos = float(err_va[y_va == 1, 0].mean().item()) if (y_va == 1).any() else 0.0
    err_neg = float(err_va[y_va == 0, 0].mean().item()) if (y_va == 0).any() else 0.0
    tp = int(((pred_val == 1) & (y_va == 1)).sum())
    fn = int(((pred_val == 0) & (y_va == 1)).sum())
    fp = int(((pred_val == 1) & (y_va == 0)).sum())
    n_neg_va = int((y_va == 0).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    jam_neg = n_neg_va * args.detik_per_sampel / 3600.0
    fah = fp / jam_neg if jam_neg > 0 else 0.0
    mask_pengecoh = np.isin(uc_va, ["halo teman", "meja makan"])
    fp_pengecoh = int(((pred_val == 1) & mask_pengecoh).sum())
    val_acc, val_macro_f1 = ringkas_klasifikasi(y_va, pred_val)

    print(
        f"[AE-123450099] params={n_params_ae + n_params_clf} "
        f"| mse_pos={err_pos:.4f} mse_neg={err_neg:.4f}"
    )
    print(f"[Metrik Tim 3] val_recall={recall:.4f} | val_alarm_palsu_per_jam={fah:.2f}")

    info = {
        "n_params": float(n_params_ae + n_params_clf),
        "n_val": int(len(y_va)),
        "val_recall": recall,
        "val_fah": fah,
        "val_salah_picu_pengecoh": fp_pengecoh / max(int(mask_pengecoh.sum()), 1),
        "val_fp_pengecoh": fp_pengecoh,
        "val_n_pengecoh": int(mask_pengecoh.sum()),
        "val_acc": val_acc,
        "val_macro_f1": val_macro_f1,
        "durasi_detik": round(time.perf_counter() - t0, 2),
    }
    return pred_val, pred_test, info


def bangun_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Jalur AE (123450099) - Kata bangun 'Halo Meja'")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--lr-ae", type=float, default=1e-3)
    ap.add_argument("--lr-clf", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epoch-ae", type=int, default=30)
    ap.add_argument("--epoch-clf", type=int, default=40)
    ap.add_argument("--noise-std", type=float, default=0.15)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--tanpa-denoising", action="store_true", help="ablation: matikan denoising & SpecAugment")
    ap.add_argument("--tanpa-error", action="store_true", help="ablation: hanya pakai z tanpa error rekonstruksi")
    ap.add_argument("--joint-finetune", action="store_true", help="ablation: fine-tuning bersama AE + classifier")
    ap.add_argument("--detik-per-sampel", type=float, default=1.0)
    ap.add_argument("--geser", type=int, choices=[0, 2], default=2,
                    help="0=label/audio apa adanya (A0), 2=koreksi label Sprint 1 (A1)")
    ap.add_argument("--bobot-pengecoh", type=float, default=1.0,
                    help="bobot loss negatif halo teman/meja makan; >1 adalah K1")
    return ap


def main() -> None:
    args = bangun_parser().parse_args()

    t0 = time.time()
    pred_val, pred_test, _ = latih_dan_prediksi(args)
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))

    # Koreksi +2 membuat validasi berisi 30 pasangan label/audio, sementara
    # protokol mentah berisi 32. Catat metrik dari pasangan yang benar-benar diuji.
    metrik = {
        "val_acc": round(float(_["val_acc"]), 6),
        "val_macro_f1": round(float(_["val_macro_f1"]), 6),
        "val_recall": round(float(_["val_recall"]), 6),
        "val_salah_picu_pengecoh": round(float(_["val_salah_picu_pengecoh"]), 6),
    }
    hasil = {
        "metrik": metrik, "seed": int(args.seed),
        "data_hash": manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()),
        "perangkat": args.perangkat, "model": JALUR,
        "n_val": int(_["n_val"]), "n_test": 0, "durasi_detik": round(durasi, 1),
    }
    (out / "metrics.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(hasil["metrik"], ensure_ascii=False), "->", out / "metrics.json")


if __name__ == "__main__":
    main()
