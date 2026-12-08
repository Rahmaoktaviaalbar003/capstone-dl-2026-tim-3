"""Jalur TL (Transfer Learning - ResNet18) -- Tim 3, kata bangun 'Halo Meja'.

Mengikuti pola Modul 6 (reference/M06_123450124.ipynb):
- Normalisasi dan ukuran input mengikuti ResNet18_Weights.IMAGENET1K_V1.transforms()
- Empat strategi: scratch, frozen, partial (layer4 + fc), full + BatchNorm eval() blok
- Augmentasi SpecAugment hanya pada split latih (tanpa / ringan / agresif)
- Bukti pembekuan (requires_grad + selisih bobot nol setelah satu update)

Jalankan dari akar repo:
    python models/123450003/run.py --seed 1
    python models/123450003/run.py --seed 1 --final
    python models/123450003/run.py --seed 1 --eksperimen
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common import split  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402
from src.protokol.data import muat  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "tl"
HASIL = ROOT / "results" / NIM

KELAS_LATAR = 0
KELAS_TARGET = 1
KELAS_PENGECOH = 2
FRASA_PENGECOH = {"halo teman", "meja makan"}

DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)
DEFAULT_SISI = 224
DEFAULT_LR_BY_STRATEGY = {
    "scratch": 5e-4,
    "frozen": 5e-4,
    "partial": 1e-2,   # SGD lr=0.01 → terpilih dari suite eksperimen M06
    "full": 5e-5,
}


def baca_argumen() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Jalur TL (ResNet18) - kata bangun 'Halo Meja'")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    p.add_argument("--perangkat", default=None, help="cpu / cuda; default: otomatis")
    p.add_argument("--strategi", choices=["scratch", "frozen", "partial", "full"], default="partial")
    p.add_argument("--epoch", type=int, default=10, help="jumlah epoch pelatihan")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=None, help="default menyesuaikan strategi")
    p.add_argument("--optimizer", choices=["adamw", "adam", "sgd"], default="sgd")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--augmentasi", choices=["tanpa", "ringan", "agresif"], default="tanpa")
    p.add_argument("--patience", type=int, default=6, help="early stopping patience (0 = nonaktif)")
    p.add_argument("--tanpa-pralatih", action="store_true", help="jangan unduh bobot pralatih")
    p.add_argument("--eksperimen", action="store_true", help="jalankan suite perbandingan M06 & ablation")
    p.add_argument("--mode-kelas", choices=["biner", "tiga_kelas"], default="biner",
                   help="biner (0=non-target, 1=HALO MEJA) atau tiga_kelas (0=diam, 1=HALO MEJA, 2=pengecoh)")
    p.add_argument("--threshold", type=float, default=0.3,
                   help="ambang probabilitas kelas HALO MEJA (default 0.30 dari sweep T1 Sprint 2; <0 = argmax)")
    p.add_argument("--ukur-onnx", action="store_true", help="ekspor ONNX dan ukur ukuran (KB) + latensi CPU (ms)")
    p.add_argument("--detik-per-sampel", type=float, default=1.0,
                   help="durasi tiap sampel (detik), dipakai untuk perkiraan alarm palsu/jam")
    return p.parse_args()


def muat_meta_ucapan() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Muat label teks ucapan dari SESI_TAR selaras dengan split peserta src.protokol.data.muat()."""
    import io
    import tarfile

    with tarfile.open(protokol_data.SESI_TAR, "r:gz") as ts:
        f_lbl = ts.extractfile("sesi-20261116-150602/label.csv")
        rows = list(csv.DictReader(io.TextIOWrapper(f_lbl, encoding="utf-8")))

    ucapan = np.asarray([r["ucapan"].strip() for r in rows])
    partisipan = np.asarray([r["partisipan"].strip() for r in rows])

    unik_peserta = np.sort(np.unique(partisipan))
    urutan = np.random.default_rng(split.SEED_SPLIT).permutation(unik_peserta)
    m_tr = np.isin(partisipan, urutan[:5].tolist())
    m_va = np.isin(partisipan, urutan[5:6].tolist())
    m_te = np.isin(partisipan, urutan[6:8].tolist())
    return ucapan[m_tr], ucapan[m_va], ucapan[m_te]


def petakan_label_kelas(ucapan_arr: np.ndarray, mode_kelas: str) -> np.ndarray:
    """Petakan teks ucapan menjadi label biner (0/1) atau tiga kelas (0=diam, 1=HALO MEJA, 2=pengecoh)."""
    if mode_kelas == "biner":
        return np.asarray([1 if u == "HALO MEJA" else 0 for u in ucapan_arr], dtype=np.int64)
    if mode_kelas == "tiga_kelas":
        out = []
        for u in ucapan_arr:
            if u == "HALO MEJA":
                out.append(KELAS_TARGET)
            elif u in FRASA_PENGECOH:
                out.append(KELAS_PENGECOH)
            else:
                out.append(KELAS_LATAR)
        return np.asarray(out, dtype=np.int64)
    raise ValueError(f"Mode kelas tidak dikenal: {mode_kelas}")


def atur_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ambil_transform_pralatih(izinkan_unduh: bool):
    """Ambil bobot ResNet18_Weights.IMAGENET1K_V1 dan parameter transformasinya."""
    from torchvision.models import ResNet18_Weights

    bobot = ResNet18_Weights.IMAGENET1K_V1 if izinkan_unduh else None
    if bobot is not None:
        tf_eval = bobot.transforms()
        mean = tuple(float(v) for v in tf_eval.mean)
        std = tuple(float(v) for v in tf_eval.std)
        sisi = int(tf_eval.crop_size[0])
        return bobot, tf_eval, mean, std, sisi
    return None, None, DEFAULT_MEAN, DEFAULT_STD, DEFAULT_SISI


def siapkan_x_3kanal(
    x: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    sisi: int,
) -> torch.Tensor:
    """Normalisasi CMVN per-sampel ke [0,1], resize ke sisi x sisi, lalu 3 kanal + Normalize ImageNet."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Bentuk X tidak dikenali: {arr.shape}. Harapannya (N, 64, T).")

    m = arr.mean(axis=(1, 2), keepdims=True)
    s = arr.std(axis=(1, 2), keepdims=True) + 1e-6
    norm01 = np.clip(((arr - m) / s + 2.5) / 5.0, 0.0, 1.0).astype(np.float32)
    t = torch.from_numpy(norm01).unsqueeze(1)  # (N, 1, 64, T)
    t = F.interpolate(t, size=(sisi, sisi), mode="bilinear", align_corners=False)
    t = t.repeat(1, 3, 1, 1)  # (N, 3, sisi, sisi)

    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (t - mean_t) / std_t


def terapkan_spec_augment(xb: torch.Tensor, mode: str) -> torch.Tensor:
    """Terapkan SpecAugment hanya pada batch latih (sudah ternormalisasi ImageNet)."""
    if mode == "tanpa":
        return xb

    out = xb.clone()
    b, _, h, w = out.shape
    if mode == "ringan":
        prob = 0.5
        n_fmask, max_f = 1, max(1, int(0.06 * h))   # ~4 pita mel dari 64
        n_tmask, max_t = 1, max(1, int(0.06 * w))   # ~6 frame dari 100
        noise_std = 0.0
        shift_max = 0
    elif mode == "agresif":
        prob = 1.0
        n_fmask, max_f = 3, max(1, int(0.45 * h))   # ~29 pita mel: berisiko menghapus ciri kata
        n_tmask, max_t = 3, max(1, int(0.45 * w))   # ~45 frame waktu
        noise_std = 0.15
        shift_max = int(0.40 * w)
    else:
        raise ValueError(f"Mode augmentasi tidak dikenal: {mode}")

    for i in range(b):
        if torch.rand(1).item() > prob:
            continue
        if shift_max > 0:
            shift = int(torch.randint(-shift_max, shift_max + 1, (1,)).item())
            if shift != 0:
                out[i] = torch.roll(out[i], shifts=shift, dims=2)
        for _ in range(n_fmask):
            f = int(torch.randint(1, max_f + 1, (1,)).item())
            f0 = int(torch.randint(0, max(1, h - f + 1), (1,)).item())
            out[i, :, f0 : f0 + f, :] = 0.0
        for _ in range(n_tmask):
            t_len = int(torch.randint(1, max_t + 1, (1,)).item())
            t0 = int(torch.randint(0, max(1, w - t_len + 1), (1,)).item())
            out[i, :, :, t0 : t0 + t_len] = 0.0
        if noise_std > 0:
            out[i] = out[i] + torch.randn_like(out[i]) * noise_std
    return out


def bangun_model(bobot, pralatih: bool, dropout: float, num_classes: int = 2):
    """ResNet18 3-kanal dengan head klasifikasi (Dropout + Linear(512, num_classes))."""
    from torchvision.models import resnet18

    status_pralatih = False
    if pralatih and bobot is not None:
        try:
            net = resnet18(weights=bobot)
            status_pralatih = True
        except Exception as e:
            print(f"[peringatan] gagal memuat bobot pralatih ({e}); memakai bobot acak.")
            net = resnet18(weights=None)
    else:
        net = resnet18(weights=None)

    in_features = net.fc.in_features
    net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    return net, status_pralatih


def bekukan(model: nn.Module, strategi: str) -> nn.Module:
    """Atur requires_grad sesuai strategi transfer learning M06."""
    strategi = strategi.strip().lower()
    if strategi not in {"frozen", "partial", "full", "scratch"}:
        raise ValueError("strategi harus 'frozen', 'partial', 'full', atau 'scratch'")

    for p in model.parameters():
        p.requires_grad = False

    if strategi == "frozen":
        for p in model.fc.parameters():
            p.requires_grad = True
    elif strategi == "partial":
        for p in model.layer4.parameters():
            p.requires_grad = True
        for p in model.fc.parameters():
            p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = True
    return model


def aktifkan_mode_training(model: nn.Module, strategi: str) -> None:
    """Jaga BatchNorm blok beku di mode eval() agar running statistics tidak bergeser."""
    if strategi == "frozen":
        model.eval()
        model.fc.train()
    elif strategi == "partial":
        model.eval()
        model.layer4.train()
        model.fc.train()
    else:
        model.train()


def n_terlatih(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def buat_optimizer(model: nn.Module, nama: str, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    nama = nama.lower()
    if nama == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if nama == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if nama == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Optimizer tidak dikenal: {nama}")


def hitung_bobot_kelas(y_tr: np.ndarray, perangkat: torch.device, num_classes: int = 2) -> torch.Tensor:
    counts = np.bincount(y_tr.astype(np.int64), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = np.sqrt(len(y_tr) / (float(num_classes) * counts))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=perangkat)


def prediksi_biner_dari_prob(prob: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Konversi probabilitas kelas (N, C) ke prediksi biner 0/1 (target = kelas 1)."""
    if threshold is None:
        return (prob.argmax(axis=1) == KELAS_TARGET).astype(np.int64)
    return (prob[:, KELAS_TARGET] >= float(threshold)).astype(np.int64)


def hitung_metrik_detail(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
    detik_per_sampel: float,
    ucapan: np.ndarray | None = None,
) -> dict[str, float]:
    y_t = y_true_bin.astype(np.int64).ravel()
    y_p = y_pred_bin.astype(np.int64).ravel()
    acc = float((y_t == y_p).mean())
    f1_list = []
    for c in (0, 1):
        tp = int(((y_p == c) & (y_t == c)).sum())
        fp = int(((y_p == c) & (y_t != c)).sum())
        fn = int(((y_p != c) & (y_t == c)).sum())
        f1_list.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    macro_f1 = float(np.mean(f1_list))
    tp1 = int(((y_p == 1) & (y_t == 1)).sum())
    fn1 = int(((y_p == 0) & (y_t == 1)).sum())
    fp1 = int(((y_p == 1) & (y_t == 0)).sum())
    n_neg = int((y_t == 0).sum())
    recall = tp1 / (tp1 + fn1) if (tp1 + fn1) > 0 else 0.0
    fpr = fp1 / n_neg if n_neg > 0 else 0.0
    jam_neg = n_neg * detik_per_sampel / 3600.0
    fah = fp1 / jam_neg if jam_neg > 0 else 0.0
    hasil: dict[str, float] = {
        "acc": acc,
        "macro_f1": macro_f1,
        "recall": recall,
        "fpr": fpr,
        "fah": fah,
        "tp": tp1,
        "fp": fp1,
        "fn": fn1,
    }
    if ucapan is not None:
        u_arr = np.asarray(ucapan).ravel()
        m_peng = np.isin(u_arr, list(FRASA_PENGECOH))
        m_lat = u_arr == "(diam)"
        n_peng = int(m_peng.sum())
        fp_peng = int((y_p[m_peng] == 1).sum()) if n_peng > 0 else 0
        n_lat = int(m_lat.sum())
        fp_lat = int((y_p[m_lat] == 1).sum()) if n_lat > 0 else 0
        hasil.update({
            "fp_pengecoh": fp_peng,
            "n_pengecoh": n_peng,
            "salah_picu_pengecoh": (fp_peng / n_peng) if n_peng > 0 else 0.0,
            "fp_latar": fp_lat,
            "n_latar": n_lat,
            "salah_picu_latar": (fp_lat / n_lat) if n_lat > 0 else 0.0,
        })
    return hasil


@torch.no_grad()
def prediksi_lengkap(
    model: nn.Module,
    x: torch.Tensor,
    y: np.ndarray | None,
    batch: int,
    perangkat: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[float | None, np.ndarray, np.ndarray]:
    """Kembalikan (loss_rerata, pred_kelas, prob_kelas_positif_dan_confidence)."""
    model.to(perangkat).eval()
    loss_sum = 0.0
    preds_all, probs_all = [], []
    for i in range(0, len(x), batch):
        xb = x[i : i + batch].to(perangkat)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        if criterion is not None and y is not None:
            yb = torch.from_numpy(y[i : i + batch]).long().to(perangkat)
            loss_sum += float(criterion(logits, yb).item()) * len(xb)
        preds_all.append(preds.cpu().numpy())
        probs_all.append(probs.cpu().numpy())
    pred_arr = np.concatenate(preds_all)
    prob_arr = np.concatenate(probs_all, axis=0)
    avg_loss = (loss_sum / len(x)) if (criterion is not None and y is not None) else None
    return avg_loss, pred_arr, prob_arr


def bukti_pembekuan(
    bobot,
    x_sample: torch.Tensor,
    y_sample: np.ndarray,
    perangkat: torch.device,
    seed: int,
) -> list[dict]:
    """Verifikasi dua bukti M06 (requires_grad dan selisih bobot 0.0) untuk frozen dan partial."""
    hasil_bukti = []
    xb = x_sample[:8].to(perangkat)
    yb = torch.from_numpy(y_sample[:8]).long().to(perangkat)
    criterion = nn.CrossEntropyLoss()

    for strategi, lr_cek, blok_bebas in [("frozen", 1e-3, {"fc"}), ("partial", 1e-4, {"layer4", "fc"})]:
        atur_seed(seed)
        m, _ = bangun_model(bobot, pralatih=True, dropout=0.3)
        m = bekukan(m, strategi).to(perangkat)
        sebelum = {nama: p.detach().clone() for nama, p in m.named_parameters()}
        opt = buat_optimizer(m, "adamw", lr=lr_cek, weight_decay=1e-4)
        aktifkan_mode_training(m, strategi)
        opt.zero_grad()
        criterion(m(xb), yb).backward()
        opt.step()

        for blok in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"):
            anggota = [(nama, p) for nama, p in m.named_parameters() if nama.split(".")[0] == blok]
            perubahan = max((p.detach() - sebelum[nama]).abs().max().item() for nama, p in anggota)
            req_grad = any(p.requires_grad for _, p in anggota)
            if blok in blok_bebas:
                assert req_grad and perubahan > 0.0, f"{strategi}: blok {blok} seharusnya terupdate"
            else:
                assert (not req_grad) and perubahan == 0.0, f"{strategi}: blok beku {blok} ternyata berubah ({perubahan})"
            hasil_bukti.append({
                "strategi": strategi,
                "blok": blok,
                "parameter": sum(p.numel() for _, p in anggota),
                "requires_grad": req_grad,
                "perubahan_maks": perubahan,
            })
    return hasil_bukti


def latih_satu_run(
    *,
    seed: int,
    strategi: str,
    bobot,
    pralatih: bool,
    X_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    X_va_t: torch.Tensor,
    y_va: np.ndarray,
    epoch: int,
    batch: int,
    lr: float,
    optimizer_name: str,
    weight_decay: float,
    dropout: float,
    augmentasi: str,
    patience: int,
    perangkat: torch.device,
    detik_per_sampel: float,
    num_classes: int = 2,
    threshold: float | None = None,
    ucapan_va: np.ndarray | None = None,
    label_run: str | None = None,
    verbose: bool = True,
):
    """Latih satu konfigurasi model dan kembalikan (model_terbaik, history, ringkasan, pred_val_bin, prob_val)."""
    atur_seed(seed)
    net, pralatih_ok = bangun_model(
        bobot,
        pralatih=pralatih and (strategi != "scratch"),
        dropout=dropout,
        num_classes=num_classes,
    )
    net = bekukan(net, strategi).to(perangkat)

    y_tr_bin = (y_tr == KELAS_TARGET).astype(np.int64)
    y_va_bin = (y_va == KELAS_TARGET).astype(np.int64)

    class_weights = hitung_bobot_kelas(y_tr, perangkat, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    opt = buat_optimizer(net, optimizer_name, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch, 1), eta_min=lr * 0.1)

    ds_tr = TensorDataset(X_tr_t, torch.from_numpy(y_tr).long())
    gen = torch.Generator().manual_seed(seed)
    loader_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, generator=gen)

    best_state = copy.deepcopy(net.state_dict())
    best_score = (-1.0, -float("inf"))
    best_epoch = 0
    sisa_sabar = patience
    updates = 0
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": [], "gap": []}

    t0 = time.perf_counter()
    for e in range(1, epoch + 1):
        aktifkan_mode_training(net, strategi)
        loss_sum, correct, seen = 0.0, 0, 0
        for xb, yb in loader_tr:
            xb_aug = terapkan_spec_augment(xb, augmentasi).to(perangkat)
            yb = yb.to(perangkat)
            opt.zero_grad()
            logits = net(xb_aug)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(xb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            seen += len(xb)
            updates += 1
        sched.step()

        tr_loss = loss_sum / max(seen, 1)
        tr_acc = correct / max(seen, 1)
        va_loss, _, va_prob = prediksi_lengkap(net, X_va_t, y_va, batch, perangkat, criterion)
        va_pred_bin = prediksi_biner_dari_prob(va_prob, threshold=None)
        va_m = hitung_metrik_detail(y_va_bin, va_pred_bin, detik_per_sampel, ucapan=ucapan_va)

        history["epoch"].append(e)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_m["acc"])
        history["val_macro_f1"].append(va_m["macro_f1"])
        history["gap"].append(va_loss - tr_loss)

        if verbose:
            print(
                f"epoch {e:02d}/{epoch}  tr_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
                f"tr_acc={tr_acc:.4f} val_acc={va_m['acc']:.4f} val_f1={va_m['macro_f1']:.4f}",
                flush=True,
            )

        skor = (round(va_m["macro_f1"], 6), -float(va_loss))
        if skor > best_score:
            best_score = skor
            best_epoch = e
            best_state = copy.deepcopy(net.state_dict())
            sisa_sabar = patience
        elif patience > 0:
            sisa_sabar -= 1
            if sisa_sabar <= 0:
                if verbose:
                    print(f"[early stopping] berhenti di epoch {e} (terbaik: epoch {best_epoch}, val_f1={best_score[0]:.4f})", flush=True)
                break

    runtime = time.perf_counter() - t0
    if patience > 0:
        net.load_state_dict(best_state)

    final_val_loss, _, prob_val = prediksi_lengkap(net, X_va_t, y_va, batch, perangkat, criterion)
    final_tr_loss, _, prob_tr = prediksi_lengkap(net, X_tr_t, y_tr, batch, perangkat, criterion)
    pred_tr_bin = prediksi_biner_dari_prob(prob_tr, threshold=threshold)
    pred_val_bin = prediksi_biner_dari_prob(prob_val, threshold=threshold)
    m_tr = hitung_metrik_detail(y_tr_bin, pred_tr_bin, detik_per_sampel)
    m_va = hitung_metrik_detail(y_va_bin, pred_val_bin, detik_per_sampel, ucapan=ucapan_va)

    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = n_terlatih(net)
    ringkasan = {
        "run_id": label_run or strategi,
        "seed": seed,
        "strategi": strategi,
        "num_classes": num_classes,
        "threshold": threshold if threshold is not None else "argmax",
        "bobot_awal": "random" if (strategi == "scratch" or not pralatih_ok) else "ImageNet1K_V1",
        "optimizer": optimizer_name,
        "lr": lr,
        "batch": batch,
        "weight_decay": weight_decay,
        "augmentasi": augmentasi,
        "patience": patience,
        "epoch_jalan": len(history["epoch"]),
        "epoch_terbaik": best_epoch if patience > 0 else len(history["epoch"]),
        "n_update": updates,
        "parameter_total": total_params,
        "parameter_terlatih": trainable_params,
        "train_loss": round(float(final_tr_loss), 4),
        "train_acc": round(m_tr["acc"], 4),
        "val_loss": round(float(final_val_loss), 4),
        "val_acc": round(m_va["acc"], 4),
        "val_macro_f1": round(m_va["macro_f1"], 4),
        "val_recall": round(m_va["recall"], 4),
        "val_fpr": round(m_va["fpr"], 4),
        "val_fah": round(m_va["fah"], 2),
        "gap": round(float(final_val_loss - final_tr_loss), 4),
        "detik_per_epoch": round(runtime / max(len(history["epoch"]), 1), 2),
        "runtime_s": round(runtime, 2),
    }
    if ucapan_va is not None:
        ringkasan["val_salah_picu_pengecoh"] = round(m_va["salah_picu_pengecoh"], 4)
        ringkasan["val_fp_pengecoh"] = int(m_va["fp_pengecoh"])
        ringkasan["val_n_pengecoh"] = int(m_va["n_pengecoh"])
        ringkasan["val_salah_picu_latar"] = round(m_va["salah_picu_latar"], 4)
    return net, history, ringkasan, pred_val_bin, prob_val


def jalankan_suite_eksperimen(
    *,
    seed: int,
    bobot,
    pralatih: bool,
    X_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    X_va_t: torch.Tensor,
    y_va: np.ndarray,
    perangkat: torch.device,
    detik_per_sampel: float,
) -> None:
    """Jalankan bukti pembekuan, 4 strategi M06, pencarian hyperparameter, ablation, dan analisis kesalahan validasi."""
    HASIL.mkdir(parents=True, exist_ok=True)
    print("\n=== 1. Bukti Pembekuan M06 (requires_grad + selisih bobot 0.0) ===")
    bukti = bukti_pembekuan(bobot, X_tr_t, y_tr, perangkat, seed)
    for b in bukti:
        if b["blok"] in {"layer1", "layer4", "fc"}:
            print(f"  {b['strategi']:<7} {b['blok']:<7} params={b['parameter']:>9,} grad={str(b['requires_grad']):<5} diff={b['perubahan_maks']:.2e}")
    print("  [OK] Semua blok beku memiliki selisih bobot 0.00e+00.")

    semua_hasil = []
    pred_terbaik = None
    prob_terbaik = None
    skor_terbaik = (-1.0, float("inf"))

    def catat(label, strategi, lr, opt_name="adamw", batch=32, aug="ringan", epoch=10, patience=0):
        nonlocal pred_terbaik, prob_terbaik, skor_terbaik
        print(f"\n--- Run: {label} (strategi={strategi}, opt={opt_name}, lr={lr}, batch={batch}, aug={aug}) ---")
        _, _, ringkasan, p_va, pr_va = latih_satu_run(
            seed=seed, strategi=strategi, bobot=bobot, pralatih=pralatih,
            X_tr_t=X_tr_t, y_tr=y_tr, X_va_t=X_va_t, y_va=y_va,
            epoch=epoch, batch=batch, lr=lr, optimizer_name=opt_name,
            weight_decay=1e-4, dropout=0.3, augmentasi=aug, patience=patience,
            perangkat=perangkat, detik_per_sampel=detik_per_sampel,
            label_run=label, verbose=False,
        )
        print(f"  -> val_acc={ringkasan['val_acc']:.4f} | val_f1={ringkasan['val_macro_f1']:.4f} | "
              f"val_loss={ringkasan['val_loss']:.4f} | recall={ringkasan['val_recall']:.4f} | "
              f"fah={ringkasan['val_fah']:.1f} | trainable={ringkasan['parameter_terlatih']:,} | "
              f"{ringkasan['detik_per_epoch']:.2f}s/ep")
        semua_hasil.append(ringkasan)
        kunci = (ringkasan["val_macro_f1"], -ringkasan["val_loss"])
        if kunci > skor_terbaik:
            skor_terbaik = kunci
            pred_terbaik = p_va
            prob_terbaik = pr_va
        return ringkasan

    print("\n=== 2. Empat Strategi Terkendali M06 (epoch=8, batch=16, SpecAugment ringan) ===", flush=True)
    s_runs = [
        catat("M06-from-scratch", "scratch", 5e-4, batch=16, epoch=8, patience=6),
        catat("M06-frozen-backbone", "frozen", 5e-4, batch=16, epoch=8, patience=6),
        catat("M06-partial-layer4", "partial", 1e-4, batch=16, epoch=8, patience=6),
        catat("M06-full-finetune", "full", 5e-5, batch=16, epoch=8, patience=6),
    ]
    # Pilih strategi transfer learning (bukan scratch) dengan val_macro_f1 terbaik
    tl_runs = [r for r in s_runs if r["strategi"] != "scratch"]
    best_strat = max(tl_runs, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))["strategi"]
    best_strat_lr = DEFAULT_LR_BY_STRATEGY[best_strat]
    print(f"\n[Strategi TL terbaik]: {best_strat} (lr default={best_strat_lr})", flush=True)

    print("\n=== 3. Pencarian Hyperparameter (Optimizer, LR, Batch) ===", flush=True)
    hp_runs = [
        catat("HP-01-sgd-1e-2", best_strat, 1e-2, opt_name="sgd", batch=16, aug="tanpa", epoch=10, patience=6),
        catat("HP-02-adam-2e-4-b16", best_strat, 2e-4, opt_name="adam", batch=16, aug="ringan", epoch=10, patience=6),
        catat("HP-03-adamw-1e-4-b16", best_strat, 1e-4, opt_name="adamw", batch=16, aug="ringan", epoch=10, patience=6),
        catat("HP-04-adamw-1e-4-b32", best_strat, 1e-4, opt_name="adamw", batch=32, aug="ringan", epoch=10, patience=6),
    ]
    best_hp = max(hp_runs, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))

    print("\n=== 4. Ablation Augmentasi (M06: Tanpa vs Ringan vs Agresif) ===", flush=True)
    catat("ABL-tanpa-augmentasi", best_strat, best_hp["lr"], opt_name=best_hp["optimizer"], batch=best_hp["batch"], aug="tanpa", epoch=10, patience=6)
    catat("ABL-augmentasi-ringan", best_strat, best_hp["lr"], opt_name=best_hp["optimizer"], batch=best_hp["batch"], aug="ringan", epoch=10, patience=6)
    catat("ABL-augmentasi-agresif", best_strat, best_hp["lr"], opt_name=best_hp["optimizer"], batch=best_hp["batch"], aug="agresif", epoch=10, patience=6)

    # Simpan CSV seluruh run eksperimen
    csv_path = HASIL / "eksperimen_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(semua_hasil[0].keys()))
        writer.writeheader()
        writer.writerows(semua_hasil)
    print(f"\n[Simpan] {len(semua_hasil)} run eksperimen -> {csv_path}")

    # Confusion matrix & Top-5 kesalahan paling yakin pada validasi (untuk run terbaik)
    best_overall = max(semua_hasil, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
    cm = np.zeros((2, 2), dtype=int)
    for yt, yp in zip(y_va.astype(int), pred_terbaik.astype(int)):
        cm[yt, yp] += 1
    conf_pred = prob_terbaik[np.arange(len(pred_terbaik)), pred_terbaik]
    wrong_idx = np.where(pred_terbaik != y_va)[0]
    order = wrong_idx[np.argsort(-conf_pred[wrong_idx])][:5]
    top_errors = [
        {"val_idx": int(idx), "y_true": int(y_va[idx]), "y_pred": int(pred_terbaik[idx]), "confidence": round(float(conf_pred[idx]), 4)}
        for idx in order
    ]
    summary = {
        "best_run": best_overall,
        "best_strategy_4run": best_strat,
        "best_hp": best_hp,
        "confusion_matrix_val": cm.tolist(),
        "top5_wrong_val": top_errors,
    }
    sum_path = HASIL / "eksperimen_ringkasan.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Simpan] ringkasan eksperimen & error analysis validasi -> {sum_path}")
    print(f"[Confusion Matrix Val ({best_overall['run_id']})] TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")


def ukur_onnx(
    model: nn.Module,
    sisi: int,
    out_onnx_path: Path,
    n_warmup: int = 10,
    n_runs: int = 50,
) -> dict[str, float | str]:
    """Ekspor model ke ONNX (opsional) lalu ukur ukuran berkas (KB) & latensi CPU (ms)."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {"error": f"onnxruntime belum terpasang ({exc})"}

    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 3, sisi, sisi, dtype=torch.float32)
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(out_onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
    except Exception as exc:
        return {"error": f"gagal ekspor ONNX ({exc})"}

    size_kb = out_onnx_path.stat().st_size / 1024.0
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(out_onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    inp_np = dummy.numpy()
    with torch.no_grad():
        pt_out = model_cpu(dummy).numpy()
    ort_out = sess.run(None, {"input": inp_np})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    for _ in range(n_warmup):
        sess.run(None, {"input": inp_np})
    latencies = []
    for _ in range(n_runs):
        t_s = time.perf_counter()
        sess.run(None, {"input": inp_np})
        latencies.append((time.perf_counter() - t_s) * 1000.0)
    lat_arr = np.asarray(latencies, dtype=np.float64)
    return {
        "onnx_path": str(out_onnx_path.relative_to(ROOT)) if out_onnx_path.is_relative_to(ROOT) else str(out_onnx_path),
        "onnx_size_kb": round(size_kb, 2),
        "latency_mean_ms": round(float(lat_arr.mean()), 2),
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "max_abs_diff": round(max_diff, 6),
    }


def tulis_hasil(seed: int, durasi: float, perangkat: str, pred_test_path: Path | None) -> None:
    """Panggil penilai starter sebagai subprocess."""
    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(seed),
        "--pred-val", str(HASIL / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", perangkat,
    ]
    if pred_test_path is not None:
        perintah += ["--pred-test", str(pred_test_path)]
    subprocess.run(perintah, check=True, cwd=ROOT)


def main() -> None:
    args = baca_argumen()
    atur_seed(args.seed)
    perangkat_str = args.perangkat or ("cuda" if torch.cuda.is_available() else "cpu")
    perangkat = torch.device(perangkat_str)
    lr = args.lr if args.lr is not None else DEFAULT_LR_BY_STRATEGY[args.strategi]
    mulai = time.time()

    # 1. Data asli dari protokol tim (tanpa bocor ke uji saat normal)
    X_tr, y_tr_bin, X_va, y_va_bin, X_te, _ = muat()
    y_tr_bin = np.asarray(y_tr_bin, dtype=np.int64).ravel()
    y_va_bin = np.asarray(y_va_bin, dtype=np.int64).ravel()
    ucapan_tr, ucapan_va, _ = muat_meta_ucapan()
    assert len(ucapan_tr) == len(y_tr_bin) and len(ucapan_va) == len(y_va_bin), "Panjang label teks dan split tidak cocok."
    assert np.array_equal((ucapan_tr == "HALO MEJA").astype(np.int64), y_tr_bin), "Sinkronisasi ucapan latih tidak cocok."
    assert np.array_equal((ucapan_va == "HALO MEJA").astype(np.int64), y_va_bin), "Sinkronisasi ucapan validasi tidak cocok."

    y_tr = petakan_label_kelas(ucapan_tr, args.mode_kelas)
    y_va = petakan_label_kelas(ucapan_va, args.mode_kelas)
    num_classes = 3 if args.mode_kelas == "tiga_kelas" else 2

    # 2. Transformasi dan statistik normalisasi ImageNet dari weights.transforms()
    bobot, tf_eval, mean, std, sisi = ambil_transform_pralatih(izinkan_unduh=not args.tanpa_pralatih)
    if tf_eval is not None:
        print(f"[transformasi pralatih] {tf_eval}")
    print(f"[normalisasi] sisi={sisi} | mean={mean} | std={std}")

    X_tr_t = siapkan_x_3kanal(X_tr, mean, std, sisi)
    X_va_t = siapkan_x_3kanal(X_va, mean, std, sisi)
    X_te_t = siapkan_x_3kanal(X_te, mean, std, sisi) if (args.final and X_te is not None) else None

    print(f"[dimensi] X_tr={tuple(X_tr_t.shape)} X_va={tuple(X_va_t.shape)}"
          + (f" X_te={tuple(X_te_t.shape)}" if X_te_t is not None else ""))

    if args.eksperimen:
        jalankan_suite_eksperimen(
            seed=args.seed, bobot=bobot, pralatih=not args.tanpa_pralatih,
            X_tr_t=X_tr_t, y_tr=y_tr_bin, X_va_t=X_va_t, y_va=y_va_bin,
            perangkat=perangkat, detik_per_sampel=args.detik_per_sampel,
        )
        return

    threshold_eff = None if (args.threshold is None or args.threshold < 0) else float(args.threshold)

    # 3. Cek dimensi & latih konfigurasi utama
    net, history, ringkasan, pred_val, _ = latih_satu_run(
        seed=args.seed,
        strategi=args.strategi,
        bobot=bobot,
        pralatih=not args.tanpa_pralatih,
        X_tr_t=X_tr_t,
        y_tr=y_tr,
        X_va_t=X_va_t,
        y_va=y_va,
        epoch=args.epoch,
        batch=args.batch,
        lr=lr,
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        augmentasi=args.augmentasi,
        patience=args.patience,
        perangkat=perangkat,
        detik_per_sampel=args.detik_per_sampel,
        num_classes=num_classes,
        threshold=threshold_eff,
        ucapan_va=ucapan_va,
        verbose=True,
    )
    print(
        f"[model] ResNet18 strategi={args.strategi} mode={args.mode_kelas} thr={ringkasan['threshold']} "
        f"pralatih={ringkasan['bobot_awal']} trainable={ringkasan['parameter_terlatih']:,}/{ringkasan['parameter_total']:,}"
    )
    print(
        f"[Metrik Tim 3] val_acc={ringkasan['val_acc']:.4f} | val_macro_f1={ringkasan['val_macro_f1']:.4f} | "
        f"val_recall={ringkasan['val_recall']:.4f} | salah_picu_pengecoh={ringkasan['val_salah_picu_pengecoh']:.4f} "
        f"({ringkasan['val_fp_pengecoh']}/{ringkasan['val_n_pengecoh']}) | val_alarm_palsu_per_jam={ringkasan['val_fah']:.2f}"
    )

    if args.ukur_onnx:
        tmp_onnx = HASIL / "_tmp_resnet18_tl.onnx"
        onnx_info = ukur_onnx(net, sisi, tmp_onnx)
        if tmp_onnx.exists():
            tmp_onnx.unlink()
        print(f"[ONNX] {json.dumps(onnx_info, ensure_ascii=False)}")

    # 4. Simpan prediksi validasi (uji HANYA saat --final)
    HASIL.mkdir(parents=True, exist_ok=True)
    pred_val_i64 = pred_val.astype(np.int64)
    np.save(HASIL / "pred_val.npy", pred_val_i64)

    pred_test_path: Path | None = None
    if args.final and X_te_t is not None:
        _, _, prob_test = prediksi_lengkap(net, X_te_t, None, args.batch, perangkat)
        pred_test = prediksi_biner_dari_prob(prob_test, threshold=threshold_eff)
        pred_test_path = HASIL / "pred_test.npy"
        np.save(pred_test_path, pred_test.astype(np.int64))
        print(f"[final] pred_test.npy tersimpan: {pred_test.shape}")

    durasi = time.time() - mulai
    tulis_hasil(args.seed, durasi, perangkat_str, pred_test_path)
    print(f"selesai: seed={args.seed} durasi={durasi:.1f}s perangkat={perangkat_str} -> {HASIL}")


if __name__ == "__main__":
    main()
