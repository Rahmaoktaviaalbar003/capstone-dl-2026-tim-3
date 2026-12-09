"""Ablation CNN Halo Meja pada validasi Sprint 2."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"
BATCH = 16
EPOCH = 10


def latih_dan_prediksi(seed: int, Xtr, y, Xva, kelas: int) -> np.ndarray:
    """Latih CNN dan kembalikan probabilitas Halo Meja per interval."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.as_tensor(Xtr, dtype=torch.float32)
    y = np.asarray(y)
    if y.shape != (len(X),) or not np.array_equal(np.unique(y), np.arange(kelas)):
        raise ValueError("Split latih harus memuat semua kelas.")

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
        nn.Linear(128, kelas),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bobot = len(y) / (kelas * np.bincount(y.astype(np.int64)))
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(bobot, dtype=torch.float32))

    def logits_interval(xb: torch.Tensor) -> torch.Tensor:
        # Label berlaku untuk seluruh interval. Satu cuplikan positif cukup.
        logits = model(xb.flatten(0, 1).unsqueeze(1)).reshape(len(xb), xb.shape[1], kelas)
        if kelas == 3:
            # Agregasi bukti setiap kelas ucapan relatif terhadap latar.
            rasio = logits - logits[..., :1]
            return rasio.amax(dim=1)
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
        if fitur.shape[1:] != X.shape[1:]:
            raise ValueError("Ukuran fitur evaluasi harus sama dengan fitur latih.")
        return torch.cat([
            logits_interval((xb - mean) / std).softmax(dim=1)[:, 1]
            for xb in fitur.split(BATCH)
        ]).numpy()

    model.eval()
    with torch.inference_mode():
        pred_val = prediksi(Xva)
    return pred_val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=AKAR, help='Akar repo dan data Sprint 1')
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from src.common import evaluate, manifest, split
    from src.protokol import data
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    metadata = manifest.baca()
    sidik = manifest.data_hash(f'split:{split.SEED_SPLIT}'.encode())
    if sidik != metadata['data_hash']:
        raise ValueError('data_hash tidak cocok dengan MANIFEST.json')
    with tarfile.open(manifest.AKAR / metadata['berkas'][0], 'r:gz') as arsip:
        member = f"{metadata['sesi']}/label.csv"
        if hashlib.sha256(arsip.extractfile(member).read()).hexdigest() != metadata['label_sha256']:
            raise ValueError('SHA-256 label dalam arsip berbeda dari MANIFEST.json')
        label = data._baris(arsip, member)

    ucapan = {'(diam)': 0, 'halo meja': 1, 'halo teman': 2, 'meja makan': 2}
    y = np.array([ucapan[r['ucapan'].strip().casefold()] for r in label])
    orang, grup = np.unique([r['partisipan'] for r in label], return_inverse=True)
    _, grup_val = split.indeks(len(orang), porsi_val=0.25)
    val = np.isin(grup, grup_val)
    Xtr, ytr, Xva, yva, _, _ = data.muat_arsip()
    y3tr, y3va = y[~val], y[val]
    if not (np.array_equal(ytr, y3tr == 1) and np.array_equal(yva, y3va == 1)):
        raise ValueError('Label tambahan tidak selaras dengan split arsip')

    def ukur(skor, ambang):
        pred = skor > ambang
        hasil = {f'val_{k}': v for k, v in evaluate.metrik_klasifikasi(yva, pred).items()}
        for nama, kelas in [('recall', 1), ('salah_picu_pengecoh', 2), ('salah_picu_latar', 0)]:
            subset = y3va == kelas
            hasil[f'val_{nama}'] = float(pred[subset].mean())
            hasil[f'val_{nama}_jumlah'] = int(pred[subset].sum())
        return {k: round(v, 6) for k, v in hasil.items()}

    def latih(seed, kelas):
        t0 = time.perf_counter()
        skor = latih_dan_prediksi(seed, Xtr, ytr if kelas == 2 else y3tr, Xva, kelas)
        durasi = round(time.perf_counter() - t0, 1)
        print(f'{kelas} kelas, seed {seed}: {durasi} detik', flush=True)
        return skor, durasi

    skor_awal = {kelas: latih(1, kelas) for kelas in (2, 3)}
    sweep = [
        {'kelas': kelas, 'ambang': ambang, **ukur(skor, ambang)}
        for kelas, (skor, _) in skor_awal.items()
        for ambang in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    ]
    terbaik = max(
        (baris for baris in sweep if baris['val_salah_picu_pengecoh'] <= 0.4),
        key=lambda b: (b['val_recall'], -b['val_salah_picu_pengecoh'],
                       -b['val_salah_picu_latar'], -abs(b['ambang'] - 0.5)),
    )
    kelas, ambang = terbaik['kelas'], terbaik['ambang']
    per_seed = []
    for seed in (1, 2, 3):
        skor, durasi = skor_awal[kelas] if seed == 1 else latih(seed, kelas)
        per_seed.append({'seed': seed, 'metrik': ukur(skor, ambang), 'durasi_detik': durasi})

    agregat = {}
    for nama in ('val_recall', 'val_salah_picu_pengecoh', 'val_salah_picu_latar'):
        nilai = [baris['metrik'][nama] for baris in per_seed]
        agregat[nama] = {'rerata': round(float(np.mean(nilai)), 6),
                         'simpangan_baku_sampel': round(float(np.std(nilai, ddof=1)), 6)}
    hasil = {
        **per_seed[0], 'model': JALUR, 'data_hash': sidik, 'perangkat': 'CPU laptop',
        'n_val': len(yva), 'n_test': 0, 'konfigurasi': {'kelas': kelas, 'ambang': ambang,
        'epoch': EPOCH, 'batch': BATCH, 'seed_split': split.SEED_SPLIT},
        'partisipan_val': orang[grup_val].tolist(), 'n_latih': len(ytr),
        'jumlah_kelas_latih': np.bincount(y3tr).tolist(),
        'jumlah_kelas_val': np.bincount(y3va).tolist(),
        'seed_pemilihan': 1, 'hasil_per_seed': per_seed, 'agregat': agregat, 'sweep': sweep,
    }
    out = AKAR / 'results' / NIM / 'metrics.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(hasil, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
