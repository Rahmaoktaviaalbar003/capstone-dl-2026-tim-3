"""Ekspor ONNX dan purwarupa inferensi ringan (DoD B) — Jalur RNN (BiGRU H=64), NIM 123450124.

Masukan ONNX: spektrogram Log-Mel satu klip 1 detik berbentuk (1, 64, 100) float32.
Keluaran ONNX: probabilitas softmax [P(bukan), P(HALO MEJA)] berbentuk (1, 2) float32.
Keputusan: 'HALO MEJA' bila P(HALO MEJA) >= 0.50 (ambang sama dengan laporan Sprint 2).

    python models/123450124/inferensi_onnx.py                  # latih + ekspor ONNX + benchmark + contoh validasi
    python models/123450124/inferensi_onnx.py --hanya-inferensi # langsung muat halo_meja_bigru.onnx
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as rnn_run  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
ONNX_PATH = Path(__file__).resolve().parent / "halo_meja_bigru.onnx"
OUT_JSON = AKAR / "results" / NIM / "inferensi_onnx.json"
AMBANG = 0.50


def _latih_dan_ekspor_onnx(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latih BiGRU H=64 (A1/K0, seed terpilih) lalu ekspor graf mandiri ke ONNX."""
    import onnx
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(2)
    rnn_run.seed_everything(seed)

    (Xtr_raw, ucapan_tr), (Xva_raw, ucapan_va), _ = data.muat_primer(geser=2, sertakan_uji=False)
    mu = Xtr_raw.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    sd = (Xtr_raw.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)

    Xtr = np.transpose((Xtr_raw - mu) / sd, (0, 2, 1)).copy()
    Xva = np.transpose((Xva_raw - mu) / sd, (0, 2, 1)).copy()
    ytr = (ucapan_tr == "HALO MEJA").astype(np.int64)
    yva = (ucapan_va == "HALO MEJA").astype(np.int64)

    ds_tr = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))

    core = rnn_run._bangun_model(
        sel="gru", hidden=64, dropout=0.3, bidirectional=True, pooling="mean_max", input_dim=64, num_classes=2
    )
    counts = np.bincount(ytr, minlength=2).astype(np.float32)
    w_t = torch.tensor(len(ytr) / (2.0 * np.maximum(counts, 1.0)))
    kriteria = nn.CrossEntropyLoss(weight=w_t)
    opt = torch.optim.AdamW(core.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
    aug_rng = np.random.default_rng(seed + 1000)

    Xva_t = torch.from_numpy(Xva)
    yva_t = torch.from_numpy(yva)
    best_loss, best_state = float("inf"), copy.deepcopy(core.state_dict())

    for ep in range(1, 46):
        core.train()
        for xb, yb in dl_tr:
            xb = rnn_run._augmentasi_batch(xb, aug_rng)
            opt.zero_grad(set_to_none=True)
            loss = kriteria(core(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(core.parameters(), 1.0)
            opt.step()
        sched.step()
        core.eval()
        with torch.no_grad():
            logits_va = core(Xva_t)
            vl = kriteria(logits_va, yva_t).item()
            n_uniq = len(np.unique(logits_va.argmax(dim=1).numpy()))
            skor = vl + (0.25 if n_uniq < 2 and ep < 22 else 0.0)
            if skor < best_loss:
                best_loss = skor
                best_state = copy.deepcopy(core.state_dict())

    core.load_state_dict(best_state)
    core.eval()

    class HaloMejaONNX(nn.Module):
        """Wrapper mandiri: terima Log-Mel (B, 64, 100) mentah -> probabilitas (B, 2)."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mu", torch.from_numpy(mu))
            self.register_buffer("sd", torch.from_numpy(sd))
            self.core = core

        def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
            z = (log_mel - self.mu) / self.sd
            z = z.transpose(1, 2)  # (B, 100, 64)
            return torch.softmax(self.core(z), dim=1)

    wrapper = HaloMejaONNX().eval()
    contoh = torch.from_numpy(Xva_raw[:1].astype(np.float32))
    with torch.no_grad():
        probs_pt = wrapper(torch.from_numpy(Xva_raw.astype(np.float32))).numpy()

    torch.onnx.export(
        wrapper,
        contoh,
        str(ONNX_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["log_mel"],
        output_names=["probabilitas"],
        dynamic_axes={"log_mel": {0: "batch"}, "probabilitas": {0: "batch"}},
        dynamo=False,
    )
    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)
    return Xva_raw.astype(np.float32), ucapan_va, probs_pt


def _benchmark_dan_contoh(
    Xva_raw: np.ndarray,
    ucapan_va: np.ndarray,
    probs_pt: np.ndarray | None,
    seed: int,
) -> dict:
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Inferensi seluruh 30 contoh validasi
    probs_ort = sess.run(["probabilitas"], {"log_mel": Xva_raw})[0]
    p_pos = probs_ort[:, 1]
    pred_bin = (p_pos >= AMBANG).astype(np.int64)
    metrik_va = rnn_run.ukur_pada_ambang(p_pos, ucapan_va, AMBANG)
    max_diff = float(np.max(np.abs(probs_ort - probs_pt))) if probs_pt is not None else None

    # Benchmark latensi 1 klip 1 detik di CPU (20 warmup + 200 ulangan)
    satu = Xva_raw[:1]
    for _ in range(20):
        sess.run(["probabilitas"], {"log_mel": satu})
    waktu_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        sess.run(["probabilitas"], {"log_mel": satu})
        waktu_ms.append((time.perf_counter() - t0) * 1000.0)

    size_bytes = ONNX_PATH.stat().st_size
    size_kb = round(size_bytes / 1024.0, 2)

    # Pilih 5 contoh validasi P08: 2 HALO MEJA, 1 halo teman, 1 meja makan, 1 (diam)
    def _ambil_idx(frasa: str, k: int, urut_skor_tinggi: bool = True) -> list[int]:
        idxs = np.flatnonzero(ucapan_va == frasa)
        order = np.argsort(-p_pos[idxs] if urut_skor_tinggi else p_pos[idxs])
        return [int(idxs[i]) for i in order[:k]]

    idx_pilih = (
        _ambil_idx("HALO MEJA", 2, urut_skor_tinggi=True)
        + _ambil_idx("halo teman", 1, urut_skor_tinggi=False)
        + _ambil_idx("meja makan", 1, urut_skor_tinggi=True)
        + _ambil_idx("(diam)", 1, urut_skor_tinggi=False)
    )

    contoh_list = []
    for idx in idx_pilih:
        skor = float(p_pos[idx])
        keputusan = "HALO MEJA" if skor >= AMBANG else "Bukan"
        label_asli = str(ucapan_va[idx])
        benar = (keputusan == "HALO MEJA") == (label_asli == "HALO MEJA")
        contoh_list.append(
            {
                "indeks_val": idx,
                "peserta": "P08",
                "label_asli": label_asli,
                "kategori": "Target" if label_asli == "HALO MEJA" else ("Latar" if label_asli == "(diam)" else "Pengecoh"),
                "skor_halo_meja": round(skor, 4),
                "ambang": AMBANG,
                "keputusan": keputusan,
                "cocok": bool(benar),
            }
        )

    hasil = {
        "model": "BiGRU (H=64, mean_max, A1/K0)",
        "jalur": "rnn",
        "nim": NIM,
        "seed_ekspor": seed,
        "data_hash": data.sidik_data(),
        "geser": 2,
        "ambang": AMBANG,
        "onnx_path": str(ONNX_PATH.relative_to(AKAR).as_posix()),
        "ukuran_bytes": size_bytes,
        "ukuran_kb": size_kb,
        "latensi_cpu_ms": {
            "mean": round(float(np.mean(waktu_ms)), 3),
            "p50": round(float(np.percentile(waktu_ms, 50)), 3),
            "p95": round(float(np.percentile(waktu_ms, 95)), 3),
            "n_ulangan": len(waktu_ms),
        },
        "max_abs_diff_pt_vs_ort": round(max_diff, 8) if max_diff is not None else None,
        "metrik_validasi_onnx": metrik_va,
        "contoh_inferensi_validasi": contoh_list,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2, help="seed pelatihan untuk ekspor ONNX")
    ap.add_argument("--hanya-inferensi", action="store_true", help="pakai berkas ONNX yang sudah ada")
    a = ap.parse_args()

    if a.hanya_inferensi:
        if not ONNX_PATH.exists():
            raise FileNotFoundError(f"{ONNX_PATH} belum ada; jalankan tanpa --hanya-inferensi dulu.")
        _, (Xva_raw, ucapan_va), _ = data.muat_primer(geser=2, sertakan_uji=False)
        probs_pt = None
    else:
        Xva_raw, ucapan_va, probs_pt = _latih_dan_ekspor_onnx(a.seed)

    hasil = _benchmark_dan_contoh(Xva_raw.astype(np.float32), ucapan_va, probs_pt, a.seed)
    print(json.dumps(hasil, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
