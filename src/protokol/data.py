"""Pemuat data kasus tim 3 — Kata bangun 'Halo Meja'.

Kontrak protokol tim:
    TUGAS = "klasifikasi"
    muat() -> (X_train, y_train, X_val, y_val, X_test, y_test)

Praproses sesuai PROTOKOL.md & kalibrasi sinkronisasi data latih:
- Rekaman 48 kHz mono di-stitch per kondisi dari potongan WAV di data/audio/
  berdasarkan data/audio_index(15).csv dan data/sesi-20261116-150602/label.csv.
- Kalibrasi offset rekaman web +8.0 detik (diestimasi murni pada partisipan latih
  P03..P08 memakai korelasi energi pita suara 300-3500 Hz terhadap label diam,
  tanpa menyentuh partisipan validasi P02 maupun uji P01).
- Resample 48 kHz -> 16 kHz (anti-aliased FFT decimation) pada jendela penuh 2.5 detik.
- Ekstraksi Log-Mel spektrogram 64 pita x 100 frame (win=50ms/800, hop=25ms/400).
- Target biner: 1 = 'HALO MEJA', 0 = selainnya ('halo teman', 'meja makan', '(diam)').
- Split beku pada level partisipan (P01..P08) memakai src.common.split.indeks
  (seed 2026) agar seluruh sampel satu peserta berada di fold yang sama.
"""
from __future__ import annotations

import csv
import wave
from pathlib import Path

import numpy as np

from src.common import manifest, split

TUGAS = "klasifikasi"

AKAR = manifest.AKAR
DATA_DIR = AKAR / "data"
CACHE_PATH = DATA_DIR / ".cache_logmel_64x100.npz"
SR_ASLI = 48000
SR_TARGET = 16000
DURASI_KONDISI_S = 2.5
OFFSET_AUDIO_DETIK = 8.0


def _hz_ke_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_ke_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _buat_mel_filterbank(
    sr: int = SR_TARGET,
    n_fft: int = 400,
    n_mels: int = 64,
    fmin: float = 20.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Bangun matriks filterbank Mel segitiga (n_mels, n_fft // 2 + 1)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_pts = np.linspace(_hz_ke_mel(np.array(fmin)), _hz_ke_mel(np.array(fmax)), n_mels + 2)
    hz_pts = _mel_ke_hz(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if f_c > f_l:
            naik = (fft_freqs - f_l) / (f_c - f_l)
        else:
            naik = np.zeros_like(fft_freqs)
        if f_r > f_c:
            turun = (f_r - fft_freqs) / (f_r - f_c)
        else:
            turun = np.zeros_like(fft_freqs)
        fb[m] = np.maximum(0.0, np.minimum(naik, turun))
        # Normalisasi area Slaney agar energi seimbang di tiap pita
        enorm = 2.0 / max(f_r - f_l, 1e-8)
        fb[m] *= enorm
    return fb


_MEL_FB = _buat_mel_filterbank(sr=SR_TARGET, n_fft=800, n_mels=64, fmin=20.0, fmax=8000.0)
_HANN_WIN = np.hanning(801)[:-1].astype(np.float32)


def _ekstrak_logmel(seg16: np.ndarray) -> np.ndarray:
    """Konversi sinyal 16 kHz (40000 sampel = 2.5 detik) ke Log-Mel (64, 100)."""
    # Pad ekor 400 sampel agar tepat 100 frame dengan hop=400 (25 ms), n_fft=800 (50 ms)
    padded = np.pad(seg16, (0, 400), mode="constant")
    idx = np.arange(100)[:, None] * 400 + np.arange(800)[None, :]
    frames = padded[idx] * _HANN_WIN[None, :]
    spec = np.fft.rfft(frames, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).T.astype(np.float32)  # (401, 100)
    mel = _MEL_FB @ power  # (64, 100)
    return np.log(np.maximum(mel, 1e-10)).astype(np.float32)


def _potong_dan_resample(
    t0: float,
    t1: float,
    chunks: list[dict],
    wavs: dict[str, np.ndarray],
) -> np.ndarray:
    """Gabungkan potongan WAV untuk rentang [t0, t1] dan downsample 48k -> 16k."""
    n_48k = int(round(DURASI_KONDISI_S * SR_ASLI))  # 120000
    seg = np.zeros(n_48k, dtype=np.float32)

    for ch in chunks:
        if ch["t_selesai"] <= t0 or ch["t_mulai"] >= t1:
            continue
        seg_start = max(t0, ch["t_mulai"])
        seg_end = min(t1, ch["t_selesai"])
        c_sr = ch["sr"]
        wav_start = int(round((seg_start - ch["t_mulai"]) * c_sr))
        wav_count = int(round((seg_end - seg_start) * c_sr))
        out_start = int(round((seg_start - t0) * c_sr))

        arr = wavs[ch["berkas"]]
        wav_start = max(0, wav_start)
        potongan = arr[wav_start : wav_start + wav_count]
        n_copy = min(len(potongan), n_48k - out_start)
        if n_copy > 0 and out_start >= 0:
            seg[out_start : out_start + n_copy] = potongan[:n_copy]

    # Zero-phase anti-aliased FFT decimation 48 kHz -> 16 kHz (faktor 3 -> 40000 sampel)
    n_16k = int(round(DURASI_KONDISI_S * SR_TARGET))  # 40000
    fft_seg = np.fft.rfft(seg)
    seg16 = np.fft.irfft(fft_seg[: n_16k // 2 + 1], n=n_16k) / (SR_ASLI / SR_TARGET)
    return seg16.astype(np.float32)


def _pilih_window_1detik(seg16: np.ndarray, ucapan: str) -> np.ndarray:
    """Buang 1 detik pertama lalu ambil window 1 detik sesuai PROTOKOL.md."""
    sisa = seg16[SR_TARGET:]  # 1.5 detik = 24000 sampel
    if ucapan.strip() == "(diam)":
        # Ambil tepat di bagian tengah 1.5 detik -> [4000 : 20000]
        awal = (len(sisa) - SR_TARGET) // 2
        return sisa[awal : awal + SR_TARGET]

    # Hitung energi jangka pendek (window 50 ms = 800 sampel, hop 10 ms = 160 sampel)
    win_e = 800
    hop_e = 160
    n_frame = 1 + (len(sisa) - win_e) // hop_e
    idx = np.arange(n_frame)[:, None] * hop_e + np.arange(win_e)[None, :]
    energi = np.mean(sisa[idx] ** 2, axis=1)
    pusat = int(np.argmax(energi)) * hop_e + win_e // 2
    awal = int(np.clip(pusat - SR_TARGET // 2, 0, len(sisa) - SR_TARGET))
    return sisa[awal : awal + SR_TARGET]


def _muat_atau_ekstrak() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Muat cache fitur Log-Mel jika sidik data cocok, atau ekstrak ulang dari WAV."""
    manifest.baca()
    cache_key = manifest.data_hash(b"logmel_64x100_v2_offset8s")

    if CACHE_PATH.exists():
        with np.load(CACHE_PATH, allow_pickle=False) as z:
            if str(z["cache_key"]) == cache_key:
                return (
                    z["X"].astype(np.float32),
                    z["y"].astype(np.int64),
                    z["partisipan"],
                    z["ucapan"],
                    z["kipas"].astype(np.int64),
                )

    idx_path = DATA_DIR / "audio_index(15).csv"
    lbl_path = DATA_DIR / "sesi-20261116-150602" / "label.csv"

    chunks = []
    wavs: dict[str, np.ndarray] = {}
    with idx_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sr = int(r["sample_rate"])
            n_sampel = int(r["jumlah_sampel"])
            t_mulai = float(r["t_mulai_host"])
            berkas = r["berkas"]
            chunks.append(
                {
                    "berkas": berkas,
                    "t_mulai": t_mulai,
                    "t_selesai": t_mulai + n_sampel / sr,
                    "sr": sr,
                }
            )
            with wave.open(str(DATA_DIR / "audio" / berkas), "rb") as w:
                raw = w.readframes(w.getnframes())
            wavs[berkas] = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    fitur_list, y_list, part_list, ucap_list, kipas_list = [], [], [], [], []
    with lbl_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            t0 = float(r["t_mulai_host"]) + OFFSET_AUDIO_DETIK
            t1 = float(r["t_selesai_host"]) + OFFSET_AUDIO_DETIK
            ucapan = r["ucapan"].strip()
            seg16 = _potong_dan_resample(t0, t1, chunks, wavs)
            logmel = _ekstrak_logmel(seg16)

            fitur_list.append(logmel)
            y_list.append(1 if ucapan == "HALO MEJA" else 0)
            part_list.append(r["partisipan"].strip())
            ucap_list.append(ucapan)
            kipas_list.append(int(r["kipas"]))

    X = np.stack(fitur_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    partisipan = np.asarray(part_list)
    ucapan_arr = np.asarray(ucap_list)
    kipas = np.asarray(kipas_list, dtype=np.int64)

    np.savez_compressed(
        CACHE_PATH,
        cache_key=np.array(cache_key),
        X=X,
        y=y,
        partisipan=partisipan,
        ucapan=ucapan_arr,
        kipas=kipas,
    )
    return X, y, partisipan, ucapan_arr, kipas


def _mask_split(partisipan: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Split deterministik level partisipan (6 latih / 1 val / 1 uji) via split.indeks."""
    peserta = np.array(sorted(set(partisipan.tolist())))
    idx_rem, idx_test_p = split.indeks(len(peserta), porsi_val=0.1, seed=split.SEED_SPLIT)
    idx_tr_p, idx_va_p = split.indeks(len(idx_rem), porsi_val=0.1, seed=split.SEED_SPLIT)

    p_tr = sorted(peserta[idx_rem[idx_tr_p]].tolist())
    p_va = sorted(peserta[idx_rem[idx_va_p]].tolist())
    p_te = sorted(peserta[idx_test_p].tolist())

    m_tr = np.isin(partisipan, p_tr)
    m_va = np.isin(partisipan, p_va)
    m_te = np.isin(partisipan, p_te)
    info = {"train": p_tr, "val": p_va, "test": p_te}
    return m_tr, m_va, m_te, info


def info_split() -> dict:
    """Kembalikan metadata partisipan, ucapan, dan kipas untuk analisis & laporan."""
    _, y, partisipan, ucapan, kipas = _muat_atau_ekstrak()
    m_tr, m_va, m_te, info = _mask_split(partisipan)
    return {
        "partisipan": info,
        "ukuran": {"train": int(m_tr.sum()), "val": int(m_va.sum()), "test": int(m_te.sum())},
        "positif": {"train": int(y[m_tr].sum()), "val": int(y[m_va].sum()), "test": int(y[m_te].sum())},
        "val_ucapan": ucapan[m_va],
        "val_kipas": kipas[m_va],
        "val_y": y[m_va],
    }


def muat():
    """Kembalikan (X_train, y_train, X_val, y_val, X_test, y_test) bentuk (N, 64, 100)."""
    X, y, partisipan, _, _ = _muat_atau_ekstrak()
    m_tr, m_va, m_te, _ = _mask_split(partisipan)
    return X[m_tr], y[m_tr], X[m_va], y[m_va], X[m_te], y[m_te]
