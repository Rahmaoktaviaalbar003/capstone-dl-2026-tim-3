"""Pemuat data kasus tim 3 (Kata bangun 'Halo Meja') dari rekaman asli di ``data/``."""
from __future__ import annotations

import csv
import io
import math
import tarfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from src.common import manifest, split

TUGAS = "klasifikasi"

AKAR = manifest.AKAR
SESI_TAR = AKAR / "data" / "tim03_sesi-20261116-150602.tar.gz"
WEB_TAR = AKAR / "data" / "tim03_web-20261116-150607-e313.tar"
CACHE_NPZ = AKAR / "data" / "cache_tim03_logmel64.npz"

SR_TARGET = 16000
N_MELS = 64
N_FFT = 400
HOP_LENGTH = 160
N_FRAMES = 100
CACHE_VERSI = 1


def _hz_ke_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_ke_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _buat_filterbank_mel(
    sr: int = SR_TARGET,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Bangun matriks filterbank Mel segitiga bentuk (n_mels, n_fft // 2 + 1)."""
    if fmax is None:
        fmax = sr / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)

    mel_pts = np.linspace(float(_hz_ke_mel(fmin)), float(_hz_ke_mel(fmax)), n_mels + 2)
    hz_pts = _mel_ke_hz(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_kiri, f_tengah, f_kanan = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        naik = (fft_freqs - f_kiri) / max(f_tengah - f_kiri, 1e-8)
        turun = (f_kanan - fft_freqs) / max(f_kanan - f_tengah, 1e-8)
        fb[m] = np.maximum(0.0, np.minimum(naik, turun))
        # Normalisasi area (Slaney-style) agar energi antar pita seimbang
        enorm = 2.0 / max(f_kanan - f_kiri, 1e-8)
        fb[m] *= enorm
    return fb


def _log_mel_64(audio_1s: np.ndarray, mel_fb: np.ndarray) -> np.ndarray:
    """Hitung spektrogram Log-mel 64 pita x 100 frame dari audio 1 detik (16 kHz)."""
    pad = N_FFT // 2
    y = np.pad(audio_1s.astype(np.float32), (pad, pad), mode="reflect")
    win = np.hanning(N_FFT).astype(np.float32)
    n_avail = (len(y) - N_FFT) // HOP_LENGTH + 1
    idx = np.arange(N_FFT)[None, :] + (np.arange(n_avail) * HOP_LENGTH)[:, None]
    frames = y[idx] * win[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).T  # (n_freqs, n_avail)
    mel_spec = mel_fb @ power
    log_mel = np.log(np.maximum(mel_spec, 1e-10)).astype(np.float32)
    if log_mel.shape[1] >= N_FRAMES:
        return log_mel[:, :N_FRAMES]
    pad_t = N_FRAMES - log_mel.shape[1]
    return np.pad(log_mel, ((0, 0), (0, pad_t)), mode="edge")


def _ambil_potongan(
    chunks: list[tuple[float, int, np.ndarray]],
    t_mulai: float,
    t_selesai: float,
) -> tuple[np.ndarray, int]:
    """Ambil segmen audio mono dari gabungan potongan WAV berdasarkan timestamp host."""
    sr = chunks[0][1]
    n_sampel = max(1, int(round((t_selesai - t_mulai) * sr)))
    out = np.zeros(n_sampel, dtype=np.float32)
    for cs, csr, pcm in chunks:
        ce = cs + len(pcm) / csr
        if ce <= t_mulai or cs >= t_selesai:
            continue
        ov_s = max(t_mulai, cs)
        ov_e = min(t_selesai, ce)
        dst_s = int(round((ov_s - t_mulai) * sr))
        src_s = int(round((ov_s - cs) * sr))
        ln = min(int(round((ov_e - ov_s) * sr)), n_sampel - dst_s, len(pcm) - src_s)
        if ln > 0:
            out[dst_s : dst_s + ln] = pcm[src_s : src_s + ln]
    return out, sr


def _ekstrak_window_1s(audio_16k: np.ndarray, is_diam: bool) -> np.ndarray:
    """Sesuai PROTOKOL.md: buang 1 detik pertama, ambil 1 detik di sekitar puncak energi (tengah untuk diam)."""
    sisa = audio_16k[SR_TARGET:]
    if len(sisa) < SR_TARGET:
        sisa = np.pad(sisa, (0, SR_TARGET - len(sisa)), mode="constant")

    if is_diam:
        awal = (len(sisa) - SR_TARGET) // 2
        return sisa[awal : awal + SR_TARGET]

    # Hitung energi jangka pendek (frame 50 ms, langkah 10 ms) untuk mencari puncak suara
    win_len = int(0.05 * SR_TARGET)  # 800 sampel
    hop = int(0.01 * SR_TARGET)      # 160 sampel
    if len(sisa) <= win_len:
        pusat = len(sisa) // 2
    else:
        energi = np.convolve(sisa ** 2, np.ones(win_len, dtype=np.float32), mode="valid")[::hop]
        pusat = int(np.argmax(energi)) * hop + win_len // 2

    awal = max(0, min(pusat - SR_TARGET // 2, len(sisa) - SR_TARGET))
    return sisa[awal : awal + SR_TARGET]


def _bangun_dan_simpan_cache() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not SESI_TAR.exists() or not WEB_TAR.exists():
        raise FileNotFoundError(
            f"Berkas dataset tidak ditemukan di {AKAR / 'data'}: "
            f"{SESI_TAR.name} dan {WEB_TAR.name} wajib ada."
        )

    with tarfile.open(SESI_TAR, "r:gz") as ts:
        f_lbl = ts.extractfile("sesi-20261116-150602/label.csv")
        labels = list(csv.DictReader(io.TextIOWrapper(f_lbl, encoding="utf-8")))

    with tarfile.open(WEB_TAR, "r:") as tw:
        # audio_index.csv bisa muncul beberapa kali di tar; ambil entri terakhir yang paling lengkap
        m_idx = [m for m in tw.getmembers() if m.name == "audio_index.csv"][-1]
        aidx = list(csv.DictReader(io.TextIOWrapper(tw.extractfile(m_idx), encoding="utf-8")))
        chunks: list[tuple[float, int, np.ndarray]] = []
        for row in aidx:
            with wave.open(tw.extractfile("audio/" + row["berkas"]), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            chunks.append((float(row["t_mulai_host"]), sr, pcm))

    mel_fb = _buat_filterbank_mel()
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    p_list: list[str] = []

    for row in labels:
        seg, sr_asal = _ambil_potongan(chunks, float(row["t_mulai_host"]), float(row["t_selesai_host"]))
        if sr_asal != SR_TARGET:
            g = math.gcd(SR_TARGET, sr_asal)
            audio_16k = resample_poly(seg, SR_TARGET // g, sr_asal // g).astype(np.float32)
        else:
            audio_16k = seg

        ucapan = row["ucapan"].strip()
        win_1s = _ekstrak_window_1s(audio_16k, is_diam=(ucapan == "(diam)"))
        X_list.append(_log_mel_64(win_1s, mel_fb))
        y_list.append(1 if ucapan == "HALO MEJA" else 0)
        p_list.append(row["partisipan"].strip())

    X = np.stack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    partisipan = np.asarray(p_list)

    CACHE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_NPZ, X=X, y=y, partisipan=partisipan, versi=np.array([CACHE_VERSI]))
    return X, y, partisipan


def _muat_semua() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if CACHE_NPZ.exists():
        d = np.load(CACHE_NPZ, allow_pickle=False)
        if "versi" in d and int(d["versi"][0]) == CACHE_VERSI:
            return d["X"], d["y"], d["partisipan"]
    return _bangun_dan_simpan_cache()


def muat():
    """Kembalikan (X_train, y_train, X_val, y_val, X_test, y_test) dengan split berbasis peserta."""
    X, y, partisipan = _muat_semua()

    unik_peserta = np.sort(np.unique(partisipan))
    rng = np.random.default_rng(split.SEED_SPLIT)
    urutan = rng.permutation(unik_peserta)

    # 8 peserta: 5 latih (160), 1 validasi (32), 2 uji (64)
    p_train = set(urutan[:5].tolist())
    p_val = set(urutan[5:6].tolist())
    p_test = set(urutan[6:8].tolist())

    m_tr = np.isin(partisipan, list(p_train))
    m_va = np.isin(partisipan, list(p_val))
    m_te = np.isin(partisipan, list(p_test))

    return X[m_tr], y[m_tr], X[m_va], y[m_va], X[m_te], y[m_te]
