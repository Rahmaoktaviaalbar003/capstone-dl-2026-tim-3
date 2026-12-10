"""Pemuat data kasus tim 3 (Kata bangun 'Halo Meja') dari rekaman asli di ``data/``."""
from __future__ import annotations

import csv
import io
import math
import tarfile
import wave
from pathlib import Path

import numpy as np

try:
    from scipy.signal import butter as _butter, filtfilt as _filtfilt, resample_poly as _resample_poly
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False

from src.common import manifest, split

TUGAS = "klasifikasi"
PITA_MEL = 64
MARGIN_DETIK = 0.25
CUPLIKAN = 2
LAJU_SIMULASI = 16_000

AKAR = manifest.AKAR
SESI_TAR = AKAR / "data" / "tim03_sesi-20261116-150602.tar.gz"
WEB_TAR = AKAR / "data" / "tim03_web-20261116-150607-e313.tar"
CACHE_NPZ = AKAR / "data" / "cache_tim03_logmel64.npz"

SR_TARGET = 16000
N_MELS = 64
N_FFT = 400
HOP_LENGTH = 160
N_FRAMES = 100
CACHE_VERSI = 2

PESERTA_LATIH = ("P04", "P05", "P06", "P07", "P08")
PESERTA_VAL = ("P03",)
PESERTA_UJI = ("P01", "P02")
GESER_KONDISI = 2
MARJIN_AWAL_GESER = 1.0
MARJIN_AKHIR_GESER = 1.5
FRASA_PENGECOH = ("halo teman", "meja makan")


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


def _resample(sig: np.ndarray, sr_asal: int, sr_tujuan: int) -> np.ndarray:
    """Resample sinyal dari sr_asal ke sr_tujuan menggunakan scipy bila tersedia."""
    if sr_asal == sr_tujuan:
        return sig
    if _HAVE_SCIPY:
        g = math.gcd(sr_tujuan, sr_asal)
        return _resample_poly(sig, sr_tujuan // g, sr_asal // g).astype(np.float32)
    # Fallback: FFT decimation (zero-phase, anti-aliased)
    n_tujuan = int(round(len(sig) * sr_tujuan / sr_asal))
    fft_sig = np.fft.rfft(sig)
    return np.fft.irfft(fft_sig[: n_tujuan // 2 + 1], n=n_tujuan).astype(np.float32) / (sr_asal / sr_tujuan)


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


def _filter_pita_suara(audio_16k: np.ndarray, f_lo: float = 300.0, f_hi: float = 3500.0) -> np.ndarray:
    """Filter bandpass 300-3500 Hz untuk meredam derau kipas frekuensi rendah."""
    sig = np.asarray(audio_16k, dtype=np.float32)
    if len(sig) < 16:
        return sig
    if _HAVE_SCIPY:
        nyq = 0.5 * SR_TARGET
        b, a = _butter(4, [f_lo / nyq, f_hi / nyq], btype="band")
        return _filtfilt(b, a, sig).astype(np.float32)
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / SR_TARGET)
    spec = np.fft.rfft(sig)
    spec[(freqs < f_lo) | (freqs > f_hi)] = 0.0
    return np.fft.irfft(spec, n=len(sig)).astype(np.float32)


def _ekstrak_window_1s(audio_16k: np.ndarray, is_diam: bool) -> np.ndarray:
    """Mode Sprint 1 (sebelum koreksi): buang 1 detik pertama, puncak energi mentah."""
    sisa = audio_16k[SR_TARGET:]
    if len(sisa) < SR_TARGET:
        sisa = np.pad(sisa, (0, SR_TARGET - len(sisa)), mode="constant")

    if is_diam:
        awal = (len(sisa) - SR_TARGET) // 2
        return sisa[awal : awal + SR_TARGET]

    win_len = int(0.05 * SR_TARGET)  # 800 sampel
    hop = int(0.01 * SR_TARGET)      # 160 sampel
    if len(sisa) <= win_len:
        pusat = len(sisa) // 2
    else:
        energi = np.convolve(sisa ** 2, np.ones(win_len, dtype=np.float32), mode="valid")[::hop]
        pusat = int(np.argmax(energi)) * hop + win_len // 2

    awal = max(0, min(pusat - SR_TARGET // 2, len(sisa) - SR_TARGET))
    return sisa[awal : awal + SR_TARGET]


def _ekstrak_window_peristiwa_ucapan(audio_16k: np.ndarray) -> np.ndarray:
    """Mode Sprint 2 (koreksi): ambil 1 detik di sekitar puncak energi pita suara 300-3500 Hz."""
    sisa = audio_16k
    if len(sisa) < SR_TARGET:
        sisa = np.pad(sisa, (0, SR_TARGET - len(sisa)), mode="constant")

    band = _filter_pita_suara(sisa)
    win_len = int(0.05 * SR_TARGET)  # 800 sampel
    hop = int(0.01 * SR_TARGET)      # 160 sampel
    if len(band) <= win_len:
        pusat = len(band) // 2
    else:
        energi = np.convolve(band ** 2, np.ones(win_len, dtype=np.float32), mode="valid")[::hop]
        pusat = int(np.argmax(energi)) * hop + win_len // 2

    awal = max(0, min(pusat - SR_TARGET // 2, len(sisa) - SR_TARGET))
    return sisa[awal : awal + SR_TARGET]


def _ekstrak_dari_arsip(geser: int, koreksi_peristiwa: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not SESI_TAR.exists() or not WEB_TAR.exists():
        raise FileNotFoundError(
            f"Berkas dataset tidak ditemukan di {AKAR / 'data'}: "
            f"{SESI_TAR.name} dan {WEB_TAR.name} wajib ada."
        )

    with tarfile.open(SESI_TAR, "r:gz") as ts:
        f_lbl = ts.extractfile("sesi-20261116-150602/label.csv")
        labels = list(csv.DictReader(io.TextIOWrapper(f_lbl, encoding="utf-8")))

    mel_fb = _buat_filterbank_mel()
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    p_list: list[str] = []
    u_list: list[str] = []

    blok_per_p: dict[str, list[dict[str, str]]] = {}
    for row in labels:
        blok_per_p.setdefault(row["partisipan"].strip(), []).append(row)

    with tarfile.open(WEB_TAR, "r:") as tw:
        # audio_index.csv bisa muncul beberapa kali di tar; ambil yang paling akhir
        m_idx = [m for m in tw.getmembers() if m.name == "audio_index.csv"][-1]
        aidx = list(csv.DictReader(io.TextIOWrapper(tw.extractfile(m_idx), encoding="utf-8")))
        chunks: list[tuple[float, int, np.ndarray]] = []
        for row in aidx:
            with wave.open(tw.extractfile("audio/" + row["berkas"]), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            chunks.append((float(row["t_mulai_host"]), sr, pcm))

        for p_id, rows_p in blok_per_p.items():
            batas = len(rows_p) - geser if geser > 0 else len(rows_p)
            for i in range(batas):
                row_lbl = rows_p[i]
                row_aud = rows_p[i + geser]
                t_s = float(row_aud["t_mulai_host"]) + (MARJIN_AWAL_GESER if koreksi_peristiwa else 0.0)
                t_e = float(row_aud["t_selesai_host"]) + (MARJIN_AKHIR_GESER if koreksi_peristiwa else 0.0)
                seg, sr_asal = _ambil_potongan(chunks, t_s, t_e)
                audio_16k = _resample(seg, sr_asal, SR_TARGET)
                ucapan = row_lbl["ucapan"].strip()
                if koreksi_peristiwa:
                    win_1s = _ekstrak_window_peristiwa_ucapan(audio_16k)
                else:
                    win_1s = _ekstrak_window_1s(audio_16k, is_diam=(ucapan == "(diam)"))
                X_list.append(_log_mel_64(win_1s, mel_fb))
                y_list.append(1 if ucapan == "HALO MEJA" else 0)
                p_list.append(p_id)
                u_list.append(ucapan)

    X = np.stack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    partisipan = np.asarray(p_list)
    ucapan_arr = np.asarray(u_list)
    return X, y, partisipan, ucapan_arr


def _bangun_dan_simpan_cache() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y, partisipan, ucapan = _ekstrak_dari_arsip(geser=GESER_KONDISI, koreksi_peristiwa=True)
    CACHE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_NPZ, X=X, y=y, partisipan=partisipan, ucapan=ucapan, versi=np.array([CACHE_VERSI]))
    return X, y, partisipan, ucapan


def _muat_semua() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if CACHE_NPZ.exists():
        d = np.load(CACHE_NPZ, allow_pickle=False)
        if "versi" in d and int(d["versi"][0]) == CACHE_VERSI and "ucapan" in d:
            return d["X"], d["y"], d["partisipan"], d["ucapan"]
    return _bangun_dan_simpan_cache()


def _mask_split(partisipan: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m_tr = np.isin(partisipan, list(PESERTA_LATIH))
    m_va = np.isin(partisipan, list(PESERTA_VAL))
    m_te = np.isin(partisipan, list(PESERTA_UJI))
    if (m_tr & m_va).any() or (m_tr & m_te).any() or (m_va & m_te).any():
        raise RuntimeError("Grup latih, validasi, dan uji harus saling lepas.")
    return m_tr, m_va, m_te


def muat() -> tuple:
    """Kembalikan (X_train, y_train, X_val, y_val, X_test, y_test) dari rekaman primer.

    Koreksi Sprint 2 (L2): geser +2 per partisipan + peristiwa ucapan bandpass 300-3500 Hz.
    Split eksplisit: latih P04-P08 (150) / validasi P03 (30) / uji P01-P02 (60).
    """
    X, y, partisipan, _ = _muat_semua()
    m_tr, m_va, m_te = _mask_split(partisipan)
    return X[m_tr], y[m_tr], X[m_va], y[m_va], X[m_te], y[m_te]


def muat_meta() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kembalikan label teks ucapan (ucapan_train, ucapan_val, ucapan_test) selaras muat()."""
    _, _, partisipan, ucapan = _muat_semua()
    m_tr, m_va, m_te = _mask_split(partisipan)
    return ucapan[m_tr], ucapan[m_va], ucapan[m_te]


def muat_sebelum_koreksi() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kembalikan (X_tr, y_tr, X_va, y_va, ucapan_tr, ucapan_va) protokol Sprint 1 pada split P04-P08 / P03."""
    cache_lama = AKAR / "data" / "cache_tim03_logmel64_sebelum.npz"
    if cache_lama.exists():
        d = np.load(cache_lama, allow_pickle=False)
        X, y, partisipan, ucapan = d["X"], d["y"], d["partisipan"], d["ucapan"]
    else:
        X, y, partisipan, ucapan = _ekstrak_dari_arsip(geser=0, koreksi_peristiwa=False)
        cache_lama.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_lama, X=X, y=y, partisipan=partisipan, ucapan=ucapan)
    m_tr, m_va, _ = _mask_split(partisipan)
    return X[m_tr], y[m_tr], X[m_va], y[m_va], ucapan[m_tr], ucapan[m_va]


def hitung_metrik_sprint2(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
    ucapan: np.ndarray | None = None,
    detik_per_sampel: float = 1.0,
) -> dict[str, float]:
    """Hitung metrik kasus Tim 3: recall Halo Meja, salah picu pengecoh, salah picu latar, dan FAH kondisi."""
    y_t = np.asarray(y_true_bin, dtype=np.int64).ravel()
    y_p = np.asarray(y_pred_bin, dtype=np.int64).ravel()
    acc = float((y_t == y_p).mean())
    f1_list = []
    for c in (0, 1):
        tp = int(((y_p == c) & (y_t == c)).sum())
        fp = int(((y_p == c) & (y_t != c)).sum())
        fn = int(((y_p != c) & (y_t == c)).sum())
        f1_list.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    tp1 = int(((y_p == 1) & (y_t == 1)).sum())
    fn1 = int(((y_p == 0) & (y_t == 1)).sum())
    fp1 = int(((y_p == 1) & (y_t == 0)).sum())
    n_neg = int((y_t == 0).sum())
    jam_neg = n_neg * detik_per_sampel / 3600.0
    out: dict[str, float] = {
        "acc": acc,
        "macro_f1": float(np.mean(f1_list)),
        "recall": tp1 / (tp1 + fn1) if (tp1 + fn1) > 0 else 0.0,
        "fpr": fp1 / n_neg if n_neg > 0 else 0.0,
        "fah": fp1 / jam_neg if jam_neg > 0 else 0.0,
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
        out.update({
            "fp_pengecoh": fp_peng,
            "n_pengecoh": n_peng,
            "salah_picu_pengecoh": (fp_peng / n_peng) if n_peng > 0 else 0.0,
            "fp_latar": fp_lat,
            "n_latar": n_lat,
            "salah_picu_latar": (fp_lat / n_lat) if n_lat > 0 else 0.0,
        })
    return out


# ---------------------------------------------------------------------------
# Fungsi-fungsi pendukung untuk data simulasi (meja.py / sesi sintetis)
# ---------------------------------------------------------------------------

def _baris(arsip: tarfile.TarFile, nama: str) -> list[dict[str, str]]:
    berkas = arsip.extractfile(nama)
    if berkas is None:
        raise ValueError(f"{nama} harus berupa berkas CSV.")
    with io.TextIOWrapper(berkas, encoding="utf-8-sig", newline="") as teks:
        return list(csv.DictReader(teks))


def _audio_sim(buka_wav, indeks, mulai, laju, jumlah_sampel):
    """Baca audio berdasarkan waktu host, termasuk saat melintasi batas WAV."""
    sinyal = np.zeros(jumlah_sampel, dtype=np.float32)
    terisi = np.zeros(len(sinyal), dtype=bool)

    for baris in indeks:
        offset = round((float(baris["t_mulai_host"]) - mulai) * laju)
        awal = max(0, offset)
        akhir = min(len(sinyal), offset + int(baris["jumlah_sampel"]))
        if awal >= akhir:
            continue

        with buka_wav(baris["berkas"]) as berkas, wave.open(berkas) as wav:
            format_wav = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
            if format_wav != (1, 2, laju):
                raise ValueError("WAV harus PCM mono 16-bit dengan laju sesuai indeks.")
            wav.setpos(awal - offset)
            pcm = np.frombuffer(wav.readframes(akhir - awal), dtype="<i2")

        akhir_baca = awal + len(pcm)
        sinyal[awal:akhir_baca] = pcm / 32768.0
        terisi[awal:akhir_baca] = True

    kosong = np.flatnonzero(~terisi)
    if len(kosong) > round(laju * 0.01) or not terisi[0] or not terisi[-1]:
        raise ValueError(f"Rekaman audio tidak lengkap pada t_host {mulai:.4f}.")
    if len(kosong):
        ada = np.flatnonzero(terisi)
        sinyal[kosong] = np.interp(kosong, ada, sinyal[ada])
    return sinyal


def _log_mel_sim(audio: np.ndarray, laju: int) -> np.ndarray:
    panjang = round(0.025 * laju)
    hop = round(0.010 * laju)
    n_fft = 1 << (panjang - 1).bit_length()
    frame = np.lib.stride_tricks.sliding_window_view(audio, panjang, axis=-1)
    daya = np.abs(np.fft.rfft(frame[:, ::hop] * np.hanning(panjang), n=n_fft)) ** 2

    batas_mel = 2595 * np.log10(1 + np.array([80, min(8000, laju / 2)]) / 700)
    titik = 700 * (10 ** (np.linspace(*batas_mel, PITA_MEL + 2) / 2595) - 1)
    frekuensi = np.fft.rfftfreq(n_fft, 1 / laju)
    naik = (frekuensi - titik[:-2, None]) / np.diff(titik)[:-1, None]
    turun = (titik[2:, None] - frekuensi) / np.diff(titik)[1:, None]
    filter_mel = np.maximum(0, np.minimum(naik, turun))
    return np.log(np.maximum(daya @ filter_mel.T, 1e-10)).transpose(0, 2, 1)


def potong_jendela(sinyal: np.ndarray, diam: bool) -> np.ndarray:
    """Ambil klip satu detik dari audio yang sudah dibuang detik pertamanya."""
    if len(sinyal) < LAJU_SIMULASI:
        raise ValueError("Audio yang tersisa harus minimal satu detik.")

    awal_maks = len(sinyal) - LAJU_SIMULASI
    if diam:
        awal = awal_maks // 2
    else:
        panjang = round(0.025 * LAJU_SIMULASI)
        kumulatif = np.r_[0.0, np.cumsum(sinyal.astype(np.float64) ** 2)]
        energi = kumulatif[panjang:] - kumulatif[:-panjang]
        puncak = int(np.argmax(energi)) + panjang // 2
        awal = int(np.clip(puncak - LAJU_SIMULASI // 2, 0, awal_maks))
    return sinyal[awal:awal + LAJU_SIMULASI]


def indeks_grup(grup: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bagi partisipan atau tanggal ke split latih, validasi, dan uji."""
    ids, anggota = np.unique(grup, return_inverse=True)
    if len(ids) < 3 or any(not identitas.strip() for identitas in ids):
        raise ValueError("Diperlukan minimal tiga grup dengan ID yang terisi.")

    sisa, uji = split.indeks(len(ids), porsi_val=0.25)
    latih, val = split.indeks(len(sisa), porsi_val=1 / 3)
    indeks_latih = np.flatnonzero(np.isin(anggota, sisa[latih]))
    indeks_val   = np.flatnonzero(np.isin(anggota, sisa[val]))
    indeks_uji   = np.flatnonzero(np.isin(anggota, uji))
    bagian = (indeks_latih, indeks_val, indeks_uji)
    a, b, c = (set(anggota[idx]) for idx in bagian)
    if a & b or a & c or b & c:
        raise RuntimeError("Grup latih, validasi, dan uji harus saling lepas.")
    return bagian


def _baca_klip_simulasi(sesi: Path, baris: dict[str, str]) -> np.ndarray:
    """Baca klip satu detik yang sudah dipotong oleh meja.py."""
    jalur = sesi / baris["berkas_klip"]
    with wave.open(str(jalur), "rb") as wav:
        format_wav = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
        if format_wav != (1, 2, LAJU_SIMULASI) or wav.getnframes() != LAJU_SIMULASI:
            raise ValueError("Klip harus PCM mono 16-bit, 16 kHz, tepat satu detik.")
        pcm = np.frombuffer(wav.readframes(LAJU_SIMULASI), dtype="<i2")

    if pcm.size != LAJU_SIMULASI:
        raise ValueError("Data klip WAV tidak lengkap.")
    return pcm.astype(np.float32) / 32768.0


def _muat_simulasi(sesi: Path):
    with (sesi / "label.csv").open(encoding="utf-8-sig", newline="") as berkas:
        pembaca = csv.DictReader(berkas)
        pakai_klip = "berkas_klip" in (pembaca.fieldnames or [])
        label = list(pembaca)
    if not label:
        raise ValueError("label.csv tidak berisi kondisi.")

    if not pakai_klip:
        with (sesi / "audio_index.csv").open(encoding="utf-8-sig", newline="") as berkas:
            indeks = sorted(csv.DictReader(berkas), key=lambda r: float(r["t_mulai_host"]))
        if {int(r["sample_rate"]) for r in indeks} != {LAJU_SIMULASI}:
            raise ValueError("Indeks audio simulasi harus memuat WAV 16 kHz.")

    def buka_wav(nama):
        return (sesi / "audio" / Path(nama).name).open("rb")

    fitur = []
    for baris in label:
        try:
            if pakai_klip:
                jendela = _baca_klip_simulasi(sesi, baris)
            else:
                mulai = float(baris["t_mulai_host"]) + 1.0
                durasi = float(baris["t_selesai_host"]) - mulai
                jumlah = round(durasi * LAJU_SIMULASI)
                if jumlah < LAJU_SIMULASI:
                    raise ValueError("Audio setelah detik pertama kurang dari satu detik.")
                audio = _audio_sim(buka_wav, indeks, mulai, LAJU_SIMULASI, jumlah)
                diam = baris["ucapan"].strip().casefold() == "(diam)"
                jendela = potong_jendela(audio, diam)
        except (OSError, ValueError, EOFError, wave.Error) as galat:
            identitas = baris.get("kondisi", baris.get("no", "?"))
            raise ValueError(f"Kondisi {identitas}: {galat}") from galat

        fitur.append(_log_mel_sim(jendela[None], LAJU_SIMULASI))

    X = np.asarray(fitur, dtype=np.float32)
    y = np.array(
        [r["ucapan"].strip().casefold() == "halo meja" for r in label],
        dtype=np.int64,
    )
    latih, val, uji = indeks_grup([r["partisipan"].strip() for r in label])
    mean = X[latih].mean(axis=(0, 1, 3), keepdims=True)
    std  = X[latih].std(axis=(0, 1, 3), keepdims=True).clip(min=1e-6)
    X = (X - mean) / std
    return X[latih], y[latih], X[val], y[val], X[uji], y[uji]


def muat_arsip():
    """Alias ke muat() untuk kompatibilitas — membaca arsip primer yang sama."""
    return muat()


def sweep_ambang_prob(
    prob_pos: np.ndarray,
    y_true_bin: np.ndarray,
    ucapan: np.ndarray,
    thresholds: list[float] | None = None,
    target_pengecoh: float = 0.40,
) -> tuple[list[dict], dict]:
    """Sapu ambang probabilitas kelas 1 pada validasi dan pilih ambang terbaik."""
    if thresholds is None:
        thresholds = [0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90]
    kurva = []
    p = np.asarray(prob_pos, dtype=np.float64).ravel()
    y_t = np.asarray(y_true_bin, dtype=np.int64).ravel()
    for thr in thresholds:
        pred = (p >= float(thr)).astype(np.int64)
        m = hitung_metrik_sprint2(y_t, pred, ucapan=ucapan, detik_per_sampel=1.0)
        kurva.append({
            "threshold": round(float(thr), 2),
            "val_recall": round(m["recall"], 4),
            "val_salah_picu_pengecoh": round(m["salah_picu_pengecoh"], 4),
            "val_fp_pengecoh": int(m["fp_pengecoh"]),
            "val_n_pengecoh": int(m["n_pengecoh"]),
            "val_salah_picu_latar": round(m["salah_picu_latar"], 4),
            "val_acc": round(m["acc"], 4),
            "val_macro_f1": round(m["macro_f1"], 4),
            "val_fah": round(m["fah"], 2),
        })
    memenuhi = [r for r in kurva if r["val_salah_picu_pengecoh"] <= target_pengecoh]
    kandidat = memenuhi if memenuhi else kurva
    terbaik = max(
        kandidat,
        key=lambda r: (r["val_recall"], r["val_macro_f1"], -r["val_salah_picu_pengecoh"], r["val_acc"]),
    )
    return kurva, terbaik


def ukur_onnx_cpu(
    model,
    dummy_shape: tuple[int, ...],
    out_onnx_path: Path,
    n_warmup: int = 10,
    n_runs: int = 50,
) -> dict[str, float | str]:
    """Ekspor model PyTorch ke ONNX (CPU 1 thread) dan ukur ukuran (KB) serta latensi (ms)."""
    import copy
    import time
    import torch

    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {"error": f"onnxruntime belum terpasang ({exc})"}

    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(*dummy_shape, dtype=torch.float32)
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
        # Fallback: ukur ukuran state_dict & latensi inferensi CPU 1-thread PyTorch
        tmp_pt = out_onnx_path.with_suffix(".pt")
        torch.save(model_cpu.state_dict(), tmp_pt)
        pt_kb = round(tmp_pt.stat().st_size / 1024.0, 2)
        if tmp_pt.exists():
            tmp_pt.unlink()
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.inference_mode():
                for _ in range(n_warmup):
                    model_cpu(dummy)
                lats = []
                for _ in range(n_runs):
                    t_s = time.perf_counter()
                    model_cpu(dummy)
                    lats.append((time.perf_counter() - t_s) * 1000.0)
        finally:
            torch.set_num_threads(prev_threads)
        lat_arr = np.asarray(lats, dtype=np.float64)
        return {
            "onnx_error": str(exc).splitlines()[0][:140],
            "pt_state_kb": pt_kb,
            "latency_mean_ms": round(float(lat_arr.mean()), 2),
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "backend": "pytorch_cpu_1thread",
        }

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
        "onnx_size_kb": round(size_kb, 2),
        "latency_mean_ms": round(float(lat_arr.mean()), 2),
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "max_abs_diff": round(max_diff, 6),
    }
