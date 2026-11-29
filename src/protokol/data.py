<<<<<<< HEAD
"""Pemuat data kasus tim 3 (Kata bangun 'Halo Meja') dari rekaman asli di ``data/``."""
=======
"""Pemuat data kata bangun Halo Meja untuk Tim 3."""
>>>>>>> 928e53d7e94446e29d624d7adba1a2d78e7b1b67
from __future__ import annotations

import csv
import io
<<<<<<< HEAD
import math
=======
>>>>>>> 928e53d7e94446e29d624d7adba1a2d78e7b1b67
import tarfile
import wave
from pathlib import Path

import numpy as np
<<<<<<< HEAD
from scipy.signal import resample_poly
=======
>>>>>>> 928e53d7e94446e29d624d7adba1a2d78e7b1b67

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


<<<<<<< HEAD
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
=======
def _baris(arsip: tarfile.TarFile, nama: str) -> list[dict[str, str]]:
    berkas = arsip.extractfile(nama)
    if berkas is None:
        raise ValueError(f"{nama} harus berupa berkas CSV.")
    with io.TextIOWrapper(berkas, encoding="utf-8-sig", newline="") as teks:
        return list(csv.DictReader(teks))


def _audio(buka_wav, indeks, mulai, laju, jumlah_sampel):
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

    # Pembulatan timestamp bisa menyisakan celah kecil di batas WAV.
    kosong = np.flatnonzero(~terisi)
    if len(kosong) > round(laju * 0.01) or not terisi[0] or not terisi[-1]:
        raise ValueError(f"Rekaman audio tidak lengkap pada t_host {mulai:.4f}.")
    if len(kosong):
        ada = np.flatnonzero(terisi)
        sinyal[kosong] = np.interp(kosong, ada, sinyal[ada])
    return sinyal


def _log_mel(audio: np.ndarray, laju: int) -> np.ndarray:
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
    indeks_val = np.flatnonzero(np.isin(anggota, sisa[val]))
    indeks_uji = np.flatnonzero(np.isin(anggota, uji))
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
                audio = _audio(buka_wav, indeks, mulai, LAJU_SIMULASI, jumlah)
                diam = baris["ucapan"].strip().casefold() == "(diam)"
                jendela = potong_jendela(audio, diam)
        except (OSError, ValueError, EOFError, wave.Error) as galat:
            identitas = baris.get("kondisi", baris.get("no", "?"))
            raise ValueError(f"Kondisi {identitas}: {galat}") from galat

        fitur.append(_log_mel(jendela[None], LAJU_SIMULASI))

    X = np.asarray(fitur, dtype=np.float32)
    y = np.array(
        [r["ucapan"].strip().casefold() == "halo meja" for r in label],
        dtype=np.int64,
    )
    latih, val, uji = indeks_grup([r["partisipan"].strip() for r in label])
    mean = X[latih].mean(axis=(0, 1, 3), keepdims=True)
    std = X[latih].std(axis=(0, 1, 3), keepdims=True).clip(min=1e-6)
    X = (X - mean) / std
    return X[latih], y[latih], X[val], y[val], X[uji], y[uji]


def muat_arsip():
    """Muat arsip sesi asli melalui manifest."""
    sesi, web = manifest.baca()["berkas"]
    with tarfile.open(manifest.AKAR / sesi, "r:gz") as arsip:
        label = _baris(arsip, "sesi-20261116-150602/label.csv")

    fitur = []
    with tarfile.open(manifest.AKAR / web, "r:") as arsip:
        indeks = _baris(arsip, "audio_index.csv")
        laju, = {int(baris["sample_rate"]) for baris in indeks}
        for baris in label:
            mulai = float(baris["t_mulai_host"]) + MARGIN_DETIK
            if mulai + CUPLIKAN > float(baris["t_selesai_host"]):
                raise ValueError(f"Interval kondisi {baris['no']} terlalu pendek.")
            audio = _audio(
                lambda nama: arsip.extractfile(f"audio/{nama}"),
                indeks,
                mulai,
                laju,
                CUPLIKAN * laju,
            )
            fitur.append(_log_mel(audio.reshape(CUPLIKAN, laju), laju))

    X = np.asarray(fitur, dtype=np.float32)
    y = np.array(
        [r["ucapan"].strip().casefold() == "halo meja" for r in label],
        dtype=np.int64,
    )
    partisipan, grup = np.unique([r["partisipan"] for r in label], return_inverse=True)
    _, grup_val = split.indeks(len(partisipan), porsi_val=0.25)
    val = np.isin(grup, grup_val)
    return X[~val], y[~val], X[val], y[val], None, None


def muat(folder_sesi: str | Path | None = None):
    """Muat folder sesi, atau gunakan data sintetis bawaan."""
    if folder_sesi is not None:
        return _muat_simulasi(Path(folder_sesi))

    rng = np.random.RandomState(2026)
    X = rng.randn(100, PITA_MEL, 100).astype(np.float32)
    y = rng.randint(0, 2, size=100).astype(np.int64)
    latih, val = split.indeks(len(X))

    X_uji = rng.randn(20, PITA_MEL, 100)
    y_uji = rng.randint(0, 2, size=20).astype(np.int64)
    return X[latih], y[latih], X[val], y[val], X_uji, y_uji
>>>>>>> 928e53d7e94446e29d624d7adba1a2d78e7b1b67
