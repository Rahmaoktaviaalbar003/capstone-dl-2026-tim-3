"""Pemuat data kasus tim 3 (Kata bangun 'Halo Meja') dari rekaman asli di ``data/``."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import tarfile
import wave
from pathlib import Path

import numpy as np

try:
    from scipy.signal import resample_poly as _resample_poly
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

SR_TARGET = 16000
N_MELS = 64
N_FFT = 400
HOP_LENGTH = 160
N_FRAMES = 100
GESER_DEFAULT = 2
BUANG_AWAL_DETIK = 1.0
JENDELA_ENERGI_DETIK = 0.050
HOP_ENERGI_DETIK = 0.010
CELAH_AUDIO_DETIK = 0.010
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


def _ekstrak_window_1s(audio_16k: np.ndarray, is_diam: bool) -> np.ndarray:
    """Sesuai PROTOKOL.md: buang 1 detik pertama, ambil 1 detik di sekitar puncak energi."""
    sisa = audio_16k[round(BUANG_AWAL_DETIK * SR_TARGET):]
    if len(sisa) < SR_TARGET:
        raise ValueError("Interval harus menyisakan satu detik audio setelah margin awal.")

    if is_diam:
        awal = (len(sisa) - SR_TARGET) // 2
        return sisa[awal : awal + SR_TARGET]

    win_len = round(JENDELA_ENERGI_DETIK * SR_TARGET)
    hop = round(HOP_ENERGI_DETIK * SR_TARGET)
    energi = np.convolve(sisa ** 2, np.ones(win_len, dtype=np.float32), mode="valid")[::hop]
    pusat = int(np.argmax(energi)) * hop + win_len // 2

    awal = max(0, min(pusat - SR_TARGET // 2, len(sisa) - SR_TARGET))
    return sisa[awal : awal + SR_TARGET]


def mode_geser(geser: int | None = None) -> int:
    """Pilih A1 secara default. Atur HALOMEJA_GESER=0 untuk A0 di semua jalur."""
    if geser is None:
        geser = int(os.environ.get("HALOMEJA_GESER", str(GESER_DEFAULT)))
    if geser not in (0, GESER_DEFAULT):
        raise ValueError("Pergeseran label harus 0 (A0) atau 2 (A1).")
    return geser


def sidik_data() -> str:
    """Cocokkan arsip asli dan seed split dengan manifes tim."""
    nilai = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    if nilai != manifest.baca()["data_hash"]:
        raise ValueError("data_hash arsip berbeda dari MANIFEST.json.")
    return nilai


def pasangan_label_audio(label, geser: int | None = None):
    """Pasangkan label i dengan interval audio i+geser per peserta, tanpa wrap."""
    geser = mode_geser(geser)
    blok = {}
    for baris in sorted(label, key=lambda r: int(r["no"])):
        peserta = baris["partisipan"].strip()
        if not peserta:
            raise ValueError("ID peserta wajib terisi.")
        blok.setdefault(peserta, []).append(baris)
    if any(len(baris) <= geser for baris in blok.values()):
        raise ValueError("Jumlah kondisi peserta harus melebihi pergeseran.")
    return [
        (baris[i], baris[i + geser])
        for baris in blok.values()
        for i in range(len(baris) - geser)
    ]


def grup_primer(peserta):
    """Pertahankan pembagian 5/1/2 peserta dan seed dari main."""
    unik = np.unique([p.strip() for p in peserta])
    if len(unik) != 8 or "" in unik:
        raise ValueError("Sesi primer Tim 3 harus memuat delapan ID peserta.")
    urutan = np.random.default_rng(split.SEED_SPLIT).permutation(unik)
    return urutan[:5], urutan[5:6], urutan[6:]


def _metadata_primer(geser, sertakan_uji):
    metadata = manifest.baca()
    if metadata["berkas"] != [str(p.relative_to(AKAR).as_posix()) for p in (SESI_TAR, WEB_TAR)]:
        raise ValueError("Daftar arsip primer berbeda dari protokol Tim 3.")
    with tarfile.open(SESI_TAR, "r:gz") as arsip:
        nama = f"{metadata['sesi']}/label.csv"
        with arsip.extractfile(nama) as berkas:
            if hashlib.sha256(berkas.read()).hexdigest() != metadata["label_sha256"]:
                raise ValueError("SHA-256 label arsip berbeda dari MANIFEST.json.")
        label = _baris(arsip, nama)
    grup = grup_primer([r["partisipan"] for r in label])
    pasangan = pasangan_label_audio(label, geser)
    return [
        [p for p in pasangan if p[0]["partisipan"].strip() in ids]
        if sertakan_uji or i < 2 else []
        for i, ids in enumerate(grup)
    ]


def muat_meta_ucapan(*, geser: int | None = None, sertakan_uji: bool = False):
    """Label teks dalam urutan yang sama dengan fitur tiap split."""
    return tuple(
        np.asarray([label["ucapan"].strip() for label, _ in bagian], dtype=str)
        for bagian in _metadata_primer(geser, sertakan_uji)
    )


def metrik_ucapan(ucapan: np.ndarray, prediksi: np.ndarray) -> dict[str, float]:
    """Hitung recall dan salah picu per kondisi, dengan penyebut yang terlihat."""
    if ucapan.shape != prediksi.shape:
        raise ValueError("Ukuran prediksi dan metadata ucapan harus sama.")
    hasil = {}
    for nama, mask in (
        ("recall", ucapan == "HALO MEJA"),
        ("salah_picu_pengecoh", np.isin(ucapan, FRASA_PENGECOH)),
        ("salah_picu_latar", ucapan == "(diam)"),
    ):
        jumlah = int(mask.sum())
        terpicu = int((prediksi[mask] == 1).sum())
        hasil[f"val_{nama}_jumlah"] = terpicu
        hasil[f"val_{nama}_total"] = jumlah
        if jumlah:
            hasil[f"val_{nama}"] = terpicu / jumlah
    return hasil


def muat_primer(*, geser: int | None = None, sertakan_uji: bool = False):
    """Kembalikan (fitur, ucapan) per split. Default hanya latih dan validasi."""
    sidik_data()
    bagian = _metadata_primer(geser, sertakan_uji)
    mel_fb = _buat_filterbank_mel()
    dataset = []
    with tarfile.open(WEB_TAR, "r:") as arsip:
        indeks = _baris(arsip, "audio_index.csv")
        laju, = {int(r["sample_rate"]) for r in indeks}
        for pasangan in bagian:
            fitur, ucapan = [], []
            for label, audio in pasangan:
                mulai = float(audio["t_mulai_host"])
                jumlah = round((float(audio["t_selesai_host"]) - mulai) * laju)
                if jumlah < round((BUANG_AWAL_DETIK + 1) * laju):
                    raise ValueError(f"Interval audio {audio['no']} terlalu pendek.")
                segmen = _audio_sim(
                    lambda nama: arsip.extractfile(f"audio/{nama}"),
                    indeks, mulai, laju, jumlah,
                )
                frasa = label["ucapan"].strip()
                klip = _ekstrak_window_1s(_resample(segmen, laju, SR_TARGET), frasa == "(diam)")
                fitur.append(_log_mel_64(klip, mel_fb))
                ucapan.append(frasa)
            dataset.append((np.stack(fitur), np.asarray(ucapan)) if fitur else (None, None))
    return tuple(dataset)


def muat(*, geser: int | None = None, sertakan_uji: bool = False) -> tuple:
    """Kembalikan tuple enam elemen untuk pemanggil yang memakai label biner."""
    hasil = []
    for fitur, ucapan in muat_primer(geser=geser, sertakan_uji=sertakan_uji):
        hasil.extend((fitur, (ucapan == "HALO MEJA").astype(np.int64) if ucapan is not None else None))
    return tuple(hasil)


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
    if len(kosong) > round(laju * CELAH_AUDIO_DETIK) or not terisi[0] or not terisi[-1]:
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


def muat_arsip(**opsi):
    """Alias ke muat() untuk kompatibilitas — membaca arsip primer yang sama."""
    return muat(**opsi)
