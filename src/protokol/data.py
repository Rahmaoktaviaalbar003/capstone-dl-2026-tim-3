"""Pemuat data kata bangun Halo Meja untuk Tim 3."""
from __future__ import annotations

import csv
import io
import tarfile
import wave
from pathlib import Path

import numpy as np

from src.common import manifest, split

TUGAS = "klasifikasi"
PITA_MEL = 64
MARGIN_DETIK = 0.25
CUPLIKAN = 2
LAJU_SIMULASI = 16_000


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