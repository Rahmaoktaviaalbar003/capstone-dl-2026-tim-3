# Laporan Tim 3 PRISMA — Deteksi kata bangun “Halo Meja”

## Ringkasan dan pertanyaan

Kami membandingkan baseline non-DL, Transfer Learning, CNN, Autoencoder, dan RNN untuk mendeteksi ucapan “Halo Meja” di audio lingkungan meja. Pertanyaan evaluasinya mencakup recall kata bangun dan salah picu pada frasa pengecoh (`halo teman`, `meja makan`) serta latar. Hasil lengkap per jalur dan ringkasan portofolio tersedia di [README](../README.md).

## Data dan protokol

Eksperimen Sprint 2 memakai arsip Sprint 1 yang sama dan tidak mengambil data baru. `data/MANIFEST.json` mencatat dua arsip sumber dan hash `3630886cc3b357c2dd05e21ffcb820f3`. Pembagian dibekukan dengan seed 2026. Data uji tidak digunakan di Sprint 2 (`n_test=0` pada hasil AE akhir). Audio diubah menjadi fitur log-Mel; beberapa eksperimen menggunakan penyelarasan label `+2` per peserta.

Audit sesi menemukan kekurangan material: 66 kondisi tidak memiliki sampel IMU dan daya, 253 kondisi memiliki kurang dari 350 sampel IMU/detik, dan lembar sesi operator belum ditemukan. Rekaman audio berjalan pada 48 kHz, bukan 16 kHz seperti panduan, dan 12 kondisi melintasi batas file WAV. Data ini cukup untuk eksperimen audio validasi yang dilaporkan, tetapi tidak mendukung klaim kinerja perangkat/telemetri atau alarm palsu per jam pada audio kontinu. Rincian ada di [catatan audit sesi](../data/CATATAN-SESI.md).

## Hasil validasi tiga seed

| Jalur / konfigurasi | `val_acc` rerata ± SD sampel | `val_macro_f1` rerata ± SD sampel | Validasi | Asal hasil |
|---|---:|---:|---:|---|
| Baseline starter MLP | 0,5000 (1 seed) | 0,4921 (1 seed) | n=32 | `run_all.py`, seed 1 |
| Baseline non-DL SVM-RBF + MFCC-delta | 0,8438 ± 0,0000 | 0,7823 ± 0,0000 | n=32 | Runner non-DL khusus, seed 1–3 |
| TL ResNet18 partial, ambang 0,30 | 0,6979 ± 0,0478 | 0,6222 ± 0,0948 | n=32 | `run_all.py`, seed 1–3 |
| CNN 2D, dua cuplikan per interval | 0,7292 ± 0,0361 | 0,5516 ± 0,1090 | n=32 | `run_all.py`, seed 1–3 |
| AE denoising 2D, laten 16, biner | 0,6778 ± 0,0192 | 0,5826 ± 0,0151 | n=30 | `run_all.py`, seed 1–3, koreksi label +2 |
| BiGRU H=64 + mean-max | 0,6458 ± 0,0722 | 0,4502 ± 0,1177 | n=32 | `run_all.py`, seed 1–3 |

**Batas interpretasi:** angka empat jalur DL berasal dari reproduksi bersih `run_all.py` di Windows pada protokol cabang ini. AE memakai 30 pasangan validasi setelah koreksi label `+2`; jalur lain memakai 32. Baseline SVM memakai runner ablation terpisah. Karena itu tabel belum sepenuhnya seragam. Run-all hanya mencatat akurasi dan macro-F1 pada tabel komparasi; metrik salah picu belum tersedia untuk semua model. Skor pengecoh yang tersedia adalah proporsi pengecoh per kondisi, bukan false alarms per hour (FAH) dari audio kontinu. Ini bukan bukti generalisasi lintas peserta.

## Kesimpulan dan batas prototipe

AE adalah batas bawah/diagnostik untuk jalur representasi: konfigurasi akhirnya mendeteksi 3 dari 7 contoh target validasi dan salah memicu pada 4 dari 15 contoh pengecoh secara rata-rata tiga seed. K1 berbobot pengecoh menekan salah picu menjadi nol pada satu seed, tetapi juga tidak mendeteksi satu pun target (0/7), sehingga bukan konfigurasi akhir.

Kami belum menetapkan purwarupa B-min. Baseline SVM belum mempunyai paket inferensi waktu nyata yang divalidasi; kandidat TL ResNet18 berukuran 43.652,99 KB dengan latensi CPU satu thread rata-rata 128,62 ms per klip, dan belum diuji pada audio kontinu beranotasi. Data belum cukup untuk menyatakan tingkat alarm palsu operasional.

## Pembagian kerja

| Anggota | NIM | Jalur dan tugas |
|---|---|---|
| Rahma Oktavia Albar | 123450003 | Transfer Learning, baseline non-DL, analisis |
| Feby Wulandari | 123450042 | CNN, penjaga data dan evaluasi |
| Khansa Anyaveda Liyantri | 123450099 | Autoencoder, integrasi |
| Muhammad Dzikra | 123450124 | RNN/BiGRU, reproduksi |

Laporan individu: [TL](individu/123450003.md), [CNN](individu/123450042.md), [AE](individu/123450099.md), [RNN](individu/123450124.md). Penggunaan AI dicatat di [AI_LOG.md](../AI_LOG.md).
