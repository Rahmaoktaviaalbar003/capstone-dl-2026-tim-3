# Deteksi Kata Bangun “Halo Meja” — Tim 3 PRISMA

Proyek Capstone Deep Learning ITERA ini menguji apakah model dapat mengenali ucapan **“Halo Meja”** pada klip audio satu detik di lingkungan meja. Repo membandingkan baseline non-DL, Transfer Learning (ResNet18), CNN, Autoencoder, dan RNN/BiGRU.

## Pertanyaan dan data

**Pertanyaan:** seberapa baik setiap jalur mendeteksi kata bangun, dan seberapa sering ia salah memicu pada frasa pengecoh (`halo teman`, `meja makan`) serta latar (`diam`)? Akurasi saja tidak cukup untuk menilai alarm palsu.

Sprint 2 memakai data Sprint 1 yang sama, tanpa pengambilan ulang. Sumber lokal yang diperlukan adalah dua arsip bernama dalam [`data/MANIFEST.json`](data/MANIFEST.json): sesi meja `sesi-20261116-150602` (label dan telemetri) dan arsip audio `web-20261116-150607-e313`. Arsip tidak disimpan di Git. Siapkan keduanya dari kartu Data Meja tim dan letakkan persis di `data/` sesuai manifes. Hash yang diharapkan: `3630886cc3b357c2dd05e21ffcb820f3`.

Protokol membagi berdasarkan partisipan dengan seed 2026; data uji tidak digunakan dalam Sprint 2. Audio diubah ke log-Mel 64 pita. Runner AE memakai koreksi label `+2` dalam blok peserta dan membuang dua kondisi batas per peserta, sehingga ada 150 contoh latih dan 30 validasi. Runner TL final tetap memakai pemuat/protokol standar (160 latih, 32 validasi); koreksi `+2` diuji sebagai ablation tersendiri. CNN dan RNN pada run-all juga menggunakan pemuat standar dengan 32 validasi. Rincian dan batas per jalur ada di laporan individu.

## Hasil jalur (tiga seed)

| Jalur / konfigurasi | `val_acc` rerata ± SD sampel | `val_macro_f1` rerata ± SD sampel | Seed dan ukuran validasi | Catatan |
|---|---:|---:|---|---|
| Baseline starter MLP | 0,5000 (satu seed) | 0,4921 (satu seed) | seed 1; n=32 | Satu seed baseline dijalankan `run_all.py`. |
| Baseline non-DL SVM-RBF + MFCC-delta, balanced | 0,8438 ± 0,0000 | 0,7823 ± 0,0000 | seed 1–3; n=32 | Ringkasan custom tersimpan di `results/baseline/sprint2_3seed.json`; metrik dibulatkan sama. Salah picu pengecoh 1/16 pada tiap seed. |
| TL ResNet18, partial, ambang 0,30 | 0,6979 ± 0,0478 | 0,6222 ± 0,0948 | seed 1–3; n=32 | Run bersih `run_all.py`; recall/salah picu berubah cukup besar antar-seed. |
| CNN 2D, dua cuplikan per interval | 0,7292 ± 0,0361 | 0,5516 ± 0,1090 | seed 1–3; n=32 | Run bersih `run_all.py`; hasil contoh tidak melaporkan rasio salah picu pengecoh. |
| AE denoising 2D, laten 16, biner, ambang 0,50 | 0,6778 ± 0,0192 | 0,5826 ± 0,0151 | seed 1–3; n=30 | Label digeser `+2`; salah picu pengecoh 0,3333, 0,3333, 0,2667. |
| RNN BiGRU H=64 + mean-max | 0,6458 ± 0,0722 | 0,4502 ± 0,1177 | seed 1–3; n=32 | Run bersih `run_all.py`; recall pada seed 1 dan 3 = 0. |

Empat jalur DL adalah hasil reproduksi bersih pada protokol cabang saat ini; SD dihitung sebagai simpangan baku sampel dari skor tiga seed yang ditulis oleh runner. AE menggunakan 30 pasangan setelah koreksi label `+2`, sedangkan jalur lain n=32. Baseline SVM berasal dari runner ablation khusus. Sebagian laporan historis di laporan individu memakai studi atau split lain; untuk perbandingan yang baru dijalankan, lihat [tabel hasil run-all](reports/hasil_komparasi.md). Metrik pengecoh belum disimpan oleh semua runner, jadi tabel ini tidak mengklaim semua model aman dari salah picu.

## B-min dan batas berlaku

**Belum ada purwarupa B-min yang dinyatakan layak.** Hasil paling ringan yang tercatat adalah baseline SVM, tetapi belum ada paket inferensi waktu nyata yang tervalidasi. Benchmark TL ResNet18 yang tersimpan di catatan adalah **43.652,99 KB** dan latensi CPU satu thread **128,62 ms/klip** (p50 131,01 ms; p95 156,14 ms); ini bukan B-min yang dipilih dan belum membuktikan alarm palsu kontinu.

Contoh inferensi batch validasi AE: jalankan `python models/123450099/run.py --seed 1`, lalu lihat delapan prediksi pertama dengan `python -c "import numpy as np; print(np.load('results/123450099/pred_val.npy')[:8].tolist())"`. Hasil seed 1 yang tercatat: `[0, 1, 0, 0, 0, 1, 0, 0]` (0 = negatif, 1 = Halo Meja). Runner melatih lalu menginferensikan split validasi; ini bukan inferensi live dari mikrofon.

Batas penting: validasi kecil (untuk AE hanya satu peserta dan 30 pasangan), label/ucapan memiliki pergeseran yang perlu dikoreksi, sampel telemetri sesi tidak lengkap, dan rekaman program harian beranotasi belum tersedia. Proporsi salah picu pengecoh per kondisi bukan alarm palsu per jam. Jangan gunakan hasil ini untuk mengklaim kinerja operasi nyata. Catatan audit data ada di [`data/CATATAN-SESI.md`](data/CATATAN-SESI.md).

## Tim

| Anggota | NIM | Jalur / tanggung jawab |
|---|---|---|
| Rahma Oktavia Albar | 123450003 | Transfer Learning, baseline non-DL, analisis |
| Feby Wulandari | 123450042 | CNN, penjaga data dan evaluasi |
| Khansa Anyaveda Liyantri | 123450099 | Autoencoder, integrasi |
| Muhammad Dzikra | 123450124 | RNN/BiGRU, reproduksi |

Laporan: [`reports/tim.md`](reports/tim.md), [bukti reproduksi](reports/reproduksi.md), [audit data](reports/mutu-data.md), [analisis hasil](reports/analisis-hasil.md), [tabel per-seed](reports/hasil_komparasi.md), [AE](reports/individu/123450099.md), [TL](reports/individu/123450003.md), [CNN](reports/individu/123450042.md), [RNN](reports/individu/123450124.md). Catatan penggunaan AI: [`AI_LOG.md`](AI_LOG.md).

Sampul vektor tanpa foto partisipan untuk draf portofolio: [`reports/sampul.svg`](reports/sampul.svg).

## Cara menjalankan ulang

Disarankan Python 3.10 atau lebih baru. Instal dependensi, siapkan dua arsip data sesuai manifes, lalu jalankan dari akar repo:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Letakkan arsip Sprint 1 sesuai data/MANIFEST.json; jangan ekstrak/ubah arsip.
python -c "from src.common.manifest import data_hash; from src.common.split import SEED_SPLIT; print(data_hash(f'split:{SEED_SPLIT}'.encode()))"
python -m src.protokol.mutu
python -m pytest -q
python run_all.py --seeds 1 2 3
python -m src.protokol.analisis
```

Audit mutu memeriksa hash serta jumlah pasangan latih/validasi pada kondisi geser 0 dan +2, lalu menghasilkan `reports/mutu-data.md`. Perintah run-all melatih baseline dan semua model, menulis hasil ke `results/` dan tabel seed ke `reports/hasil_komparasi.md`; analisis akhir meringkas `metrics.json` yang tersedia tanpa membaca split uji. Model TL ResNet18 memerlukan bobot pralatih ImageNet; PyTorch akan mengunduhnya ke `.cache/torch` bila belum tersedia. Jalankan reproduksi hanya setelah dependensi dan arsip tersedia. **Jangan tambahkan `--final`** di Sprint 2: data uji belum dievaluasi. Cache fitur dan bobot pralatih lokal diabaikan Git.

Untuk hanya menjalankan jalur AE: `python models/123450099/run.py --seed 1` (ulang dengan `--seed 2` dan `--seed 3`). Ablation dan laporan AE ada di [`models/123450099/catatan.md`](models/123450099/catatan.md). Tidak ada langkah mendapatkan ulang atau merekam data: arsip yang digunakan harus sama dengan Sprint 1.

## Struktur repo

- `src/protokol/`: pemuat dan protokol data tim.
- `models/<nim>/`: kode eksperimen, catatan, dan ablation.
- `results/<nim>/`: metrik/prediksi eksperimen kecil; bobot model dan data mentah tidak dilacak.
- `reports/`: laporan individu, tim, dan tabel hasil.
