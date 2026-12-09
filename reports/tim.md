# Laporan tim — Tim 3

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Membandingkan kinerja jalur pembanding (*baseline*) non-*deep learning* dengan empat jalur arsitektur *deep learning* (*Transfer Learning*, CNN dari nol, *Autoencoder*, dan RNN/LSTM/GRU) pada dataset utama proyek menggunakan protokol pembagian data yang seragam (`data_hash = 3630886cc3b357c2dd05e21ffcb820f3`). Pada Sprint 0/1, *baseline* starter (`src/common/baseline.py`, Regresi Logistik NumPy pada log-mel `flatten`) mencatat batas bawah mentah `val_acc` **0.5312** dan `val_macro_f1` **0.5195** (`seed=2026`). Pada Sprint 2, setelah dilakukan ablation fitur dan bobot kelas (`models/123450003/baseline_nondl.py`), konfigurasi non-DL ringan (`SVM-RBF + MFCC+delta + class_weight=balanced`) mencatat batas bawah pembanding Sprint 2 sebesar `val_acc` **0.8438 ± 0.0000** dan `val_macro_f1` **0.7823 ± 0.0000** (rerata 3 seed: `1, 2, 3`, `N_val=32`).

## Protokol
* **Pembagian Data (*Split*):** Menggunakan *split* beku (`seed 2026`) melalui modul protokol tim (`src/common/split.py`) agar seluruh jalur model dievaluasi pada partisi data validasi dan uji yang identik.
* **Metrik Evaluasi:** Menggunakan `val_acc` dan `val_macro_f1` selama pengembangan serta `test_acc` untuk evaluasi akhir.
* **Anggaran & Reproduksibilitas:** Setiap jalur model dijalankan menggunakan konfigurasi seed yang ditetapkan dengan pencatatan durasi eksekusi dan perangkat keras pada `metrics.json`.
* **Evaluasi Data Uji:** Data uji (`pred_test.npy`) tidak pernah digunakan untuk penyetelan hiperparameter maupun penentuan ambang batas (*threshold*), dan hanya dievaluasi satu kali pada tahap akhir sprint oleh Penjaga Data & Evaluasi (Feby Wulandari).

## Hasil
Tabel komparasi sementara (batas bawah *baseline* non-DL telah tercatat dari `results/baseline/metrics.json` dan `results/baseline/sprint2_3seed.json`):

| Jalur / Model | Deskripsi | `val_acc` | `val_macro_f1` | Jumlah Parameter | Durasi (detik) | `test_acc` (sekali) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Starter (Mentah)** | Regresi Logistik NumPy (`src/common/baseline.py`, `seed=2026`, `flatten_raw`) | `0.5312` | `0.5195` | - (Non-DL) | `0.1` | *Tidak diuji* |
| **Baseline Non-DL (Batas Bawah Sprint 2)** | `SVM-RBF + MFCC+delta (80 dim) + balanced` (`models/123450003/baseline_nondl.py`, rerata 3 seed) | `0.8438 ± 0.0000` | `0.7823 ± 0.0000` | - (Non-DL) | `0.1` | *Menunggu evaluasi akhir* |
| **Transfer Learning** (`123450003`) | ResNet18 pralatih (`models/123450003/run.py`, `A0` `n_val=32`, seed 3; `A1` seed 1: `recall 42,86%`, pengecoh `0%`) | `0.5938` | `0.5733` | `11,177,538` | `96.9` | *Menunggu evaluasi akhir* |
| **CNN dari nol** (`123450042`) | CNN 2D biner (`models/123450042/run.py`, `A1` `n_val=30`, 3 seed: `recall 33,33% ± 8,25%`, pengecoh `26,67% ± 13,33%`) | *Lihat `ablation_protokol.json`* | *Lihat `ablation_protokol.json`* | — | `12.6` | *Menunggu evaluasi akhir* |
| **Autoencoder** (`123450099`) | 2D Conv Denoising AE (`models/123450099/run.py`, `A1` `n_val=30`, rerata 3 seed: `recall 42,86% ± 0,00%`, pengecoh `33,33% ± 6,67%`) | `0.6667 ± 0.0333` | `0.5741 ± 0.0257` | `82,466` | `25.8` | *Menunggu evaluasi akhir* |
| **RNN / LSTM / GRU** (`123450124`) | `BiGRU (H=64) + mean_max` (`models/123450124/run.py`, `A1` `n_val=30`, rerata 3 seed: `recall 42,86% ± 0,00%`, pengecoh `35,56% ± 3,85%`) | `0.6222 ± 0.0509` | `0.5406 ± 0.0379` | `51,074` | `18.2` | *Menunggu evaluasi akhir* |

* **Analisis Kesalahan (Baseline Non-DL):** Pada *baseline* starter (`flatten_raw` 6.400 dimensi, `val_acc` 0.5312 / `val_macro_f1` 0.5195 di `seed=2026`), dimensi terlalu tinggi dibanding jumlah data latih (`N_tr=160`) sehingga banyak salah picu pada pengecoh (`0.4375` di `seed=1`). Setelah ekstraksi `MFCC+delta` (80 dimensi) dan penyeimbangan bobot kelas (`balanced`), `SVM-RBF` menurunkan salah picu pengecoh ke `0.0625` (1/16) dengan `val_recall=0.6250`.

## Analisis
* **Fakta Eksperimen:** *Baseline* starter menghasilkan `val_acc=0.5312` dan `val_macro_f1=0.5195` (`seed=2026`), sedangkan ablation non-DL Sprint 2 (`SVM-RBF + MFCC+delta + balanced`) meningkatkan performa ke `val_acc=0.8438 ± 0.0000` dan `val_macro_f1=0.7823 ± 0.0000` across 3 seed (`1, 2, 3`) pada `N_val=32`.
* **Interpretasi:** Selisih besar antara fitur mentah `flatten_raw` (`val_macro_f1 <= 0.5475`) dan `mfcc_delta` (`0.7823`), serta kolapsnya kelas positif saat `class_weight=none` (`val_recall=0.0000` pada `SVM-RBF` dan `RF`), membuktikan bahwa representasi spektral ringkas dan penanganan ketidakseimbangan kelas (1:3) sangat menentukan pada data audio kecil.
* **Dugaan:** Model non-DL ringan dengan fitur MFCC terkompresi sudah kuat sebagai pembanding pada klip 1 detik terisolasi (`N_val=32`), namun belum diuji pada rekaman program harian kontinu (FAH/jam nyata) maupun pergeseran domain jangka panjang, sehingga komparasi terhadap seluruh jalur *deep learning* tetap menjadi acuan utama tim.

## Rekomendasi
Untuk purwarupa inferensi **DoD B**, tim memilih jalur **RNN (`BiGRU H=64 + mean_max`, NIM `123450124`)** yang diekspor ke **`models/123450124/halo_meja_bigru.onnx`** (`models/123450124/inferensi_onnx.py`) pada ambang keputusan **`0,50`**. Pemilihan ini didasarkan pada kombinasi **recall, salah picu pengecoh, dan efisiensi latensi/ukuran**:
* **Kinerja deteksi (`A1`, `n_val = 30`, 3 seed):** `BiGRU (H=64)` meraih rerata **recall `42,86% ± 0,00%`** (stabil `3/7` di semua seed, lebih tinggi dari `CNN` `33,33% ± 8,25%`), dengan **salah picu pengecoh `35,56% ± 3,85%`** (di bawah batas target `40%` dengan variansi lebih rendah daripada `AE` `± 6,67%` dan `CNN` `± 13,33%`) serta salah picu latar `25,00% ± 12,50%`.
* **Ukuran berkas & latensi CPU (ONNX Runtime, 200 ulangan, 1 klip 1 detik):** ukuran berkas **`203,58 KB`** (`208.469` byte) dan latensi rerata **`0,414 ms`** (`p50 = 0,387 ms`, `p95 = 0,520 ms`, selisih numerik vs PyTorch `2,4e-7`). Sebagai pembanding, `TL ResNet18` membutuhkan **`43.652,99 KB`** dan **`128,62 ms`** (~214× lebih besar dan ~310× lebih lambat), sedangkan `AE` memiliki `82.466` parameter.
* **Batas berlaku & pembanding non-DL:** Jalur *baseline* non-DL (`SVM-RBF + MFCC+delta + balanced`) tetap dipertahankan sebagai pembanding batas bawah (`A0`, `n_val = 32`). Karena validasi primer hanya memuat satu peserta (`P08`, 30 pasangan) tanpa rekaman harian kontinu, evaluasi alarm palsu per jam nyata dan uji akhir (`--final`) tetap dicadangkan untuk sprint akhir.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
| :--- | :--- | :--- | :--- | :--- |
| Rahma Oktavia Albar | 123450003 | Transfer learning / fine-tuning (+ Baseline) | Analis Utama | Ringkasan, Hasil (Baseline), Analisis |
| Feby Wulandari | 123450042 | CNN dari nol | Penjaga Data & Evaluasi | Protokol, Evaluasi Data Uji |
| Khansa Anyaveda Liyantri | 123450099 | Autoencoder (representasi) | Integrator | Hasil (Komparasi `run_all.py`), Analisis |
| Muhammad Dzikra | 123450124 | RNN -> LSTM/GRU | Reproduksi & Demo | Rekomendasi (DoD B ONNX), Pembagian kerja |

Komponen yang tidak tersedia (bila ada): Hasil multi-seed lengkap dari keempat jalur model *deep learning* dan skor `test_acc` akhir belum diisi karena evaluasi data uji hanya dilakukan satu kali pada sprint terakhir.
