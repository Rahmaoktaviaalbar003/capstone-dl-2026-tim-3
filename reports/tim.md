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
| **Transfer Learning** (`123450003`) | *Transfer learning / fine-tuning* (`models/123450003/run.py`) | *Dalam proses* | *Dalam proses* | *Dalam proses* | *Dalam proses* | *Menunggu evaluasi akhir* |
| **CNN dari nol** | Arsitektur *Convolutional Neural Network* | *Dalam proses* | *Dalam proses* | *Dalam proses* | *Dalam proses* | *Menunggu evaluasi akhir* |
| **Autoencoder** (`123450099`) | 2D Conv Denoising AE (`models/123450099/run.py`, rerata 3 seed) | `0.600000` | `0.424603` | `82,466` | `13.1` | *Menunggu evaluasi akhir* |
| **RNN / LSTM / GRU** | Model sekuensial rekuren | *Dalam proses* | *Dalam proses* | *Dalam proses* | *Dalam proses* | *Menunggu evaluasi akhir* |

* **Analisis Kesalahan (Baseline Non-DL):** Pada *baseline* starter (`flatten_raw` 6.400 dimensi, `val_acc` 0.5312 / `val_macro_f1` 0.5195 di `seed=2026`), dimensi terlalu tinggi dibanding jumlah data latih (`N_tr=160`) sehingga banyak salah picu pada pengecoh (`0.4375` di `seed=1`). Setelah ekstraksi `MFCC+delta` (80 dimensi) dan penyeimbangan bobot kelas (`balanced`), `SVM-RBF` menurunkan salah picu pengecoh ke `0.0625` (1/16) dengan `val_recall=0.6250`.

## Analisis
* **Fakta Eksperimen:** *Baseline* starter menghasilkan `val_acc=0.5312` dan `val_macro_f1=0.5195` (`seed=2026`), sedangkan ablation non-DL Sprint 2 (`SVM-RBF + MFCC+delta + balanced`) meningkatkan performa ke `val_acc=0.8438 ± 0.0000` dan `val_macro_f1=0.7823 ± 0.0000` across 3 seed (`1, 2, 3`) pada `N_val=32`.
* **Interpretasi:** Selisih besar antara fitur mentah `flatten_raw` (`val_macro_f1 <= 0.5475`) dan `mfcc_delta` (`0.7823`), serta kolapsnya kelas positif saat `class_weight=none` (`val_recall=0.0000` pada `SVM-RBF` dan `RF`), membuktikan bahwa representasi spektral ringkas dan penanganan ketidakseimbangan kelas (1:3) sangat menentukan pada data audio kecil.
* **Dugaan:** Model non-DL ringan dengan fitur MFCC terkompresi sudah kuat sebagai pembanding pada klip 1 detik terisolasi (`N_val=32`), namun belum diuji pada rekaman program harian kontinu (FAH/jam nyata) maupun pergeseran domain jangka panjang, sehingga komparasi terhadap seluruh jalur *deep learning* tetap menjadi acuan utama tim.

## Rekomendasi
Sesuai saran pembimbing, jalur *baseline* non-DL (`SVM-RBF + MFCC+delta + balanced`) dipertahankan di tabel sebagai **pembanding ringan dan batas bawah acuan tim** (dengan pembaruan fitur yang terukur dari `0.5195` ke `0.7823`), dan tidak dipaksakan langsung menjadi purwarupa B-min sebelum evaluasi data uji (`--final`) dan pengujian FAH kontinu; pemilihan model akhir akan ditentukan setelah seluruh jalur *deep learning* menyelesaikan evaluasi multi-seed di dalam batas anggaran komputasi.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
| :--- | :--- | :--- | :--- | :--- |
| Rahma Oktavia Albar | 123450003 | Transfer learning / fine-tuning (+ Baseline) | Analis Utama | Ringkasan, Hasil (Baseline), Analisis |
| Feby Wulandari | *(isi NIM)* | CNN dari nol | Penjaga Data & Evaluasi | Protokol, Evaluasi Data Uji |
| Khansa Anyaveda Liyantri | 123450099 | Autoencoder (representasi) | Integrator | Hasil (Komparasi `run_all.py`), Analisis |
| Muhammad Dzikra | *(isi NIM)* | RNN -> LSTM/GRU | Reproduksi & Demo | Rekomendasi, Pembagian kerja |

Komponen yang tidak tersedia (bila ada): Hasil multi-seed lengkap dari keempat jalur model *deep learning* dan skor `test_acc` akhir belum diisi karena evaluasi data uji hanya dilakukan satu kali pada sprint terakhir.
