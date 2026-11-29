# Catatan model 123450099 — Khansa Anyaveda Liyantri

- **Tim:** Tim 3
- **Jalur / Tugas:** `ae` (2D Convolutional Denoising Autoencoder) / Deteksi Kata Bangun `'Halo Meja'` (klasifikasi biner `1` = HALO MEJA, `0` = bukan HALO MEJA)
- **Dataset / Protokol:** `src.protokol.data.muat()` (`N_train=90`, `N_val=10`, bentuk `(N, 64, 100)`, `data_hash`: `3630886cc3b357c2dd05e21ffcb820f3`; catatan: `src/protokol/data.py` masih berupa pembangkit acak dummy sebelum integrasi ekstraksi arsip `.tar` oleh Penjaga Data)
- **Jumlah Parameter:** `82,466` parameter (`ConvAutoencoder2D` + `ClassifierHead`, konfigurasi `latent_dim=16`)

## Alasan optimizer

Menggunakan **AdamW** (`weight_decay=1e-4`, `lr_ae=1e-3`, `lr_clf=1e-3`) karena:
1. Laju belajar adaptif (*adaptive learning rate*) membantu konvergensi stabil pada lapisan konvolusi 2D yang memproses citra spektrogram Log-mel 64 pita yang memiliki variasi energi tidak seragam antar-pita frekuensi dan antar-frame waktu.
2. *Decoupled weight decay* pada AdamW memisahkan penalti L2 dari pembaruan momen gradien adaptif, sehingga efektif mencegah bobot encoder/decoder maupun *classifier head* membesar saat jumlah data latih terbatas (`N_train=90`).

## Regularisasi

1. **Denoising Input (Additive Gaussian Noise `std=0.15` + SpecAugment Time/Frequency Masking):** Saat tahap pra-latih (*pretraining*), masukan encoder dikorupsi dengan *noise* Gaussian serta penutupan pita frekuensi (maks. 8 pita) dan frame waktu (maks. 12 frame), sementara target rekonstruksi tetap citra spektrogram bersih. Tujuannya memaksa *bottleneck* laten mempelajari struktur utama suara alih-alih menghafal *noise* latar (seperti kipas).
2. **BatchNorm2d (AE) & LayerNorm (Classifier):** Menstabilkan distribusi aktivasi antar-lapisan konvolusi dan fitur gabungan `[z, err_mse, err_mae]`.
3. **Dropout (`p=0.3`):** Diterapkan sebelum proyeksi laten encoder dan di dalam `ClassifierHead` untuk mencegah ko-adaptasi fitur.
4. **Weight Decay (`1e-4`) via AdamW:** Membatasi norma bobot model.
5. **Early Stopping (`patience=6`):** Menghentikan pelatihan dan memulihkan bobot terbaik berdasarkan `val_rec_mse` (tahap AE) dan `val_bce` (tahap classifier).
6. **Penanganan Imbalance & Pencegahan Kebocoran Data:** Normalisasi `X` dan statistik error rekonstruksi `[err_mse, err_mae]` dihitung hanya dari `X_train`; `BCEWithLogitsLoss` diberi `pos_weight = n_neg / n_pos`.

## Pencarian hyperparameter (tabel)

Seluruh pencarian dijalankan pada `--seed 1` dengan skema *two-stage* (`epoch_ae=30`, `epoch_clf=40`, `patience=6`, `dropout=0.3`, `weight_decay=1e-4`):

| Eksperimen | `latent_dim` | `lr_ae` | `lr_clf` | `batch` | `noise_std` | Parameter | `val_acc` | `val_macro_f1` | `val_recall` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HP-1 (Terpilih)** | **16** | **1e-3** | **1e-3** | **32** | **0.15** | **82,466** | **0.600000** | **0.523810** | **0.7143** |
| HP-2 | 32 | 1e-3 | 1e-3 | 32 | 0.15 | 115,762 | 0.500000 | 0.450549 | 0.5714 |
| HP-3 | 64 | 1e-3 | 1e-3 | 32 | 0.15 | 182,354 | 0.600000 | 0.523810 | 0.7143 |
| HP-4 | 32 | 3e-4 | 3e-4 | 16 | 0.15 | 115,762 | 0.500000 | 0.450549 | 0.5714 |
| HP-5 | 32 | 1e-3 | 3e-3 | 16 | 0.10 | 115,762 | 0.600000 | 0.375000 | 0.8571 |

`HP-1` dipilih sebagai konfigurasi akhir karena mencapai `val_acc` (`0.600000`) dan `val_macro_f1` (`0.523810`) tertinggi bersama `HP-3`, namun dengan *bottleneck* lebih ringkas (`82,466` vs `182,354` parameter, >2x lebih kecil).

## Ablation (>= 2)

Seluruh uji ablasi dijalankan dari konfigurasi terbaik (`HP-1`, `--seed 1`) dengan mengubah tepat satu komponen:

| Varian Ablasi | Flag | Parameter | `val_acc` | `val_macro_f1` | `val_recall` | Perubahan `val_macro_f1` vs Dasar |
|---|---|---:|---:|---:|---:|---:|
| Konfigurasi Dasar (`HP-1`, *Two-Stage Denoising AE*) | *(default)* | 82,466 | 0.600000 | 0.523810 | 0.7143 | — |
| **Ablasi 1:** Tanpa Denoising & SpecAugment | `--tanpa-denoising` | 82,466 | 0.600000 | 0.375000 | 0.8571 | `-0.148810` |
| **Ablasi 2:** Tanpa Fitur Error Rekonstruksi (`z` saja) | `--tanpa-error` | 82,402 | 0.500000 | 0.333333 | 0.7143 | `-0.190477` |
| **Ablasi 3:** *Joint Fine-Tuning* (`L_cls + 0.5 * L_rec`) | `--joint-finetune` | 82,466 | 0.700000 | 0.600000 | 0.8571 | `+0.076190` |

Temuan ablasi:
1. Menghapus *denoising* (`--tanpa-denoising`) menurunkan `val_macro_f1` sebesar `0.148810` karena classifier cenderung berat ke satu kelas (`val_recall=0.8571` tetapi *false alarm* naik ke `3600.00/jam`).
2. Menghapus statistik error rekonstruksi `[err_mse, err_mae]` (`--tanpa-error`) menurunkan baik `val_acc` (`0.60` -> `0.50`) maupun `val_macro_f1` (`0.523810` -> `0.333333`), menunjukkan sinyal batas rekonstruksi membantu pemisahan kelas.
3. Membuka encoder+decoder untuk *joint fine-tuning* (`--joint-finetune`) meningkatkan `val_acc` ke `0.700000` dan `val_macro_f1` ke `0.600000`.

## Hasil 3 seed konfigurasi akhir

Perintah reproduksi:
```bash
python models/123450099/run.py --seed 1
python models/123450099/run.py --seed 2
python models/123450099/run.py --seed 3
```

| Seed | `val_acc` | `val_macro_f1` | `val_recall` | `val_alarm_palsu_per_jam` | Durasi (s) | Perangkat |
|:---:|---:|---:|---:|---:|---:|---|
| 1 | 0.600000 | 0.523810 | 0.7143 | 2400.00 | 12.6 | cpu laptop |
| 2 | 0.600000 | 0.375000 | 0.8571 | 3600.00 | 15.8 | cpu laptop |
| 3 | 0.600000 | 0.375000 | 0.8571 | 3600.00 | 10.9 | cpu laptop |
| **Rerata ± SD (sampel)** | **0.600000 ± 0.000000** | **0.424603 ± 0.085915** | **0.8095** | **3200.00** | **13.10** | `data_hash`: `3630886cc3b357c2dd05e21ffcb820f3` |
