# Catatan Model 123450003

- **TIM:** TIM 3 PRISMA
- **Jalur / Tugas:** Transfer Learning (TL) / Deteksi Biner Kata Bangun 'Halo Meja'

## Alasan Optimizer

Menggunakan **SGD** (lr=0.01, momentum=0.9, weight_decay=1e-4) karena memberikan kestabilan lebih baik dibandingkan AdamW/Adam pada fine-tuning layer4 ResNet18 di dataset sangat kecil (160 sampel latih). Adam dengan *adaptive learning rate* cenderung overfitting lebih cepat pada dataset ukuran ini karena second-moment estimate terlalu menyesuaikan noise statistik kecil. Pemilihan SGD didasarkan pada suite eksperimen M06 (11 run) yang membandingkan strategi, optimizer, LR, batch, dan augmentasi.

Alternatif yang diuji:
- **AdamW lr=1e-4** (val_macro_f1=0.608): Adaptif namun kurang stabil, terutama pada strategi `partial`.
- **Adam lr=2e-4** (val_macro_f1=0.588): Lebih fleksibel namun tetap di bawah SGD.

## Regularisasi

1. **Weight Decay (1e-4):** Mencegah overfitting pada dataset kecil melalui penalti norma L2 pada semua parameter terlatih.
2. **Dropout(0.3):** Pada head sebelum Linear classifier — mencegah co-adaptasi neuron pada fitur ResNet yang sangat kaya.
3. **Label Smoothing (0.05):** Menghaluskan distribusi target sehingga model tidak terlalu yakin (over-confident) pada prediksi kelas dominan.
4. **Early Stopping (patience=6):** Menyimpan bobot epoch dengan `val_macro_f1` terbaik — lebih tepat dari `val_loss` untuk data tidak seimbang (rasio 1:3).
5. **Normalisasi per-sample CMVN:** Menghilangkan bias energi latar (kipas) per segmen sebelum input ke ResNet.
6. **Pembekuan BatchNorm saat block beku:** Menghindari pergeseran statistik BN dari bobot pralatih ImageNet ketika fine-tuning hanya sebagian layer.

## Pencarian Hyperparameter

Suite eksperimen M06 (seed 42, 11 run total):

| Eksperimen | Strategi | Opt | LR | Batch | Aug | Val Acc | Val F1 (macro) | Recall+ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M06-from-scratch | scratch | AdamW | 5e-4 | 16 | ringan | 0.594 | 0.434 | 0.125 |
| M06-frozen | frozen | AdamW | 5e-4 | 16 | ringan | 0.750 | 0.429 | 0.000 |
| M06-partial | partial | AdamW | 1e-4 | 16 | ringan | 0.719 | 0.608 | 0.375 |
| M06-full | full | AdamW | 5e-5 | 16 | ringan | 0.750 | 0.526 | 0.125 |
| **HP-01-sgd (Terbaik)** | partial | SGD | 1e-2 | 16 | tanpa | **0.750** | **0.667** | **0.500** |
| HP-02-adam-2e-4 | partial | Adam | 2e-4 | 16 | ringan | 0.656 | 0.588 | 0.500 |
| HP-03-adamw-1e-4 | partial | AdamW | 1e-4 | 16 | ringan | 0.656 | 0.559 | 0.375 |

**Konfigurasi terpilih:** `partial`, SGD lr=0.01, batch=16, tanpa augmentasi.

## Ablation

Ablation augmentasi (strategi=partial, opt=SGD, lr=0.01, batch=16):

| Konfigurasi | Val Acc | Val Macro F1 | Recall+ | Kesimpulan |
| :--- | :---: | :---: | :---: | :--- |
| **Tanpa augmentasi (TERBAIK)** | **0.750** | **0.667** | **0.500** | Signal sudah cukup bervariasi antar peserta |
| SpecAugment ringan (1 mask F+T, p=0.5) | 0.563 | 0.547 | 0.750 | Meningkatkan recall tapi menurunkan F1 overall |
| SpecAugment agresif (3 mask, noise, shift) | 0.750 | 0.429 | 0.000 | Kolaps ke kelas mayoritas — augmentasi merusak |

Pelajaran: Dataset ini sudah mengandung variasi alami (8 peserta, 2 kipas, 4 kali ulangan) yang cukup sebagai regularisasi implisit. Augmentasi tambahan merusak sinyal diskriminatif yang tipis.

## Hasil 3 Seed Konfigurasi Akhir

Konfigurasi final: `partial`, SGD lr=0.01, epoch=10, batch=16, tanpa augmentasi, patience=6.

| Seed | Val Acc | Val Macro F1 | Durasi (s) |
| :---: | :---: | :---: | :---: |
| `--seed 1` | 0.750 | 0.667 | ~154 |
| `--seed 2` | 0.719 | 0.663 | ~141 |
| `--seed 3` | 0.625 | 0.564 | ~137 |
| **Rata-rata** | **0.698 ± 0.055** | **0.631 ± 0.055** | ~144 |

Variasi seed 3 lebih rendah (val_acc=0.625) — normal karena validasi hanya 32 sampel (8 segmen positif). Kesimpulan SGD lebih stabil dibanding AdamW+SA (rata-rata AdamW: val_acc=0.667±0.090, val_f1=0.544±0.075).
