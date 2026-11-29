# Catatan model 123450124

- **Jalur:** `rnn` (`BiGRU + mean_max pooling`)
- **Kasus:** Deteksi kata bangun *"Halo Meja"* (`1` = `HALO MEJA`, `0` = `halo teman` / `meja makan` / `(diam)`)
- **Masukan:** Spektrogram Log-Mel `(64, 100)` ditranspos ke deret waktu `(T=100, E=64)`
- **Protokol aktif di `main` (`src.protokol.data.muat()`):** `90` latih / `10` validasi (`data_hash = 3630886cc3b357c2dd05e21ffcb820f3`), sedangkan studi tuning & ablation di bawah juga diuji pada ekstraksi 256 rekaman WAV asli tim (latih `P03..P08` 192 sampel, validasi `P02` 32 sampel, uji `P01` 32 sampel).

## Alasan optimizer

Konfigurasi akhir memakai **`AdamW`** (`lr = 1e-3`, `weight_decay = 1e-2`) dipasangkan dengan penjadwal **`CosineAnnealingLR`** (`T_max = 45` epoch).

1. **Mengapa bukan `SGD` polos:** Pada sel rekuren bergerbang (`GRU`/`LSTM`), gradien terhadap bobot gerbang *update*/*reset* dan parameter proyeksi keluaran memiliki skala yang jauh berbeda serta dipengaruhi derau latar kipas (`kipas=255`). Laju belajar adaptif per-parameter pada keluarga Adam mempercepat konvergensi pada jumlah batch kecil (6 batch/epoch untuk 192 sampel latih) tanpa penalaan momentum manual yang rapuh.
2. **Mengapa `AdamW` alih-alih `Adam` standar:** Pada `Adam` standar, penalti $L_2$ ikut terskalakan oleh estimasi variansi gradien ($v_t$) sehingga peluruhan bobot tidak merata. `AdamW` memisahkan (*decouple*) *weight decay* dari pembaruan adaptif, menjaga regularisasi bobot rekuren tetap efektif pada dataset berukuran kecil (192 sampel).
3. **Jadwal `CosineAnnealingLR`:** Menurunkan laju belajar secara mulus menuju akhir epoch sehingga checkpoint berdasarkan `val_loss` terendah lebih stabil antar-seed.

## Regularisasi

Dengan ukuran latih terbatas (192 sampel, rasio kelas positif:negatif = `1:3`), diterapkan lima lapis pengendalian overfitting dan stabilitas gradien:

1. **LayerNorm (`input_norm` & `head`) + Dropout (`0.3`):** Menstabilkan distribusi energi antar-pita mel dan mencegah ketergantungan berlebih pada fitur pembicara tertentu sebelum lapisan klasifikasi linear.
2. **Decoupled Weight Decay (`1e-2` pada `AdamW`):** Menahan pertumbuhan norma bobot matriks rekuren $W_{ih}, W_{hh}$.
3. **Gradient Clipping (`max_norm = 1.0`, norma L2 dicatat sebelum pemotongan ala M07/M08):** Membatasi lonjakan gradien rekuren (pada run akhir `grad_norm_mean = 2,3651`, `grad_norm_max` hingga `10,9073`).
4. **SpecAugment + Geser Waktu Ringan (khusus latih):** Pergeseran waktu acak $\pm 8$ frame, *time masking* hingga 12 frame, *frequency masking* hingga 8 pita mel, serta derau Gaussian ($\sigma = 0{,}05$).
5. **Class-Weighted Cross-Entropy (`[0.667, 2.0]` dari frekuensi data latih):** Mengompensasi ketimpangan kelas `48` positif vs `144` negatif agar model tidak runtuh memprediksi kelas mayoritas.

## Pencarian hyperparameter (tabel)

Seluruh kandidat dijalankan pada arsitektur `BiGRU + mean_max` dengan 3 seed (`1, 2, 3`, `batch_size = 32`, `clip = 1.0`). Skor dilaporkan sebagai rerata $\pm$ simpangan baku (`ddof=0`) pada data validasi (`P02`, `n = 32`).

| Kandidat | Hidden | LR | Dropout | Weight Decay | Epoch | Total Params | `val_macro_f1` | `val_acc` | `val_loss` | Durasi/run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H32_lr1e-3_do0.3_wd1e-2_ep45` | 32 | `1e-3` | 0.3 | `1e-2` | 45 | 19,458 | `0.5920 ± 0.1236` | `0.7188 ± 0.0000` | 0.6047 | 9.98 |
| `H48_lr1e-3_do0.3_wd1e-2_ep45` | 48 | `1e-3` | 0.3 | `1e-2` | 45 | 33,730 | `0.7100 ± 0.0427` | `0.7812 ± 0.0255` | 0.5709 | 11.03 |
| **`H64_lr1e-3_do0.3_wd1e-2_ep45` (terpilih)** | **64** | **`1e-3`** | **0.3** | **`1e-2`** | **45** | **51,074** | **`0.7751 ± 0.0377`** | **`0.8438 ± 0.0255`** | **0.4758** | **12.05** |
| `H48_lr5e-4_do0.3_wd1e-2_ep45` | 48 | `5e-4` | 0.3 | `1e-2` | 45 | 33,730 | `0.5606 ± 0.0893` | `0.5938 ± 0.1112` | 0.6661 | 11.20 |
| `H48_lr2e-3_do0.3_wd1e-2_ep45` | 48 | `2e-3` | 0.3 | `1e-2` | 45 | 33,730 | `0.7417 ± 0.0868` | `0.8542 ± 0.0390` | 0.4742 | 11.02 |
| `H48_lr1e-3_do0.2_wd1e-3_ep45` | 48 | `1e-3` | 0.2 | `1e-3` | 45 | 33,730 | `0.6469 ± 0.0469` | `0.7500 ± 0.0442` | 0.5420 | 11.14 |
| `H48_lr1e-3_do0.4_wd1e-2_ep35` | 48 | `1e-3` | 0.4 | `1e-2` | 35 | 33,730 | `0.5853 ± 0.0593` | `0.6146 ± 0.0780` | 0.6344 | 8.66 |
| `H48_lr1e-3_do0.3_wd1e-2_ep60` | 48 | `1e-3` | 0.3 | `1e-2` | 60 | 33,730 | `0.6763 ± 0.0623` | `0.7812 ± 0.0510` | 0.5074 | 14.95 |

## Ablation (>= 2)

### Ablation 1: Perbandingan adil keluarga sel (`BiRNN` vs `BiGRU` vs `BiLSTM`) dengan penyetaraan anggaran parameter (ala Modul 08)

Rumus analitik parameter `parameter_teori` diverifikasi **100% cocok** terhadap `sum(p.numel())` PyTorch untuk seluruh sel (`rnn`, `gru`, `lstm`), arah, dan mode pooling. Anggaran disetarakan terhadap `BiGRU (H=64)` (`51,074` parameter; selisih maksimum $\le 0{,}70\%$):

| Model | Hidden | Encoder Params | Head+Norm Params | Total Params | Selisih Budget | `val_macro_f1` | `val_acc` | `grad_norm_mean` | Durasi/run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Bi-RNN` | 127 | 49,022 | 2,162 | 51,184 | `+0.22%` | `0.6026 ± 0.0407` | `0.7917 ± 0.0147` | 3.481 | 7.63 |
| **`Bi-GRU` (terpilih)** | **64** | **49,920** | **1,154** | **51,074** | **`+0.00%`** | **`0.7751 ± 0.0377`** | **`0.8438 ± 0.0255`** | **2.365** | **12.05** |
| `Bi-LSTM` | 53 | 50,456 | 978 | 51,434 | `+0.70%` | `0.7060 ± 0.0496` | `0.7812 ± 0.0510` | 2.038 | 4.81 |

**Temuan:** Pada anggaran ~51k parameter, `Bi-GRU (H=64)` unggul `+0,0691` macro-F1 atas `Bi-LSTM (H=53)` dan `+0,1725` atas `Bi-RNN (H=127)` dengan simpangan baku paling rendah (`0,0377`).

### Ablation 2: Arah pembacaan sekuens & temporal pooling (`M07/M08` vs `mean_max`)

| Varian | Total Params | `val_macro_f1` | `val_acc` | `val_recall` | `val_fpr` |
|---|---:|---:|---:|---:|---:|
| **`BiGRU + mean_max` (utama)** | **51,074** | **`0.7751 ± 0.0377`** | **`0.8438 ± 0.0255`** | **0.583** | **0.069** |
| `BiGRU + mean` | 50,562 | `0.6722 ± 0.0142` | `0.7917 ± 0.0147` | 0.375 | 0.069 |
| `BiGRU + last` | 50,562 | `0.3938 ± 0.0606` | `0.5104 ± 0.0780` | 0.167 | 0.375 |
| `UniGRU + last (h_n[-1])` | 25,346 | `0.4078 ± 0.0071` | `0.5938 ± 0.0675` | 0.083 | 0.236 |

**Temuan:** Mengambil hanya langkah akhir (`last` / `h_n[-1]` ala klasifikasi teks M07/M08) gagal pada spektrogram 2,5 detik (`0,3938–0,4078`) karena ucapan *"Halo Meja"* muncul di tengah jendela dan memudar sebelum frame ke-100; `mean_max` menangkap aktivasi fonem lokal di mana pun posisinya.

### Ablation 3: Komponen regularisasi, augmentasi, class weight & clipping

| Varian | `val_macro_f1` | `val_acc` | `val_recall` | `val_fpr` | `grad_norm_mean` / `max` |
|---|---:|---:|---:|---:|---:|
| **Konfigurasi Penuh** | **`0.7751 ± 0.0377`** | **`0.8438 ± 0.0255`** | **0.583** | **0.069** | `2.365 / 8.43` |
| Tanpa SpecAugment | `0.6604 ± 0.0226` | `0.8125 ± 0.0000` | 0.292 | 0.014 | `1.498 / 8.62` |
| Tanpa Dropout & Weight Decay | `0.7255 ± 0.0271` | `0.8333 ± 0.0147` | 0.417 | 0.028 | `1.764 / 8.56` |
| Tanpa Gradient Clipping | `0.7724 ± 0.0317` | `0.8333 ± 0.0295` | 0.625 | 0.097 | `2.391 / 8.57` |
| Tanpa Class Weight | `0.5403 ± 0.0102` | `0.7708 ± 0.0147` | 0.125 | 0.014 | `1.846 / 10.48` |

## Hasil 3 seed konfigurasi akhir

Konfigurasi akhir: `BiGRU(input=64, hidden=64) + mean_max + LayerNorm + Dropout(0.3)`, `AdamW(lr=1e-3, wd=1e-2)`, `CosineAnnealingLR`, `epochs=45`, `batch=32`, `clip=1.0`, `SpecAugment`, `class_weight`.

### A. Hasil resmi 3 seed pada `src.protokol.data.muat()` cabang `main` (`n_val = 10`, `data_hash = 3630886cc3b357c2dd05e21ffcb820f3`)

| Run | Seed | `val_acc` | `val_macro_f1` | `val_recall` | `val_fpr` | Durasi model (s) |
|---|---:|---:|---:|---:|---:|---:|
| `BiGRU-H64` (`main`) | 1 | 0.400000 | 0.375000 | 0.4286 | 0.6667 | 10.6 |
| `BiGRU-H64` (`main`) | 2 | 0.800000 | 0.761905 | 0.8571 | 0.3333 | 9.1 |
| `BiGRU-H64` (`main`) | 3 | 0.800000 | 0.791667 | 0.7143 | 0.0000 | 8.1 |
| **Rerata ± SB (3 seed, `main`)** | **1–3** | **`0.6667 ± 0.1886`** | **`0.6429 ± 0.1898`** | **`0.6667 ± 0.1782`** | **`0.3333 ± 0.2722`** | **9.3** |

- `results/123450124/metrics.json` menyimpan run `seed = 3` (`val_acc = 0.8`, `val_macro_f1 = 0.791667`, `durasi_detik = 13.4`, `data_hash = 3630886cc3b357c2dd05e21ffcb820f3`, `n_val = 10`, `n_test = 0`).

### B. Hasil 3 seed pada 256 rekaman WAV asli Tim 3 (`n_val = 32` partisipan `P02`, offset `+8,0 s`)

| Run | Seed | `val_acc` | `val_macro_f1` | `val_recall` | `val_fpr` | Durasi (s) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline starter (`src.common.baseline`) | 2026 | 0.468750 | 0.468231 | — | — | 1.5 |
| `BiGRU-H64` | 1 | 0.843750 | 0.782313 | 0.6250 | 0.0833 | 12.1 |
| `BiGRU-H64` | 2 | 0.812500 | 0.725714 | 0.5000 | 0.0833 | 12.0 |
| `BiGRU-H64` | 3 | 0.875000 | 0.817143 | 0.6250 | 0.0417 | 12.1 |
| **Rerata ± SB (3 seed, audio asli)** | **1–3** | **`0.8438 ± 0.0255`** | **`0.7751 ± 0.0377`** | **`0.5833 ± 0.0589`** | **`0.0694 ± 0.0196`** | **12.1** |

- Keunggulan terhadap baseline starter pada audio asli: **`+0,3068` pada `val_macro_f1`** (`0,7751` vs `0,4682`) dan **`+0,3750` pada `val_acc`** (`0,8438` vs `0,4688`), dengan waktu latih ~12 detik per run (jauh di bawah anggaran 20 menit CPU).
