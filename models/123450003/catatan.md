# Catatan Model 123450003

- **TIM:** TIM 3 PRISMA
- **Jalur / Tugas:** Transfer Learning (TL — ResNet18 `ImageNet1K_V1`) / Deteksi Kata Bangun `'Halo Meja'`
- **Protokol / Sidik Data:** `src.protokol.data.muat()` (`N_train=160`, `N_val=32`, `N_test=64` tidak disentuh di Sprint 2, `data_hash = 3630886cc3b357c2dd05e21ffcb820f3`)

## Alasan Optimizer

Menggunakan **SGD** (`lr=0.01`, `momentum=0.9`, `weight_decay=1e-4`) karena memberikan kestabilan lebih baik dibandingkan AdamW/Adam pada *fine-tuning* `layer4` ResNet18 di dataset sangat kecil (160 sampel latih). Adam dengan *adaptive learning rate* cenderung *overfitting* lebih cepat pada dataset ukuran ini karena *second-moment estimate* terlalu menyesuaikan *noise* statistik kecil. Pemilihan SGD didasarkan pada suite eksperimen M06 (11 run) yang membandingkan strategi, optimizer, LR, batch, dan augmentasi.

Alternatif yang diuji pada Sprint 1:
- **AdamW lr=1e-4** (`val_macro_f1=0.608`): Adaptif namun kurang stabil, terutama pada strategi `partial`.
- **Adam lr=2e-4** (`val_macro_f1=0.588`): Lebih fleksibel namun tetap di bawah SGD.

## Regularisasi

1. **Weight Decay (`1e-4`):** Mencegah overfitting pada dataset kecil melalui penalti norma L2 pada semua parameter terlatih.
2. **Dropout(`0.3`):** Pada head sebelum *Linear classifier* — mencegah ko-adaptasi neuron pada fitur ResNet yang sangat kaya.
3. **Label Smoothing (`0.05`):** Menghaluskan distribusi target sehingga model tidak terlalu yakin (*over-confident*) pada prediksi kelas dominan.
4. **Early Stopping (`patience=6`):** Menyimpan bobot epoch dengan `val_macro_f1` terbaik — lebih tepat dari `val_loss` untuk data tidak seimbang (rasio 1:3).
5. **Normalisasi per-sample CMVN:** Menghilangkan bias energi latar (kipas) per segmen sebelum input ke ResNet.
6. **Pembekuan BatchNorm saat blok beku:** Menghindari pergeseran statistik BN dari bobot pralatih ImageNet ketika *fine-tuning* hanya sebagian layer.

## Pencarian Hyperparameter (Sprint 1)

Suite eksperimen M06 (`seed=1`, 11 run total):

| Eksperimen | Strategi | Opt | LR | Batch | Aug | Val Acc | Val F1 (macro) | Recall+ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M06-from-scratch | scratch | AdamW | 5e-4 | 16 | ringan | 0.594 | 0.434 | 0.125 |
| M06-frozen | frozen | AdamW | 5e-4 | 16 | ringan | 0.750 | 0.429 | 0.000 |
| M06-partial | partial | AdamW | 1e-4 | 16 | ringan | 0.719 | 0.608 | 0.375 |
| M06-full | full | AdamW | 5e-5 | 16 | ringan | 0.750 | 0.526 | 0.125 |
| **HP-01-sgd (Terbaik)** | partial | SGD | 1e-2 | 16 | tanpa | **0.750** | **0.667** | **0.500** |
| HP-02-adam-2e-4 | partial | Adam | 2e-4 | 16 | ringan | 0.656 | 0.588 | 0.500 |
| HP-03-adamw-1e-4 | partial | AdamW | 1e-4 | 16 | ringan | 0.656 | 0.559 | 0.375 |

## Ablation Sprint 2 (seed = 1)

Seluruh uji ablasi Sprint 2 dijalankan dari skrip [`models/123450003/eksperimen_sprint2.py`](eksperimen_sprint2.py) pada `seed=1` (hasil lengkap di `results/123450003/sprint2_ablation.json`).

### Ablation 1 (Utama): Sebelum vs Sesudah Koreksi Label (+2 per partisipan)

Menguji hipotesis ketidaksinkronan label kondisi terhadap interval audio: `A0` memakai pasangan `label[i] -> audio[i]` apa adanya (`N_tr=160, N_val=32`), sedangkan `A1` menggeser `label[i] -> audio[i+2]` dalam blok partisipan yang sama (membuang 2 kondisi batas akhir per partisipan agar tidak bocor antar-partisipan, `N_tr=150, N_val=30`).

| Varian | Pergeseran | `N_tr` / `N_val` | `val_recall` | Salah Picu Pengecoh | Salah Picu Latar `(diam)` | `val_macro_f1` | `val_acc` |
|---|---|---:|---:|---:|---:|---:|---:|
| **A0** | Tanpa geser (`+0`) | 160 / 32 | 0.5000 | 0.0625 (1/16) | 0.3750 (3/8) | 0.6667 | 0.7500 |
| **A1** | Geser `+2` per partisipan | 150 / 30 | 0.4286 | **0.0000 (0/15)** | **0.0000 (0/8)** | **0.7600** | **0.8667** |

**Kesimpulan:** Koreksi geser `+2` per partisipan (`A1`) menghilangkan seluruh salah picu baik pada frasa pengecoh (`0/15`) maupun latar diam (`0/8`) serta menaikkan `val_macro_f1` dari `0.6667` ke `0.7600`, membuktikan pada `A0` terdapat ketidaksinkronan label yang memicu alarm palsu pada kondisi diam.

### Ablation 2 (Utama): Kelas Biner (`K0`) vs Tiga Kelas Pengecoh Tegas (`K1`)

Membandingkan `K0` biner (`0=non-target`, `1=HALO MEJA`) dengan `K1` tiga kelas (`0=latar (diam)`, `1=HALO MEJA`, `2=pengecoh halo teman & meja makan`) pada data protokol resmi (`N_tr=160, N_val=32`), menggunakan probabilitas `P(HALO MEJA)` untuk keputusan biner.

| Varian | Ambang Evaluasi | `val_recall` | Salah Picu Pengecoh | Salah Picu Latar | `val_macro_f1` | `val_acc` |
|---|---|---:|---:|---:|---:|---:|
| **K0 (Biner)** | `argmax` (`0.50`) | 0.5000 | **0.0625 (1/16)** | 0.3750 | **0.6667** | **0.7500** |
| **K1 (3-Kelas)** | `argmax` | 0.6250 | 0.3125 (5/16) | 0.5000 | 0.5844 | 0.6250 |
| **K1 (3-Kelas)** | `0.50` | 0.6250 | 0.2500 (4/16) | 0.5000 | 0.6102 | 0.6562 |
| **K0 (Biner)** | `T1` terbaik (`0.30`) | **0.6250** | **0.1250 (2/16)** | 0.5000 | **0.6632** | **0.7188** |
| **K1 (3-Kelas)** | `T1` terbaik (`0.45`) | 0.6250 | 0.2500 (4/16) | 0.5000 | 0.6102 | 0.6562 |

**Kesimpulan:** Pada tingkat `val_recall` setara (`0.6250`) dan batas salah picu `<= 0.40`, `K0` biner jauh lebih selektif terhadap frasa pengecoh dibandingkan `K1` 3-kelas (`0.1250` vs `0.2500`), sehingga `K0` dipertahankan sebagai representasi kelas terbaik.

### Ablation 3: Sweep Ambang Keputusan (`T0` vs `T1`)

Menyapu ambang probabilitas `P(HALO MEJA)` pada validasi untuk memilih `T1` (target salah picu pengecoh `<= 0.40`, memaksimalkan `val_recall` lalu `val_macro_f1`).

#### Kurva Sweep Ambang (`K0-biner`, `seed=1`, `N_val=32`)

| Ambang ($\tau$) | `val_recall` | Salah Picu Pengecoh | Salah Picu Latar | `val_fpr` | `val_macro_f1` | `val_acc` | Est. FAH kondisi (/jam) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.6250 | 0.2500 (4/16) | 0.5000 | 0.3333 | 0.6102 | 0.6562 | 1200.0 |
| 0.20 | 0.6250 | 0.1875 (3/16) | 0.5000 | 0.2917 | 0.6364 | 0.6875 | 1050.0 |
| **0.30 (T1 terpilih)** | **0.6250** | **0.1250 (2/16)** | 0.5000 | 0.2500 | **0.6632** | 0.7188 | 900.0 |
| 0.35 | 0.6250 | 0.1250 (2/16) | 0.5000 | 0.2500 | 0.6632 | 0.7188 | 900.0 |
| 0.40 | 0.6250 | 0.1250 (2/16) | 0.5000 | 0.2500 | 0.6632 | 0.7188 | 900.0 |
| 0.45 | 0.5000 | 0.1250 (2/16) | 0.3750 | 0.2083 | 0.6395 | 0.7188 | 750.0 |
| **0.50 (T0 Sprint 1)** | 0.5000 | 0.0625 (1/16) | 0.3750 | 0.1667 | 0.6667 | 0.7500 | 600.0 |
| 0.55 | 0.3750 | 0.0625 (1/16) | 0.3750 | 0.1667 | 0.6082 | 0.7188 | 600.0 |
| 0.60 | 0.3750 | 0.0625 (1/16) | 0.2500 | 0.1250 | 0.6343 | 0.7500 | 450.0 |
| 0.70 | 0.2500 | 0.0625 (1/16) | 0.2500 | 0.1250 | 0.5656 | 0.7188 | 450.0 |
| 0.80 | 0.2500 | 0.0625 (1/16) | 0.2500 | 0.1250 | 0.5656 | 0.7188 | 450.0 |
| 0.90 | 0.1250 | 0.0000 (0/16) | 0.2500 | 0.0833 | 0.5060 | 0.7188 | 300.0 |

*(Catatan pembanding: pada kurva `K1-tiga-kelas`, ambang ketat `0.80` sempat mencapai `salah_picu_pengecoh=0.0000` dan `val_macro_f1=0.6923`, tetapi `val_recall` turun ke `0.3750`.)*

**Kesimpulan:** Penurunan ambang dari `T0=0.50` ke `T1=0.30` meningkatkan `val_recall` sebesar `+0.1250` (`0.5000 -> 0.6250`) dengan salah picu pengecoh tetap rendah di `0.1250` (2/16, jauh di bawah target `<= 0.40`).

### Ablation 4: Kepala Saja / Fine-Tune Hemat vs Sprint 1 (`L0` vs `L1a` vs `L1b`)

Diukur pada konfigurasi pemenang (`K0-biner`, `thr=0.30`, `SGD lr=0.01`, `seed=1`):

| Varian | Strategi | Epoch | Param Terlatih | Durasi (s) | `val_recall` | Salah Picu Pengecoh | `val_macro_f1` | `val_acc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **L0 (Terpilih)** | `partial` (`layer4+fc`) | 10 | 8,394,754 | 87.9 | **0.6250** | **0.1250 (2/16)** | **0.6632** | **0.7188** |
| **L1a** | `frozen` (kepala saja) | 10 | 1,026 | 67.9 | 0.7500 | 0.6875 (11/16) | 0.3750 | 0.3750 |
| **L1b** | `partial` hemat | 5 | 8,394,754 | **42.6** | 0.2500 | 0.2500 (4/16) | 0.5429 | 0.6875 |

**Kesimpulan:** Strategi `L0` (`partial` 10 epoch) wajib dipertahankan karena pembekuan penuh (`L1a`) gagal membedakan kata bangun dari pengecoh (`0.6875`) dan pemotongan ke 5 epoch (`L1b`) belum konvergen (`val_recall=0.2500`).

### Ablation Tambahan Sprint 1: Augmentasi SpecAugment (`seed=1`, `partial`, SGD `lr=0.01`, `argmax`)

| Konfigurasi | Val Acc | Val Macro F1 | Recall+ | Kesimpulan |
| :--- | :---: | :---: | :---: | :--- |
| **Tanpa augmentasi (TERBAIK)** | **0.750** | **0.667** | **0.500** | Sinyal sudah cukup bervariasi antar peserta |
| SpecAugment ringan (1 mask F+T, p=0.5) | 0.563 | 0.547 | 0.750 | Meningkatkan recall tapi menurunkan F1 overall |
| SpecAugment agresif (3 mask, noise, shift) | 0.750 | 0.429 | 0.000 | Kolaps ke kelas mayoritas — augmentasi merusak |

## Pengukuran ONNX (Pra-Kunci B-min)

Model akhir (`L0-partial-10ep`, ResNet18 `224x224` 3-kanal) diekspor ke ONNX (`opset 17`) dan diuji menggunakan `onnxruntime` (`CPUExecutionProvider`, `intra_op_num_threads=1`, 10 warmup + 50 iterasi):

- **Ukuran berkas ONNX:** `43,652.99 KB` (~42.6 MB)
- **Latensi inferensi CPU (1 klip 1 detik):** rerata `128.62 ms`, median (`p50`) `131.01 ms`, `p95` `156.14 ms`
- **Selisih numerik maks vs PyTorch:** `3e-06`

## Hasil 3 Seed Konfigurasi Akhir (Sprint 2)

Konfigurasi final yang dikunci sebagai default `models/123450003/run.py`:
`partial` (`layer4 + fc`), mode kelas `biner`, SGD `lr=0.01`, `momentum=0.9`, `weight_decay=1e-4`, `epoch=10`, `batch=16`, tanpa augmentasi, `patience=6`, `threshold=0.30` (tanpa `--final`).

| Seed | `val_acc` | `val_macro_f1` | `val_recall` | Salah Picu Pengecoh | Durasi (s) | Perangkat |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `--seed 1` | 0.718750 | 0.663158 | 0.6250 | 0.1250 (2/16) | 101.7 | cpu |
| `--seed 2` | 0.625000 | 0.584416 | 0.6250 | 0.3750 (6/16) | 97.3 | cpu |
| `--seed 3` | 0.593750 | 0.573333 | 0.7500 | 0.3125 (5/16) | 96.9 | cpu |
| **Rerata ± SB (pop)** | **0.6458 ± 0.0531** | **0.6070 ± 0.0400** | **0.6667 ± 0.0589** | **0.2708 ± 0.1062** | **98.6 ± 2.2** | `data_hash`: `3630886cc3b357c2dd05e21ffcb820f3` |
| *(SB sampel, ddof=1)* | *(± 0.0651)* | *(± 0.0490)* | *(± 0.0722)* | *(± 0.1301)* | *(± 2.7)* | `n_val = 32`, `n_test = 0` |

## Batas Data & Evaluasi

1. **Alarm palsu per jam (FAH) kontinu belum dapat diukur langsung:** Rekaman program harian kontinu beserta anotasi kata bangunnya belum tersedia di workspace. Nilai FAH di tabel dihitung sebagai estimasi per kondisi eksperimen (asumsi 1 detik per sampel negatif), sedangkan selektivitas nyata terhadap ucapan non-target dilaporkan melalui metrik **salah picu pengecoh** (`halo teman` & `meja makan`).
2. **Ukuran split validasi protokol (`N_val=32`, 1 partisipan `P08`):** Hanya memuat 8 contoh positif dan 16 pengecoh, sehingga variasi antar-seed masih cukup terasa (mis. seed 2 dan 3 memiliki salah picu pengecoh `0.3750` dan `0.3125`, meski seluruhnya memenuhi batas `<= 0.40`).
3. **Batas kompatibilitas protokol Sprint 2:** `run.py` dan `results/123450003/metrics.json` mempertahankan pemuat protokol beku `src.protokol.data.muat()` (`data_hash = 3630886cc3b357c2dd05e21ffcb820f3`), sementara pembuktian koreksi pergeseran label `+2` (`A0` vs `A1`) didokumentasikan secara terpisah pada Ablation 1.

---

## Pembanding Non-DL — Catatan Analis (Sprint 2)

Sebagai **Analis Utama** (`123450003`), pembanding non-*deep learning* dijalankan ulang mengikuti DoD A Sprint 2 melalui [`models/123450003/baseline_nondl.py`](baseline_nondl.py) pada data validasi protokol yang sama (`src.protokol.data.muat()`, `N_tr=160`, `N_val=32`, `data_hash = 3630886cc3b357c2dd05e21ffcb820f3`), tanpa mengubah berkas starter [`src/common/baseline.py`](../../src/common/baseline.py).

### 1. Ablation Fitur & Bobot Kelas Non-DL (`seed=1`)

Menguji 4 representasi fitur (`flatten_raw` 6.400 dim, `logmel_stats` mean+std 128 dim, `mfcc_delta` DCT 20 koefisien + delta mean+std 80 dim, `cmvn_mfcc_temp` CMVN per-sampel + MFCC temporal 100 dim) serta 2 skema bobot kelas (`none` vs `balanced`) pada 3 pengklasifikasi ringan (`LogisticRegression`, `SVC` RBF, `RandomForestClassifier`). Seluruh hasil tersimpan di [`results/baseline/sprint2_ablation.json`](../../results/baseline/sprint2_ablation.json).

| Model | Fitur | Dim | Bobot Kelas | `val_acc` | `val_macro_f1` | `val_recall` | Salah Picu Pengecoh |
|---|---|---:|---|---:|---:|---:|---:|
| `starter_numpy_logreg` (`src/common/baseline.py`) | `flatten_raw` | 6.400 | `none` | 0.5000 | 0.4921 | 0.7500 | 0.4375 (7/16) |
| `logreg` | `flatten_raw` | 6.400 | `none` | 0.7812 | 0.5475 | 0.1250 | 0.0000 (0/16) |
| `logreg` | `flatten_raw` | 6.400 | `balanced` | 0.7188 | 0.5060 | 0.1250 | 0.1250 (2/16) |
| `logreg` | `logmel_stats` | 128 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| `logreg` | `logmel_stats` | 128 | `balanced` | 0.5625 | 0.5466 | 0.7500 | 0.3750 (6/16) |
| `logreg` | `mfcc_delta` | 80 | `none` | 0.8125 | 0.7500 | 0.6250 | 0.0625 (1/16) |
| `logreg` | `mfcc_delta` | 80 | `balanced` | 0.6562 | 0.6102 | 0.6250 | 0.3125 (5/16) |
| `logreg` | `cmvn_mfcc_temp` | 100 | `none` | 0.7500 | 0.6343 | 0.3750 | 0.1875 (3/16) |
| `logreg` | `cmvn_mfcc_temp` | 100 | `balanced` | 0.5000 | 0.4818 | 0.6250 | 0.5625 (9/16) |
| `svm_rbf` | `flatten_raw` | 6.400 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| `svm_rbf` | `flatten_raw` | 6.400 | `balanced` | 0.7812 | 0.5475 | 0.1250 | 0.0000 (0/16) |
| `svm_rbf` | `logmel_stats` | 128 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| `svm_rbf` | `logmel_stats` | 128 | `balanced` | 0.6250 | 0.5000 | 0.2500 | 0.3750 (6/16) |
| `svm_rbf` | `mfcc_delta` | 80 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| **`svm_rbf` (Terpilih)** | **`mfcc_delta`** | **80** | **`balanced`** | **0.8438** | **0.7823** | **0.6250** | **0.0625 (1/16)** |
| `svm_rbf` | `cmvn_mfcc_temp` | 100 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| `svm_rbf` | `cmvn_mfcc_temp` | 100 | `balanced` | 0.5312 | 0.4910 | 0.5000 | 0.4375 (7/16) |
| `rf` | `flatten_raw` | 6.400 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| `rf` | `flatten_raw` | 6.400 | `balanced` | 0.7812 | 0.5475 | 0.1250 | 0.0000 (0/16) |
| `rf` | `logmel_stats` | 128 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| `rf` | `logmel_stats` | 128 | `balanced` | 0.7188 | 0.6082 | 0.3750 | 0.1875 (3/16) |
| `rf` | `mfcc_delta` | 80 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| `rf` | `mfcc_delta` | 80 | `balanced` | 0.7812 | 0.6158 | 0.2500 | 0.0000 (0/16) |
| `rf` | `cmvn_mfcc_temp` | 100 | `none` | 0.7500 | 0.4286 | 0.0000 | 0.0000 (0/16) |
| `rf` | `cmvn_mfcc_temp` | 100 | `balanced` | 0.6875 | 0.4074 | 0.0000 | 0.0625 (1/16) |

**Kesimpulan Ablation Non-DL:**
1. **Dampak Fitur (`flatten_raw` vs `mfcc_delta`):** Fitur mentah `flatten_raw` (6.400 dimensi pada `N_tr=160`) menyebabkan seluruh model mengalami *curse of dimensionality* atau kolaps ke kelas mayoritas (`val_macro_f1 <= 0.5475`). Dekorrelasi spektral lewat DCT-II (`mfcc_delta`, 80 dimensi) menaikkan `val_macro_f1` secara konsisten di semua keluarga model (`logreg` `0.7500`, `rf` `0.6158`, `svm_rbf` `0.7823`). Sebaliknya, CMVN per-sampel sebelum MFCC (`cmvn_mfcc_temp`) justru menurunkan pemisahan non-DL (`0.4910` pada `svm_rbf`) karena menghilangkan informasi level energi global yang masih membedakan ucapan dari latar `(diam)`.
2. **Dampak Bobot Kelas (`none` vs `balanced`):** Pada `svm_rbf` dan `rf`, ketiadaan bobot kelas (`none`) membuat seluruh prediksi kolaps ke kelas `0` (`val_recall=0.0000`, `val_macro_f1=0.4286`). Pengaktifan `class_weight='balanced'` memulihkan sensitivitas kelas positif; kombinasi `svm_rbf + mfcc_delta + balanced` menghasilkan `val_acc=0.8438`, `val_macro_f1=0.7823`, `val_recall=0.6250`, dan salah picu pengecoh hanya `0.0625` (1/16).

### 2. Hasil 3 Seed Konfigurasi Akhir Non-DL (`svm_rbf + mfcc_delta + balanced`)

Dievaluasi melalui `src.common.evaluate --nim baseline --model baseline` (`results/baseline/metrics.json` dan `results/baseline/sprint2_3seed.json`):

| Seed | `val_acc` | `val_macro_f1` | `val_recall` | Salah Picu Pengecoh | Durasi (s) | Status `metrics.json` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `--seed 1` | 0.843750 | 0.782313 | 0.6250 | 0.0625 (1/16) | 0.11 | Valid |
| `--seed 2` | 0.843750 | 0.782313 | 0.6250 | 0.0625 (1/16) | 0.03 | Valid |
| `--seed 3` | 0.843750 | 0.782313 | 0.6250 | 0.0625 (1/16) | 0.07 | Valid |
| **Rerata ± SB (pop)** | **0.8438 ± 0.0000** | **0.7823 ± 0.0000** | **0.6250 ± 0.0000** | **0.0625 ± 0.0000** | **0.07 ± 0.03** | `data_hash`: `3630886cc3b357c2dd05e21ffcb820f3` |

*(Catatan: simpangan baku `0.0000` antar-seed wajar karena formulasi konveks SVM-RBF di `scikit-learn` bersifat deterministik ketika `probability=False`. Sesuai saran pembimbing, konfigurasi ini dicatat di tabel komparasi sebagai pembanding ringan dan batas bawah acuan tim pasca-perbaikan fitur MFCC+delta, serta tidak dipaksakan langsung menjadi purwarupa B-min sebelum evaluasi uji `--final` dan rekaman harian kontinu.)*
