# Catatan model 123450124

- **Jalur:** `rnn` (`BiGRU + mean_max pooling`, 51.074 parameter)
- **Kasus:** Deteksi kata bangun *"Halo Meja"* (`1` = `HALO MEJA`, `0` = `halo teman` / `meja makan` / `(diam)`)
- **Data:** Arsip primer Sprint 1 di `data/MANIFEST.json` tanpa perekaman baru (`data_hash = 3630886cc3b357c2dd05e21ffcb820f3`), dimuat melalui `src.protokol.data.muat_primer()`.
- **Split Sprint 2 (level peserta, seed 2026):** latih `P01, P02, P04, P06, P07` (`150` contoh pada `A1`, `160` pada `A0`), validasi `P08` (`30` contoh pada `A1`: 7 target, 15 pengecoh, 8 latar; `32` pada `A0`), uji dicadangkan (tidak dibuka di Sprint 2).

## Alasan optimizer

Konfigurasi memakai **`AdamW`** (`lr = 1e-3`, `weight_decay = 1e-2`) dengan **`CosineAnnealingLR`** (`T_max = 45` epoch). Laju belajar adaptif per-parameter pada `AdamW` mempercepat konvergensi bobot gerbang rekuren (`GRU`) pada batch kecil (`batch_size = 32`), sedangkan *decoupled weight decay* menahan pertumbuhan bobot lebih stabil dibanding `Adam` standar maupun `SGD` polos. Pada Sprint 2, fungsi *validation loss* untuk seleksi checkpoint diselaraskan memakai bobot kelas invers frekuensi yang sama dengan *training loss* agar pemilihan checkpoint tidak berhenti terlalu dini ke prediksi mayoritas.

## Regularisasi

1. **LayerNorm (`input_norm` & `head`) + Dropout (`0.3`):** Menstabilkan skala antar-pita mel dan mengurangi ketergantungan pada fitur satu penutur.
2. **Decoupled Weight Decay (`1e-2` pada `AdamW`):** Membatasi norma bobot matriks rekuren.
3. **Gradient Clipping (`max_norm = 1.0`):** Menjaga kestabilan gradien rekuren sepanjang 100 frame waktu.
4. **SpecAugment + Geser Waktu Ringan (khusus latih):** Geser waktu acak $\pm 8$ frame, *time masking* hingga 12 frame, *frequency masking* hingga 8 pita mel, dan derau Gaussian ($\sigma = 0{,}05$).
5. **Class-Weighted Cross-Entropy (dari frekuensi split latih):** Mengompensasi ketimpangan kelas target vs non-target.

---

## Ablation Sprint 2 (seed 1, data primer Sprint 1, tanpa data uji)

Seluruh ablation Sprint 2 dijalankan satu seed (`seed = 1`) menggunakan `python models/123450124/eksperimen_sprint2.py` dan tersimpan di [ablation_sprint2.json](../../results/123450124/ablation_sprint2.json).

### 1. Sebelum vs sesudah koreksi label (+2) — *utama*

| Varian | Geser | `n_val` | Recall Halo Meja | Salah picu pengecoh | Salah picu latar | `val_acc` | `val_macro_f1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0` — tanpa koreksi label | 0 | 32 | 7/8 (87,50%) | 11/16 (68,75%) | 6/8 (75,00%) | 0,4375 | 0,4375 |
| **`A1` — koreksi label `+2`** | **2** | **30** | **3/7 (42,86%)** | **5/15 (33,33%)** | **2/8 (25,00%)** | **0,6333** | **0,5486** |

**Kesimpulan:** Koreksi label `+2` (`A1`) menurunkan salah picu pengecoh secara tajam dari `68,75%` menjadi `33,33%` dan menaikkan `val_macro_f1` dari `0,4375` ke `0,5486`, membuktikan `A0` memicu hampir seluruh ucapan secara tidak selektif.

### 2. Skema kelas: biner (`K0`) vs tiga kelas tegas (`K1`: Halo Meja / pengecoh / latar) — *utama*

| Varian | Ambang | Recall Halo Meja | Salah picu pengecoh | Salah picu latar | `val_acc` | `val_macro_f1` |
|---|---:|---:|---:|---:|---:|---:|
| `K0` — biner (ambang 0,50) | 0,50 | 3/7 (42,86%) | 5/15 (33,33%) | 2/8 (25,00%) | 0,6333 | 0,5486 |
| `K1` — 3 kelas (ambang 0,50) | 0,50 | 0/7 (0,00%) | 0/15 (0,00%) | 0/8 (0,00%) | 0,7667 | 0,4340 |
| `K1` — 3 kelas (ambang terbaik `T1`) | 0,40 | 2/7 (28,57%) | 2/15 (13,33%) | 1/8 (12,50%) | 0,7333 | 0,5833 |

**Kesimpulan:** Skema tiga kelas `K1` menekan salah picu pengecoh lebih kuat (`0/15` pada ambang `0,50` dan `2/15` pada ambang `0,40`), tetapi menurunkan *recall* target dibanding `K0` (`3/7` dengan salah picu `5/15` yang masih memenuhi batas $\le 40\%$), sehingga `K0` dipilih sebagai konfigurasi akhir.

### 3. Sweep ambang keputusan (`T0 = 0,50` vs `T1` target salah picu pengecoh $\le 0{,}40$)

| Ambang | `K0` Recall | `K0` Salah picu pengecoh | `K0` Salah picu latar | `K1` Recall | `K1` Salah picu pengecoh | `K1` Salah picu latar |
|---:|---:|---:|---:|---:|---:|---:|
| 0,10 | 7/7 (100,00%) | 15/15 (100,00%) | 8/8 (100,00%) | 7/7 (100,00%) | 15/15 (100,00%) | 8/8 (100,00%) |
| 0,20 | 7/7 (100,00%) | 15/15 (100,00%) | 8/8 (100,00%) | 7/7 (100,00%) | 15/15 (100,00%) | 8/8 (100,00%) |
| 0,30 | 7/7 (100,00%) | 15/15 (100,00%) | 8/8 (100,00%) | 7/7 (100,00%) | 12/15 (80,00%) | 6/8 (75,00%) |
| 0,40 | 7/7 (100,00%) | 13/15 (86,67%) | 8/8 (100,00%) | **2/7 (28,57%)** | **2/15 (13,33%)** | **1/8 (12,50%)** |
| **0,50** | **3/7 (42,86%)** | **5/15 (33,33%)** | **2/8 (25,00%)** | 0/7 (0,00%) | 0/15 (0,00%) | 0/8 (0,00%) |
| 0,60 | 0/7 (0,00%) | 1/15 (6,67%) | 0/8 (0,00%) | 0/7 (0,00%) | 0/15 (0,00%) | 0/8 (0,00%) |
| 0,70–0,90 | 0/7 (0,00%) | 0/15 (0,00%) | 0/8 (0,00%) | 0/7 (0,00%) | 0/15 (0,00%) | 0/8 (0,00%) |

**Kesimpulan:** Pada `K0`, ambang `0,50` (`T0 = T1`) memberi *recall* tertinggi (`3/7`) di bawah batas salah picu pengecoh `0,40` (menurunkan ambang ke `0,40` meledakkan salah picu ke `86,67%`), sedangkan pada `K1` sweep ambang `0,40` diperlukan agar model tidak nol deteksi.

---

## Hasil 3 seed konfigurasi akhir (Sprint 2)

Konfigurasi akhir: `BiGRU (H=64) + mean_max`, `A1` (`geser=+2`), `K0` (biner), ambang `0,50`, `AdamW(lr=1e-3, wd=1e-2)`, `dropout=0,3`, `clip=1,0`, `epochs=45`, `SpecAugment`, *class weight*. Dijalankan lewat `python models/123450124/run.py --seed <1|2|3>` (tanpa `--final`); ringkasan tersimpan di [sprint2_3seed.json](../../results/123450124/sprint2_3seed.json) dan seed 3 di [metrics.json](../../results/123450124/metrics.json).

| Seed | `val_acc` | `val_macro_f1` | Recall Halo Meja | Salah picu pengecoh | Salah picu latar | Durasi (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,633333 | 0,548564 | 3/7 (42,86%) | 5/15 (33,33%) | 2/8 (25,00%) | 17,4 |
| 2 | 0,666667 | 0,573864 | 3/7 (42,86%) | 5/15 (33,33%) | 1/8 (12,50%) | 19,9 |
| 3 | 0,566667 | 0,499358 | 3/7 (42,86%) | 6/15 (40,00%) | 3/8 (37,50%) | 17,2 |
| **Rerata ± SD sampel** | **0,6222 ± 0,0509** | **0,5406 ± 0,0379** | **42,86% ± 0,00%** | **35,56% ± 3,85%** | **25,00% ± 12,50%** | **18,17 ± 1,50** |

## Batas data dan hasil

1. Validasi hanya berisi satu peserta (`P08`, `n_val = 30` setelah pergeseran `+2`), sehingga satu kesalahan prediksi mengubah proporsi recall sebesar `14,3%` dan belum mengukur generalisasi lintas banyak penutur.
2. Salah picu pengecoh dan latar dihitung per interval percobaan terstruktur, bukan *false alarms per hour* pada rekaman harian kontinu.
3. Tidak ada perekaman baru maupun evaluasi data uji (`n_test = 0`) pada Sprint 2.

---

## Ringkasan historis Sprint 1 (pencarian hyperparameter & ablasi arsitektur)

Pada Sprint 1, pencarian 8 kandidat hyperparameter (`BiGRU`, `H ∈ {32, 48, 64}`) memilih `H = 64`, `lr = 1e-3`, `dropout = 0,3`, `weight_decay = 1e-2`, `epochs = 45`, dan ablasi arsitektur beranggaran setara (~51k parameter) menunjukkan `BiGRU (H=64)` unggul atas `BiLSTM (H=53)` dan `BiRNN (H=127)`, serta `mean_max` unggul atas `mean` dan `last (h_n[-1])` (rincian lengkap tersimpan di `models/123450124/hasil_eksperimen.json`).
