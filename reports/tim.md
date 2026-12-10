# Laporan Tim — Tim 3 (PRISMA) — Sprint 2

Satu dokumen bersama, enam bagian. Seluruh angka ditarik dari hasil `run_all.py --seeds 1 2 3`, `results/*/metrics.json`, `results/123450003/sprint2_ablation.json`, `results/sprint2_semua_ablation.json`, dan `results/baseline/sprint2_3seed.json` pada protokol koreksi Sprint 2 (**L2**).

---

## Ringkasan
* **Kasus:** Deteksi frasa bangun **“Halo Meja”** pada audio 1 detik di lingkungan meja, serta menolak frasa pengecoh (`halo teman`, `meja makan`) dan latar `(diam)`.
* **Temuan satu kalimat Sprint 2:** Dengan koreksi pergeseran label `+2` serta pemusatan peristiwa ucapan (bandpass 300–3500 Hz) dan kalibrasi ambang validasi `P03` (`thr=0,55`), jalur **CNN ringan (`123450042`)** menekan salah picu pengecoh ke **`0,1250 ± 0,1350`** (`0,0000` pada *seed* 1) dengan *recall* **`0,6250 ± 0,1768`** dan latensi CPU **`3,05 ms`**, sementara **TL ResNet18 (`123450003`)** meraih *recall* tertinggi **`0,7500 ± 0,1021`** dengan salah picu pengecoh **`0,2083 ± 0,0295`**.

---

## Protokol
* **Audio:** Rekaman web 48 kHz mono PCM 16-bit (`tim03_web-20261116-150607-e313.tar`, perangkat `Microphone (NYK NEMESIS USB MIC) (0bda:5825)` pada Windows Chrome 157), di-*resample* ke 16 kHz.
* **Label:** `sesi-20261116-150602/label.csv` dengan **geser `+2` kondisi per blok partisipan** (30 kondisi/partisipan tanpa bocor antar-partisipan).
* **Contoh:** **Peristiwa ucapan** (bukan potongan kaku per kondisi kartu) — audio pada rentang `[t_mulai[i+2] + 1,0 s, t_selesai[i+2] + 1,5 s]` difilter *bandpass* 300–3500 Hz untuk meredam derau kipas, lalu diambil klip 1 detik (16.000 sampel) di sekitar puncak energi 50 ms pita suara, diubah ke log-mel 64 pita × 100 frame.
* **Split:** Per partisipan saling lepas: **latih `P04–P08`** (`150` sampel), **validasi `P03`** (`30` sampel: 8 `HALO MEJA`, 16 pengecoh, 6 `(diam)`), **uji `P01–P02`** (`60` sampel, belum dievaluasi). `data_hash = 3630886cc3b357c2dd05e21ffcb820f3`.
* **Metrik:** *Recall* “Halo Meja”; **salah picu pengecoh** (`halo teman` & `meja makan`); serta estimasi alarm palsu per jam kondisi. *Batas domain harian:* berkas rekaman program harian kontinu belum tersedia di repositori lokal (`data/`), sehingga alarm palsu/jam nyata pada percakapan/mikrofon harian belum dapat diukur.
* **Ambang & Seed:** Ambang keputusan dipilih dari *sweep* validasi `P03`; data uji (`--final`) tidak disentuh. Seluruh jalur dijalankan pada **seed 1–3**.

---

## Hasil

### 1. Tabel Komparasi Jalur + Baseline (3 Seed, Validasi `P03`, `n_val=30`)

| Jalur / Model | Ambang | `val_recall` (rerata ± sb) | Salah Picu Pengecoh (rerata ± sb) | Alarm Palsu / Jam | Parameter | Durasi (s) | Ukuran ONNX / State | Latensi CPU (1 thread) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline Starter** (`src/common/baseline.py`, seed 1) | `argmax` | `0.7500` | `0.6875` | *tdk tersedia harian* | - (Non-DL) | `0.1` | - | `< 1 ms` |
| **Baseline Non-DL** (`svm_rbf + mfcc_delta + balanced`) | `margin` | `0.2500 ± 0.0000` | `0.2500 ± 0.0000` | *tdk tersedia harian* | - (Non-DL, 80 dim) | `0.1` | - | `< 1 ms` |
| **Transfer Learning** (`123450003`, ResNet18 `partial`) | `0.55` | **`0.7500 ± 0.1021`** | `0.2083 ± 0.0295` | *tdk tersedia harian* | `11,177,538` (`8,394,754` latih) | `92.9 ± 9.1` | `43,652.99 KB` | `146.36 ms` |
| **CNN 2D** (`123450042`, 2-blok Conv+BN+Dropout) | `0.55` | `0.6250 ± 0.1768` | **`0.1250 ± 0.1350`** | *tdk tersedia harian* | `3,296,194` | `~2.0` | `12,876.43 KB` | `3.05 ms` |
| **Autoencoder** (`123450099`, 2D Conv-DAE) | `0.55` | `0.0833 ± 0.1179` | `0.0208 ± 0.0295` | *tdk tersedia harian* | `82,466` | `~35.0` | `341.12 KB` *(state)* | `4.99 ms` *(PyTorch)* |
| **RNN** (`123450124`, `BiGRU H=64 + mean_max`) | `0.30` | `0.5000 ± 0.1021` | `0.3958 ± 0.0780` | *tdk tersedia harian* | `51,074` | `38.8 ± 1.7` | `202.87 KB` | **`0.89 ms`** |

*(Catatan: `test_acc` pada seluruh jalur adalah `nan` / belum dievaluasi karena `--final` tidak dijalankan di Sprint 2.)*

### 2. Tabel Ablation per Jalur (`seed = 1`, termasuk Sebelum vs Sesudah Koreksi)

| Jalur | Varian Ablation | `val_recall` | Salah Picu Pengecoh | `val_macro_f1` | `val_acc` |
|---|---|---:|---:|---:|---:|
| **TL (`123450003`)** | Sebelum koreksi (`A0`, protokol lama) | `0.5000` | `0.2500` | `0.5883` | `0.6562` |
| **TL (`123450003`)** | **Sesudah koreksi (`A1`, `+2` + peristiwa ucapan)** | **`0.7500`** | **`0.1875`** | **`0.7304`** | **`0.7667`** |
| **TL (`123450003`)** | Biner (`K0`, `thr=0.55`) vs 3-kelas (`K1`, `thr=0.50`) | `0.7500` vs `0.6250` | `0.1875` vs `0.1250` | `0.7619` vs `0.7127` | `0.8000` vs `0.7667` |
| **TL (`123450003`)** | `partial` 10 ep (`L0`) vs `frozen` (`L1a`) vs 5 ep (`L1b`) | `0.7500` / `0.6250` / `0.7500` | `0.1875` / `0.1875` / `0.6875` | `0.7619` / `0.6825` / `0.4000` | `0.8000` / `0.7333` / `0.4000` |
| **CNN (`123450042`)** | Sebelum koreksi (`A0`) vs **Sesudah koreksi (`A1`, `thr=0.50`)** | `0.2500` vs **`0.5000`** | `0.3125` vs **`0.1250`** | `0.4793` vs **`0.6889`** | `0.5938` vs **`0.7667`** |
| **CNN (`123450042`)** | Tanpa bobot kelas / Tanpa *dropout* (`thr=0.50`) | `0.6250` / `0.7500` | `0.0625` / `0.3125` | `0.7778` / `0.7000` | `0.8333` / `0.7333` |
| **AE (`123450099`)** | Sebelum koreksi (`A0`) vs **Sesudah koreksi (`A1`, `thr=0.50`)** | `0.1250` vs **`0.5000`** | `0.1875` vs `0.4375` | `0.4514` vs **`0.4976`** | `0.6250` vs `0.5333` |
| **AE (`123450099`)** | Tanpa *denoising* / Tanpa *error* / *Joint fine-tune* | `0.7500` / `0.3750` / `0.6250` | `0.8125` / `0.6250` / `0.3750` | `0.2929` / `0.4007` / `0.5694` | `0.3000` / `0.4333` / `0.6000` |
| **RNN (`123450124`)** | Sebelum koreksi (`A0`, `thr=0.50`) vs **Sesudah (`A1`, `thr=0.30`)** | `0.2500` vs **`0.6250`** | `0.2500` vs `0.3750` | `0.5211` vs **`0.5971`** | `0.6562` vs `0.6333` |
| **RNN (`123450124`)** | `BiGRU + last` / Tanpa `SpecAugment` (`thr=0.50`) | `0.2500` / `0.1250` | `0.1250` / `0.0000` | `0.5833` / `0.5425` | `0.7333` / `0.7667` |
| **Non-DL** | Starter (`flatten_raw`) Sebelum vs Sesudah | `0.0000` vs `0.3750` | `0.2500` vs `0.0625` | `0.3725` vs `0.6563` | `0.5938` vs `0.7667` |
| **Non-DL** | `svm_rbf + mfcc_delta + balanced` Sebelum vs Sesudah | `0.5000` vs `0.2500` | `0.6875` vs `0.2500` | `0.3379` vs `0.5111` | `0.3438` vs `0.6333` |

### 3. Kurva Sweep Ambang Validasi `P03` (Jalur Final B-min: CNN `123450042`, `seed=1`)

| Ambang ($\tau$) | `val_recall` | Salah Picu Pengecoh | Salah Picu Latar | `val_acc` | `val_macro_f1` |
|---:|---:|---:|---:|---:|---:|
| `0.20` | `0.7500` | `0.3125` (5/16) | `0.5000` | `0.6667` | `0.6411` |
| `0.30` | `0.5000` | `0.2500` (4/16) | `0.3333` | `0.6667` | `0.6032` |
| `0.40` | `0.5000` | `0.1875` (3/16) | `0.1667` | `0.7333` | `0.6591` |
| `0.50` | `0.5000` | `0.1250` (2/16) | `0.1667` | `0.7667` | `0.6889` |
| **`0.55` (dipilih)** | **`0.5000`** | **`0.0000` (0/16)** | `0.1667` | **`0.8333`** | **`0.7545`** |
| `0.60` | `0.3750` | `0.0000` (0/16) | `0.1667` | `0.8000` | `0.6875` |
| `0.70` | `0.3750` | `0.0000` (0/16) | `0.0000` | `0.8333` | `0.7217` |

---

## Analisis
* **Fakta:** Koreksi protokol (`+2` + bandpass 300–3500 Hz + peristiwa ucapan) menaikkan *recall* TL dari `0,5000` ke `0,7500` dan CNN dari `0,2500` ke `0,5000` (salah picu pengecoh turun dari `0,3125` ke `0,1250` pada `thr=0,50` dan `0,0000` pada `thr=0,55`). Sebaliknya, pada AE tanpa *denoising*, salah picu pengecoh melonjak ke `0,8125` dan latar `1,0000`.
* **Interpretasi:** Tanpa koreksi `+2` dan *bandpass*, model belajar mendeteksi energi kipas atau sekadar "ada ucapan" (detektor suara umum), bukan frasa "Halo Meja". Kalibrasi ambang di validasi (`0,55` pada CNN/TL, `0,30` pada RNN) krusial agar salah picu pengecoh tidak meledak.
* **Dugaan & Batas Data:** Karena validasi `P03` hanya memiliki **8 contoh positif `HALO MEJA`** (dan 16 pengecoh), perubahan 2–3 contoh saja menggeser *recall* sebesar `0,250–0,375` (misalnya `0,500` vs `0,875` antar-seed pada CNN). Selain itu, ketiadaan rekaman program harian kontinu di repositori membuat laju alarm palsu/jam nyata pada percakapan alami dan mikrofon berbeda **belum terukur**.

---

## Rekomendasi
* **Kandidat B-min:** **Jalur CNN 2D (`123450042`)** dengan ambang **`threshold = 0,55`** (dipilih di validasi `P03`).
  * **Alasan:** Menawarkan keseimbangan terbaik untuk purwarupa meja: selektivitas pengecoh terbaik di antara model DL ber-*recall* layak (`0,1250 ± 0,1350`), *recall* memadai (`0,6250 ± 0,1768`), ukuran ONNX jauh lebih ringkas dari TL (`12,88 MB` vs `43,65 MB`), dan latensi CPU **48× lebih cepat** (`3,05 ms` vs `146,36 ms`).
  * **Cadangan:** **TL ResNet18 (`123450003`, `threshold = 0,55`)** bila prioritas utama bergeser ke *recall* tertinggi (`0,7500 ± 0,1021`), dengan konsekuensi ukuran dan latensi lebih besar. Non-DL (`recall = 0,2500`) dipertahankan hanya sebagai pembanding batas bawah.

---

## Pembagian kerja
| Anggota | NIM | Jalur | Ablation yang dikerjakan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Rahma Oktavia Albar | 123450003 | `tl` + Baseline Non-DL | Sebelum vs sesudah koreksi, Biner vs 3-kelas, Sweep ambang, `partial` vs `frozen`/5ep, Fitur Non-DL | Ringkasan, Hasil (TL & Baseline), Analisis |
| Feby Wulandari | 123450042 | `cnn` *(Penjaga Data)* | Sebelum vs sesudah koreksi, Tanpa bobot kelas, Tanpa *dropout*, Sweep ambang | Protokol, Hasil (CNN), Kurva Ambang |
| Khansa Anyaveda Liyantri | 123450099 | `ae` *(Integrator)* | Sebelum vs sesudah koreksi, Tanpa *denoising*, Tanpa *error*, *Joint fine-tune*, Sweep ambang | Hasil (AE & Komparasi `run_all.py`), Analisis |
| Muhammad Dzikra | 123450124 | `rnn` (`BiGRU`) | Sebelum vs sesudah koreksi, `BiGRU` vs `BiLSTM`, *Pooling*, Tanpa `SpecAugment`/bobot | Rekomendasi B-min, Pembagian kerja |
