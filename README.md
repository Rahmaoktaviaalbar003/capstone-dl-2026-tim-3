# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

## Purwarupa Inferensi (DoD B — Kata Bangun "Halo Meja")

### Pemilihan Jalur untuk Inferensi
Tim memilih jalur **RNN (`BiGRU H=64 + mean_max`, NIM `123450124`)** sebagai model inferensi purwarupa dengan mempertimbangkan **keseimbangan recall, salah picu pengecoh, serta ukuran dan latensi CPU**:

- **Recall & selektivitas (protokol terpadu Sprint 2 `A1`, `n_val = 30`, 3 seed):** `BiGRU (H=64)` mencatat rerata **recall `42,86% ± 0,00%`** (setara tertinggi bersama `AE`, lebih tinggi dan lebih stabil daripada `CNN` `33,33% ± 8,25%`), dengan **salah picu pengecoh `35,56% ± 3,85%`** (memenuhi target $\le 40\%$ dengan simpangan baku lebih kecil dibanding `AE` `± 6,67%` dan `CNN` `± 13,33%`) serta salah picu latar `25,00% ± 12,50%`.
- **Ukuran & latensi CPU:** Dengan hanya **51.074 parameter**, berkas ONNX mandiri [halo_meja_bigru.onnx](models/123450124/halo_meja_bigru.onnx) berukuran **`203,58 KB`** dan memproses satu klip audio 1 detik `(1, 64, 100)` dalam **`0,414 ms`** (median `0,387 ms`, p95 `0,520 ms` di CPU laptop) — sekitar **214× lebih kecil** dan **310× lebih cepat** dibanding `TL ResNet18` (`43.652,99 KB`, latensi `128,62 ms`) serta lebih ringan dari `AE` (`82.466` parameter). Sementara pembanding non-DL (`SVM-RBF + MFCC+delta`) dipertahankan sebagai batas bawah pembanding (`A0`, `n_val = 32`).

### Artefak, Ukuran, dan Latensi CPU
- **Model ONNX mandiri:** `models/123450124/halo_meja_bigru.onnx` (`203,58 KB` / `208.469` byte; normalisasi per pita mel & Softmax tertanam di dalam graf).
- **Skrip inferensi ringan:** `models/123450124/inferensi_onnx.py` (jalankan `python models/123450124/inferensi_onnx.py --hanya-inferensi`).
- **Latensi satu jendela 1 detik di CPU (ONNX Runtime, 200 ulangan):** rerata **`0,414 ms`**, median **`0,387 ms`**, p95 **`0,520 ms`** (selisih maksimum vs PyTorch `2,4e-7`).
- **Ambang keputusan:** `P(HALO MEJA) >= 0,50` (sama dengan konfigurasi akhir laporan Sprint 2; `data_hash = 3630886cc3b357c2dd05e21ffcb820f3`).

### Contoh Inferensi pada Data Validasi (`P08`, bukan data uji)

| Indeks Val | Peserta | Kategori | Label Asli | Skor `P(HALO MEJA)` | Ambang | Keputusan | Status |
|---:|---|---|---|---:|---:|---|---|
| `#8` | `P08` | Target | `HALO MEJA` | `0,5516` | `0,50` | `HALO MEJA` | Benar (TP) |
| `#20` | `P08` | Target | `HALO MEJA` | `0,5071` | `0,50` | `HALO MEJA` | Benar (TP) |
| `#12` | `P08` | Pengecoh | `halo teman` | `0,4002` | `0,50` | `Bukan` | Benar (TN) |
| `#19` | `P08` | Pengecoh | `meja makan` | `0,6744` | `0,50` | `HALO MEJA` | Salah picu (FP) |
| `#1` | `P08` | Latar | `(diam)` | `0,3516` | `0,50` | `Bukan` | Benar (TN) |

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
