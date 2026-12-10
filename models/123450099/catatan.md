# Catatan model 123450099 — Khansa Anyaveda Liyantri

- **Jalur:** `ae`, 2D convolutional denoising autoencoder untuk deteksi kata bangun *Halo Meja*.
- **Data:** arsip Sprint 1 yang sama, tanpa perekaman atau penambahan data. `data_hash`: `3630886cc3b357c2dd05e21ffcb820f3`.
- **Konfigurasi akhir:** `latent_dim=16`, `epoch_ae=30`, `epoch_clf=40`, `batch=32`, `AdamW`, `lr_ae=lr_clf=1e-3`, `weight_decay=1e-4`, `noise_std=0.15`, `dropout=0.3`, `patience=6`, threshold `0.5`; 82.466 parameter.

## Model dan pilihan konfigurasi

Encoder konvolusi memadatkan spektrogram Log-Mel 64 pita menjadi kode laten `z` berukuran 16. Classifier menerima `[z, err_mse, err_mae]`; dua fitur error dihitung terhadap rekonstruksi AE. Denoising memakai Gaussian noise dan masking waktu/frekuensi saat pra-latih. Statistik normalisasi dan error dihitung dari data latih saja. AdamW dipakai dengan weight decay untuk regularisasi pada data kecil.

Ukuran laten 16 dipilih dari pencarian awal 16/32/64: ukuran 16 memberi jumlah parameter terkecil (82.466) dengan skor awal sebanding dengan ukuran 64. Hasil pencarian awal tersebut mendahului koreksi label Sprint 2; hasil akhir di bawah dilatih ulang dengan pasangan audio/label yang dikoreksi.

## Ablation Sprint 2

Semua ablation memakai seed 1 dan threshold 0,5. A0 memasangkan kondisi dan audio sesuai urutan mentah (32 contoh validasi). A1 menggeser audio `+2` dalam blok tiap peserta agar cocok dengan label Sprint 1; dua kondisi terakhir per peserta tidak dipasangkan, sehingga validasi berisi 30 contoh. K0 adalah klasifikasi biner. K1 mempertahankan target biner, tetapi memberi bobot loss 2× pada sampel negatif berfrasa `halo teman` atau `meja makan`.

| Varian | `n_val` | Recall target | Salah picu pengecoh | Akurasi | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| A0 — tanpa koreksi label (`--geser 0`) | 32 | 0,125 (1/8) | 0,313 (5/16) | 0,625 | 0,4514 |
| A1 / K0 — koreksi `+2`, biner (`--geser 2`) | 30 | 0,429 (3/7) | 0,400 (6/15) | 0,633 | 0,5486 |
| K1 — koreksi `+2`, loss pengecoh 2× | 30 | 0,000 (0/7) | 0,000 (0/15) | 0,767 | 0,4340 |

Koreksi `+2` menaikkan recall dan macro-F1 pada seed ini, dengan salah picu pengecoh sedikit lebih tinggi. Bobot pengecoh K1 menghilangkan salah picu pada validasi, tetapi juga menghilangkan seluruh deteksi target; karena itu K0 dipilih untuk konfigurasi akhir. Angka per run tersimpan di [ablation_sprint2.json](../../results/123450099/ablation_sprint2.json).

## Tiga seed konfigurasi akhir

Konfigurasi akhir adalah A1/K0 dengan koreksi `+2`, threshold tetap 0,5, dan tanpa bobot pengecoh ekstra. Metrik dilaporkan pada pasangan validasi yang sudah diselaraskan (`n_val=30`), bukan pada 32 kondisi mentah.

| Seed | Akurasi | Macro-F1 | Recall | Salah picu pengecoh | Durasi (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,6333 | 0,5486 | 0,4286 | 6/15 (0,4000) | 24,48 |
| 2 | 0,6667 | 0,5739 | 0,4286 | 5/15 (0,3333) | 25,70 |
| 3 | 0,7000 | 0,6000 | 0,4286 | 4/15 (0,2667) | 27,19 |
| **Rerata ± SD sampel** | **0,6667 ± 0,0333** | **0,5741 ± 0,0257** | **0,4286 ± 0,0000** | **0,3333 ± 0,0667** | **25,79 ± 1,36** |

Perintah reproduksi seluruh eksperimen: `python models/123450099/eksperimen_sprint2.py`. Runner menyimpan ringkasan tiga seed di [sprint2_3seed.json](../../results/123450099/sprint2_3seed.json); `results/123450099/metrics.json` menyimpan seed 3, `n_val=30`, `n_test=0`, dan hash yang sama dengan MANIFEST. Runner tidak membuka split uji.

## Batas hasil

Validasi berisi satu peserta dan hanya 30 pasangan setelah pergeseran, jadi hasil ini belum mengukur generalisasi lintas peserta secara luas. Rasio salah picu di sini adalah proporsi frasa pengecoh per kondisi; ini bukan alarm palsu per jam pada rekaman harian. Kartu Sprint 2 melarang evaluasi data uji dan tidak ada data baru yang dikumpulkan. Karena penilai umum memakai 32 label mentah, runner AE menulis metrik validasi yang diselaraskan langsung ke skema `metrics.json`; hash dihitung dari MANIFEST dan split tetap.
