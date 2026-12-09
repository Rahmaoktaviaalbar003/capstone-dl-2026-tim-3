# Catatan model 123450042

## CNN audio log-mel

Label dari arsip sesi dipasangkan dengan 16 potongan WAV dari arsip web
menggunakan waktu host yang tercantum pada kedua indeks. Semua 256 interval
memiliki audio. Untuk tiap interval, dua cuplikan satu detik diambil mulai
0,25 detik setelah waktu mulai label. Fitur memakai 64 pita mel dari
80 hingga 8.000 Hz, jendela Hann 25 ms, serta hop 10 ms. Skor “Halo Meja”
tertinggi dari kedua cuplikan menentukan prediksi interval.

Split partisipan seed 2026 menghasilkan 192 interval latih dari enam orang
dan 64 interval validasi dari P01 dan P02. Masing-masing split berisi 25%
contoh positif. CNN memakai dua blok Conv2d–ReLU–MaxPool2d dari Modul 5,
Adam 0,001, dan 10 epoch. Batch berukuran 16 interval (32 cuplikan) untuk
membatasi memori. Normalisasi per pita dan bobot kelas memakai data latih.
Arsip ini berasal dari satu sesi eksperimen berlabel. Evaluasi alarm palsu
per jam memerlukan rekaman aktivitas harian.

| Seed | Akurasi validasi | Macro-F1 validasi |
|---:|---:|---:|
| 1 | 0,718750 | 0,538462 |
| 2 | 0,687500 | 0,599499 |
| 3 | 0,703125 | 0,595610 |

Rata-rata akurasi 0,703125 dan macro-F1 0,577857. Prediksi kelas mayoritas
menghasilkan akurasi 0,750000 dan macro-F1 0,428571 pada split audio ini.
Artefak penilai menyimpan seed 3, yang mendeteksi 6 dari 16 interval positif
(recall 37,5%) dan memicu 9 prediksi positif pada 48 interval negatif.

## Eksperimen IMU sebelumnya

Eksperimen klasifikasi biner label “Halo Meja” dari IMU pada arsip sesi tim 03.
Sinyal terdiri atas tiga sumbu akselerometer dan tiga sumbu giroskop. Setiap
interval kondisi pada `label.csv` diselaraskan dengan `imu.csv` lewat waktu
host dan diinterpolasi ke 128 titik. Dari 256 interval, 31 lolos batas jeda
sampel 0,5 detik, termasuk jeda dari batas interval ke sampel terdekat.

Split berdasarkan partisipan memakai seed 2026 dan porsi validasi 25%.
Split latih berisi 22 interval dari enam partisipan (8 positif).
Validasi berisi 9 interval dari P01 dan P02 (2 positif).
Metrik ini mengukur klasifikasi label kondisi dari IMU pada satu sesi.

## Alasan optimizer

Adam dengan learning rate 0,001, batch 128, dan 10 epoch mengikuti CNN
baseline Modul 5. Konvolusi dan pooling satu dimensi bekerja di sumbu waktu.
Cross-entropy memakai bobot invers frekuensi kelas dari split latih.

## Regularisasi

Normalisasi per kanal memakai mean dan simpangan baku split latih.

## Hasil 3 seed konfigurasi akhir

| Seed | Akurasi validasi | Macro-F1 validasi |
|---:|---:|---:|
| 1 | 0,666667 | 0,584615 |
| 2 | 0,777778 | 0,437500 |
| 3 | 0,777778 | 0,437500 |

Rata-rata akurasi 0,740741 dan rata-rata macro-F1 0,486538. Prediksi kelas
mayoritas pada split ini menghasilkan akurasi 0,777778 dan macro-F1 0,437500.
Angka IMU di atas berasal dari eksperimen sebelum arsip WAV tersedia.

## Sprint 2 — Ablation CNN Halo Meja

Data memakai dua arsip primer Sprint 1 tanggal 16 November 2026. Hash arsip dan parameter split cocok dengan `data/MANIFEST.json` (`3630886cc3b357c2dd05e21ffcb820f3`). SHA-256 label di dalam arsip juga cocok. Seed split 2026 menghasilkan 192 interval latih dan 64 interval validasi dari P01 dan P02. Validasi berisi 16 Halo Meja, 32 pengecoh (halo teman dan meja makan), serta 16 latar (kondisi diam).

Kedua ablation menggunakan seed model 1. Pemuat audio log-mel dan label kondisi mengikuti CNN Sprint 1. Aturan dan penerapan koreksi label +2 belum dapat diverifikasi dari checkout Sprint 1 lokal, sehingga ablation yang dipilih adalah skema kelas dan ambang keputusan. Arsitektur CNN, Adam 0,001, batch 16, 10 epoch, serta pembobotan invers frekuensi kelas dipertahankan. Untuk K1, keluaran CNN diperluas menjadi tiga kelas. Bukti tiap kelas ucapan relatif terhadap latar diambil dari cuplikan dengan bukti tertinggi, kemudian skor Halo Meja dihitung dengan softmax di tingkat interval.

Recall adalah jumlah interval Halo Meja yang terpicu dibagi 16. Salah picu pengecoh adalah jumlah interval pengecoh yang terpicu dibagi 32. Keputusan positif berlaku jika skor Halo Meja lebih besar dari ambang.

### Ablation 1 — Biner vs tiga kelas

| Varian | Ambang | Recall Halo Meja | Salah picu pengecoh | Salah picu latar |
|---|---:|---:|---:|---:|
| K0 · Halo Meja vs seluruh negatif | 0,50 | 3/16 (18,75%) | 4/32 (12,50%) | 1/16 |
| K1 · Halo Meja / pengecoh / latar | 0,50 | 0/16 (0,00%) | 1/32 (3,13%) | 0/16 |

K1 mengurangi salah picu pengecoh dari empat menjadi satu pada ambang yang sama, dengan recall turun dari tiga deteksi menjadi nol.

### Ablation 2 — Sweep ambang pada CNN biner

| Varian | Ambang | Recall Halo Meja | Salah picu pengecoh |
|---|---:|---:|---:|
| | 0,10 | 15/16 (93,75%) | 19/32 (59,38%) |
| | 0,20 | 11/16 (68,75%) | 16/32 (50,00%) |
| T1 · Pilihan validasi | 0,30 | 6/16 (37,50%) | 9/32 (28,13%) |
| | 0,40 | 4/16 (25,00%) | 5/32 (15,63%) |
| T0 · Ambang Sprint 1 | 0,50 | 3/16 (18,75%) | 4/32 (12,50%) |
| | 0,60 | 2/16 (12,50%) | 2/32 (6,25%) |
| | 0,70 | 1/16 (6,25%) | 2/32 (6,25%) |

T1 menggandakan deteksi Halo Meja dari tiga menjadi enam dan menaikkan salah picu pengecoh dari empat menjadi sembilan, masih di bawah target 40% pada seed 1.

Konfigurasi dipilih dari grid 0,00–1,00 dengan langkah 0,10 pada kedua skema kelas. Pemilihan memaksimalkan recall di antara kombinasi dengan salah picu pengecoh ≤ 40%, lalu mengutamakan salah picu pengecoh lebih rendah, salah picu latar lebih rendah, dan ambang terdekat ke 0,50 jika seri. Pada seed 1, konfigurasi terbaik yang memenuhi target adalah K0 dengan ambang 0,30. K1 mencapai recall tertinggi 4/16 pada ambang 0,30 di bawah batas yang sama. Seluruh grid tersedia di `metrics.json`.

### Konfigurasi akhir — CNN biner, ambang 0,30

| Seed | Recall Halo Meja | Salah picu pengecoh | Salah picu latar | Durasi latih + inferensi |
|---:|---:|---:|---:|---:|
| 1 | 6/16 (37,50%) | 9/32 (28,13%) | 6/16 (37,50%) | 33,9 dtk |
| 2 | 13/16 (81,25%) | 24/32 (75,00%) | 15/16 (93,75%) | 30,2 dtk |
| 3 | 11/16 (68,75%) | 19/32 (59,38%) | 13/16 (81,25%) | 26,2 dtk |
| Rerata ± simpangan baku sampel | 62,50% ± 22,53 pp | 54,17% ± 23,87 pp | 70,83% ± 29,54 pp | |

Ambang yang dipilih pada seed 1 melampaui target salah picu 40% ketika diterapkan pada seed 2 dan 3. Konfigurasi akhir masih sensitif terhadap seed. Ketiga seed memakai dua partisipan validasi yang sama dari satu sesi, sehingga simpangan baku menggambarkan variasi antar-seed. Data menyediakan interval eksperimen terlabel. Evaluasi alarm palsu per jam memerlukan rekaman aktivitas harian beranotasi yang belum tersedia di manifest. Evaluasi Sprint 2 memakai split validasi saja.

Jalankan dari akar repo tim dengan lingkungan Python yang memuat dependensi Sprint 1.

```powershell
python models/123450042/run_sprint2.py
```

Skrip menyimpan hasil di [results/123450042/metrics.json](../../results/123450042/metrics.json). Field utama `seed` dan `metrik` menyimpan seed 1 sesuai bentuk dasar penilai tim. Rincian ketiga seed ada di `hasil_per_seed`, dan rerata serta simpangan baku sampel ada di `agregat`.
