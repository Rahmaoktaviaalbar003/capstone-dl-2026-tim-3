# Catatan sesi meja Tim 03

Pemeriksaan repositori dilakukan pada 29 November 2026 dengan panduan metode bagian 8. Arsip yang tersedia adalah sesi nyata `sesi-20261116-150602` tanggal 16 November 2026, dalam rentang slot cadangan menurut panduan. Arsip untuk tanggal 9 November dan lembar sesi operator belum ditemukan di folder kerja. Sesi 16 November dipakai sebagai sumber data kerja sementara dan sudah tercantum dalam manifes lokal sebelum pemeriksaan ini.

## Berkas dan sidik data

- [Data sesi](sesi-20261116-150602/) memuat `label.csv`, lima CSV perekam, dan `manifest.json` asli. Subfolder bernama sesi menghindari benturan nama `manifest.json` dan `MANIFEST.json` di Windows.
- Ukuran dan SHA-256 keenam CSV serta `rencana.yaml` cocok dengan manifes perekam. Log berakhir dengan pesan “Selesai”. Hash log cocok untuk 7.226 byte yang dicatat dalam manifes, dengan 103 byte pesan penutup ditambahkan sesudahnya.
- Audio tetap berada dalam arsip `tim03_web-20261116-150607-e313.tar` yang tersedia lokal. Metadata mencatat kamera nonaktif dan arsip tidak berisi citra. Lokasi bersama tim belum terverifikasi.
- [MANIFEST.json](MANIFEST.json) mencatat nama sesi, SHA-256 label, dan `data_hash` **`3630886cc3b357c2dd05e21ffcb820f3`**. Nilai ini memakai dua arsip asli dengan jalur `data/` dan parameter `split:2026`, sesuai evaluasi repo. Hasil evaluasi lokal sebelumnya memakai jalur arsip di akar repositori dan mencatat `29e4b98c208ee51334240b4f8e928dd3`. Penggunaan hash ini oleh anggota lain belum terverifikasi.

Untuk mencocokkan nilai di salinan lokal, jalankan dari akar repositori:

```powershell
python -c "from src.common.manifest import data_hash; from src.common.split import SEED_SPLIT; print(data_hash(f'split:{SEED_SPLIT}'.encode()))"
```

## Hasil pemeriksaan

| Pemeriksaan | Hasil |
|---|---|
| Jumlah dan rancangan | 256 dari 256 kondisi. P01–P08 masing-masing memiliki 32 kombinasi unik dari empat ucapan, dua taraf kipas, dan empat ulangan. ID 1–256 lengkap. Interval berurutan tanpa tumpang tindih, sekitar 2,5 detik per kondisi. |
| Kelengkapan IMU dan daya | 66 kondisi tanpa sampel dari kedua sensor. Median per kondisi 168 sampel IMU dan 82,5 sampel daya. Sebanyak 253 kondisi di bawah 350 sampel IMU per detik. Log mencatat sambungan Wi-Fi ESP32 beberapa kali terputus dan tersambung kembali. CSV digital hanya berisi header. |
| Kesesuaian taraf kipas | [Plot arus per kondisi](ARUS-KIPAS.svg) memakai median arus setelah membuang satu detik awal. Median antarkondisi adalah −0,1 mA untuk taraf 0 dan 210,2 mA untuk taraf 255. Nilai kedua taraf bertumpang tindih, dan 87 kondisi tidak memiliki sampel pada interval yang diplot. Taraf fisik kipas belum terverifikasi untuk seluruh kondisi. |
| Indeks audio | Indeks terakhir mencatat 16 WAV mono PCM 16-bit. Header tiap WAV cocok dengan indeks. Laju asli 48.000 Hz berbeda dari 16.000 Hz pada panduan. Semua kondisi berada dalam rentang waktu rekaman. Dua belas kondisi melintasi batas berkas WAV, dengan jeda antarberkas terbesar sekitar 1,53 ms. |
| Keutuhan ucapan | Sinyal dari 16 contoh “HALO MEJA” di bawah mengandung energi terukur. Pada sembilan contoh, puncak RMS 50 ms berada dalam 150 ms dari batas kondisi. Pemeriksaan dengan mendengarkan masih diperlukan untuk menentukan apakah awal atau akhir ucapan terpotong. |
| Gangguan | Pencocokan nomor kondisi dengan lembar sesi operator tertunda karena lembar sesi belum tersedia. |

## Kondisi yang dikeluarkan

Belum ada kondisi yang dikeluarkan dari kumpulan audio kerja. Celah telemetri dan anomali arus memerlukan peninjauan sebelum taraf kipas digunakan dalam analisis. Keputusan akhir untuk audio menunggu pemeriksaan keutuhan ucapan dan pencocokan dengan lembar sesi operator.

Kondisi tanpa sampel IMU dan daya adalah 28–31, 35, 41–43, 54–56, 59–60, 62–63, 67–70, 72–74, 76–78, 91, 94, 97–99, 102, 105, 108, 120–122, 129–131, 135–136, 140–142, 144–146, 148, 151, 155–159, 172–180, 191–192, dan 250.

## Cuplikan “HALO MEJA” untuk didengarkan

| Partisipan | Kipas 0 | Kipas 255 |
|---|---:|---:|
| P01 | 1 | 16 |
| P02 | 129 | 135 |
| P03 | 170 | 161 |
| P04 | 98 | 97 |
| P05 | 198 | 196 |
| P06 | 36 | 33 |
| P07 | 71 | 66 |
| P08 | 233 | 236 |

Mulai dari kondisi 1, 16, 33, 71, 98, 129, 198, 233, dan 236 yang puncak energinya dekat batas. Cocokkan `t_mulai_host` dan `t_selesai_host` dari label dengan `audio_index.csv` terakhir di arsip web. Catat nomor dan alasan setiap kondisi yang dikeluarkan setelah didengarkan.
