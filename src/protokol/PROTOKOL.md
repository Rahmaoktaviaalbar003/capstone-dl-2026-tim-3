# Protokol evaluasi tim 03 — Kata bangun “Halo Meja”

Draf untuk ditinjau pembimbing. Protokol dibekukan setelah pull request disetujui.

| Butir | Ketentuan |
|---|---|
<<<<<<< Updated upstream
| Kasus (dari kartu Kasus tim) | Deteksi biner kata bangun (*wake-word detection*) "Halo Meja" menggunakan Log-Mel Spectrogram 64 pita berdurasi 1 detik untuk pengembangan pemicu suara pada perangkat meja. |
| Sumber dataset | Dataset primer direkam sendiri oleh tim pada meja uji menggunakan mikrofon 16 kHz. Referensi starter repository: https://github.com/sains-data/capstone-dl-2026-starter. Data bersama berupa rekaman program harian. Data dari tim lain hanya boleh digunakan sebagai data uji tambahan. |
| Jenis tugas (`TUGAS`) | Klasifikasi biner. |
| Target / label | Positif: ucapan target "HALO MEJA". Negatif: ucapan non-target, meliputi "halo teman", "meja makan", kondisi diam, dan rekaman program harian. |
| Ukuran data latih / validasi / uji | Belum ditetapkan; diisi berdasarkan jumlah data aktual setelah pengumpulan dan pembagian data. |
| Cara split | Pemisahan berdasarkan peserta, sesi, atau blok rekaman untuk mencegah kebocoran data. Seed 2026 dan porsi validasi 10% digunakan sesuai mekanisme `src.common.split`, dengan pengelompokan data yang harus dipastikan kompatibel dengan implementasi split. |
| Metrik utama untuk komparasi | False Alarms per Hour (FA/hour) pada rekaman program harian sebagai metrik utama dan Recall sebagai metrik pendamping. Hasil dilaporkan sebagai rata-rata ± simpangan baku dari 3 seed. Ukuran model ONNX (KB) dan latensi (ms) pada laptop meja juga dicatat. |
| Praproses yang sama untuk semua model | Audio direkam dengan sampling rate 16 kHz. Satu detik pertama setiap kondisi dibuang. Audio diproses menjadi Log-Mel Spectrogram 64 pita berdurasi 1 detik. Normalisasi dihitung dari data latih saja dan diterapkan secara konsisten pada data validasi dan data uji. |
| Anggaran komputasi per run | Maksimal 20 menit menggunakan CPU laptop atau sesuai persetujuan pembimbing. |
| Evaluasi data uji | Evaluasi dilakukan satu kali oleh Penjaga Data & Evaluasi pada sprint terakhir menggunakan opsi `--final`. Data dari tim lain hanya digunakan sebagai data uji tambahan. |
| `data_hash` saat dibekukan | Diisi berdasarkan nilai `data_hash` dari `results/baseline/metrics.json` setelah baseline berhasil dijalankan. |

=======
| Jenis tugas | Deteksi biner kata bangun. |
| Sumber pengembangan | Folder sesi dari `python meja.py --simulasi jalankan <path-ke-t03-kata-bangun-simulasi.yaml>`. |
| Berkas masukan | `label.csv`, `audio_index.csv`, dan WAV PCM mono 16-bit, 16 kHz di `audio/`. |
| Label | `1` untuk `HALO MEJA`. `0` untuk `halo teman`, `meja makan`, dan `(diam)`. |
| Split audio kondisi | Kelompokkan menurut ID partisipan. Urutkan ID, gunakan seed 2026 untuk memilih 25% grup untuk uji, lalu pilih sepertiga grup tersisa untuk validasi dengan seed yang sama. Dengan delapan partisipan, pembagiannya 4 latih, 2 validasi, dan 2 uji. |
| Split rekaman harian | Gunakan tanggal lokal perekaman sebagai ID grup untuk `indeks_grup()`. Semua potongan dari satu hari tetap di bagian yang sama. |
| Normalisasi | Hitung mean dan simpangan baku per pita mel pada data latih. Terapkan statistik itu juga pada validasi dan uji. |
| Metrik utama | Recall kata bangun dan alarm palsu per jam. |
| Anggaran komputasi | Maksimal 20 menit CPU laptop per run, mengikuti template tim. |
| Evaluasi akhir | Pilih konfigurasi dan ambang deteksi di validasi. Penjaga Data mengevaluasi uji sekali pada sprint terakhir, dengan konfigurasi dan ambang yang sudah dipilih. |
>>>>>>> Stashed changes

## Pemotongan audio

Selaraskan waktu mulai dan akhir kondisi di `label.csv` dengan waktu mulai potongan WAV di `audio_index.csv`. Buang satu detik pertama tiap kondisi. Untuk ucapan, cari puncak energi lokal dengan jendela 25 ms lalu ambil satu detik di sekitarnya. Geser batas cuplikan bila perlu agar seluruh cuplikan berada dalam interval yang tersisa. Untuk `(diam)`, ambil satu detik tepat di tengah interval yang tersisa. Kondisi yang menyisakan kurang dari 16.000 sampel dilaporkan sebagai kesalahan beserta ID kondisinya.

Ubah setiap cuplikan menjadi log-mel 64 pita dengan jendela Hann 25 ms dan hop 10 ms. `muat(folder_sesi=...)` mengembalikan enam array `(X_train, y_train, X_val, y_val, X_test, y_test)`. Bentuk fitur per split adalah `[jumlah kondisi, 1, 64, 98]`. Pemeriksaan grup di pemuat memastikan tidak ada partisipan yang muncul pada dua split. Fungsi split yang sama memeriksa tanggal saat menerima ID tanggal untuk rekaman harian.

## Metrik

- **Recall kata bangun** adalah `TP / (TP + FN)` pada interval positif. Laporkan sebagai tidak terdefinisi jika bagian yang dievaluasi tidak memiliki contoh positif.
- **Alarm palsu per jam** adalah jumlah kejadian alarm yang tidak cocok dengan anotasi kata bangun dibagi total durasi rekaman harian yang dievaluasi dalam jam. Untuk prediksi jendela bergeser, rangkaian jendela positif yang berurutan dihitung sebagai satu alarm. Laporkan jumlah alarm dan durasi bersama rasionya.
- Sesi simulasi kondisi digunakan untuk memeriksa pemotongan, label, dan split. Pengukuran alarm palsu per jam dilakukan pada rekaman aktivitas harian.

## Verifikasi dan pembekuan

Setelah sesi tersedia, jalankan dari akar repo dan ganti jalur contoh dengan folder hasil simulator.

```powershell
@"
from src.protokol.data import muat

data = muat(folder_sesi=r"PATH_KE_FOLDER_SESI_SIMULASI")
for nama, X, y in zip(("latih", "validasi", "uji"), data[::2], data[1::2]):
    print(nama, X.shape, y.shape, "positif", int(y.sum()))
"@ | python -
```

Uji lokal dengan fixture WAV 16 kHz dan delapan ID partisipan menghasilkan
12 kondisi latih, 6 validasi, dan 6 uji. Uji juga mencakup potongan yang
melintasi batas WAV, pemisahan tanggal, serta perubahan audio uji yang
tidak memengaruhi fitur latih. Angka ini berasal dari fixture sintetis.
Isi jumlah kondisi aktual per split, sidik data, dan tautan persetujuan
setelah keluaran simulator meja diverifikasi.
