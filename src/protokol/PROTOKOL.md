# Protokol evaluasi Tim 3 — Kata bangun “Halo Meja”

Draf untuk ditinjau pembimbing. Protokol dibekukan setelah pull request disetujui.

| Butir | Ketentuan |
|---|---|
| Kasus | Deteksi kata bangun “Halo Meja” pada audio satu detik di lingkungan meja. |
| Sumber data | Data primer berasal dari rekaman eksperimen Tim 3. Sesi sintetis digunakan untuk verifikasi pemotongan dan pemuatan. Rekaman program harian digunakan untuk evaluasi alarm palsu. Data dari tim lain hanya digunakan sebagai data uji tambahan. |
| Jenis tugas (`TUGAS`) | Klasifikasi biner. |
| Target / label | `1` untuk `HALO MEJA`. `0` untuk contoh non-target seperti `halo teman`, `meja makan`, dan `(diam)`. |
| Ukuran latih / validasi / uji | Simulasi menghasilkan 128 kondisi latih, 64 validasi, dan 64 uji. Ukuran data asli ditentukan setelah rekaman dan pembagian grup. |
| Anggaran komputasi | Maksimal 20 menit CPU laptop per run atau sesuai persetujuan pembimbing. |
| Evaluasi data uji | Penjaga Data & Evaluasi menjalankan evaluasi satu kali pada sprint terakhir dengan `--final`. Konfigurasi dan ambang deteksi dipilih dari data validasi. |
| `data_hash` saat dibekukan | Diisi dari `results/baseline/metrics.json` setelah baseline dijalankan. |

## Pemotongan audio dan fitur

Audio menggunakan WAV PCM mono 16-bit pada 16 kHz. Buang satu detik pertama setiap kondisi. Untuk ucapan, cari puncak energi dengan jendela 25 ms, lalu ambil klip satu detik di sekitarnya. Geser batas klip bila perlu agar klip berada dalam interval yang tersisa. Untuk `(diam)`, ambil satu detik di tengah interval yang tersisa. Laporkan kondisi yang menyisakan kurang dari 16.000 sampel sebagai kesalahan.

Simulator menyimpan WAV sumber di `audio/` dan klip satu detik di `klip/`. Jika `label.csv` memuat kolom `berkas_klip`, `muat(folder_sesi=...)` langsung membaca klip tersebut. Untuk sesi simulasi berbasis waktu, pemuat menyelaraskan kondisi di `label.csv` dengan `audio_index.csv` sebelum memotong audio.

Ubah setiap klip menjadi log-mel 64 pita dengan jendela Hann 25 ms dan hop 10 ms. Hitung mean dan simpangan baku per pita dari data latih saja, lalu gunakan statistik yang sama pada validasi dan uji.

## Pembagian data

Kelompokkan kondisi eksperimen berdasarkan ID partisipan. Dengan seed 2026, pilih 25% grup untuk uji, lalu sepertiga grup yang tersisa untuk validasi. Kode memeriksa bahwa grup latih, validasi, dan uji saling lepas.

Untuk rekaman program harian, gunakan tanggal lokal perekaman sebagai ID grup di `indeks_grup()`. Seluruh potongan dari tanggal yang sama masuk ke satu bagian.

## Metrik utama

- **Recall kata bangun** adalah `TP / (TP + FN)`. Jika tidak ada contoh positif, laporkan recall sebagai tidak terdefinisi.
- **Alarm palsu per jam** adalah jumlah alarm yang tidak cocok dengan anotasi kata bangun dibagi durasi rekaman program harian yang dievaluasi dalam jam. Rangkaian jendela positif berturut-turut dihitung sebagai satu alarm. Laporkan jumlah alarm, durasi, dan rasionya.
- Laporkan rata-rata dan simpangan baku dari tiga seed. Catat juga ukuran model ONNX dalam KB dan latensi dalam ms pada laptop meja.

## Verifikasi simulasi

Jalankan dari akar repo:

```powershell
python meja.py --simulasi jalankan .\t03-kata-bangun-simulasi.yaml
```

Salin jalur folder sesi yang dicetak simulator ke `PATH_KE_FOLDER_SESI_SIMULASI` di bawah:

```powershell
@"
from src.protokol.data import muat

data = muat(folder_sesi=r"PATH_KE_FOLDER_SESI_SIMULASI")
for nama, X, y in zip(("latih", "validasi", "uji"), data[::2], data[1::2]):
    print(nama, X.shape, y.shape, "positif", int(y.sum()))
"@ | python -
```

`muat(folder_sesi=...)` mengembalikan `(X_train, y_train, X_val, y_val, X_test, y_test)`. Hasil verifikasi 256 kondisi simulasi:

| Bagian | Bentuk X | Label positif | Partisipan |
|---|---|---:|---|
| Latih | `(128, 1, 64, 98)` | 32 | P03, P04, P05, P08 |
| Validasi | `(64, 1, 64, 98)` | 16 | P06, P07 |
| Uji | `(64, 1, 64, 98)` | 16 | P01, P02 |

Disetujui pembimbing pada: … (tautan pull request)