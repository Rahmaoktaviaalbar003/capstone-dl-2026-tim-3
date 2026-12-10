# Protokol evaluasi Tim 3 — Kata bangun “Halo Meja”

Draf untuk ditinjau pembimbing. Protokol dibekukan setelah pull request disetujui.

| Butir | Ketentuan |
|---|---|
| Kasus | Deteksi kata bangun “Halo Meja” pada audio satu detik di lingkungan meja. |
| Sumber data | Data primer berasal dari rekaman eksperimen Tim 3. Sesi sintetis digunakan untuk verifikasi pemotongan dan pemuatan. Rekaman program harian digunakan untuk evaluasi alarm palsu. Data dari tim lain hanya digunakan sebagai data uji tambahan. |
| Jenis tugas (`TUGAS`) | Klasifikasi biner. |
| Target / label | `1` untuk `HALO MEJA`. `0` untuk contoh non-target seperti `halo teman`, `meja makan`, dan `(diam)`. |
| Ukuran latih / validasi / uji | Data primer setelah koreksi geser +2 per blok partisipan (30 kondisi/partisipan): 150 latih (P04–P08), 30 validasi (P03), 60 uji (P01–P02). Simulasi menghasilkan 128 kondisi latih, 64 validasi, dan 64 uji. |
| Anggaran komputasi | Maksimal 20 menit CPU laptop per run atau sesuai persetujuan pembimbing. |
| Evaluasi data uji | Penjaga Data & Evaluasi menjalankan evaluasi satu kali pada sprint terakhir dengan `--final`. Konfigurasi dan ambang deteksi dipilih dari data validasi. |
| `data_hash` saat dibekukan | `3630886cc3b357c2dd05e21ffcb820f3` |

## Pemotongan audio dan fitur (Koreksi Sprint 2 — L2)

Audio primer berasal dari rekaman web 48 kHz mono 16-bit (`Microphone (NYK NEMESIS USB MIC) (0bda:5825)`) yang di-*resample* ke 16 kHz. Label kondisi dari `label.csv` digeser **+2 kondisi per blok partisipan** (30 kondisi/partisipan tanpa bocor antar-partisipan). Untuk menangkap **peristiwa ucapan** (bukan potongan kaku per kondisi kartu) dan meredam derau kipas berfrekuensi rendah, audio pada rentang `[t_mulai[i+2] + 1,0 s, t_selesai[i+2] + 1,5 s]` difilter *bandpass* 300–3500 Hz lalu diambil klip 1 detik (16.000 sampel) di sekitar puncak energi 50 ms pita suara secara seragam.

Ubah setiap klip menjadi log-mel 64 pita dengan jendela Hann 25 ms dan hop 10 ms (`64 × 100` frame). Statistik normalisasi dihitung dari data latih saja (atau CMVN per-sampel bila didokumentasikan model) tanpa mengakses data uji.

## Pembagian data

Split primer per partisipan ditetapkan eksplisit dan saling lepas: **latih `P04–P08`** (150 sampel), **validasi `P03`** (30 sampel), dan **uji `P01–P02`** (60 sampel). Rekaman program harian belum tersedia di repositori lokal sehingga batas pengukuran FAH kontinu dicatat eksplisit di laporan.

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