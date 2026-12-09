# Protokol Sprint 2 Tim 3 — Kata bangun Halo Meja

## Data dan perubahan dari Sprint 1

Gunakan dua arsip primer yang tercatat di `data/MANIFEST.json` dari sesi meja 16 November 2026. Hash tim adalah `3630886cc3b357c2dd05e21ffcb820f3`, dihitung dari nama dan isi arsip serta `split:2026`. SHA-256 `label.csv` di dalam arsip diperiksa terpisah. Simpan mode geser bersama metrik sebab kedua mode memakai arsip dan hash yang sama.

- **A0, sebelum koreksi.** Urutkan kondisi berdasarkan nomor di dalam peserta. Pakai ucapan kondisi `i` sebagai label untuk audio kondisi `i`.
- **A1, Sprint 2.** Pakai ucapan kondisi `i` sebagai label untuk audio kondisi `i+2` pada peserta yang sama. Dua kondisi label terakhir dan dua interval audio pertama tiap peserta tidak terpakai. Pemetaan ini mengikuti eksperimen TL dan AE yang sudah terdokumentasi.
- **Unit contoh.** Satu interval calon peristiwa ucapan atau diam dari kondisi eksperimen, dengan satu klip audio per interval. Waktu mulai dan selesai berasal dari kondisi audio; identitas frasa berasal dari kondisi label. Label ini adalah isyarat eksperimen. Arsip web memuat peristiwa perekaman seperti mulai, sesi terlihat, dan berhenti. Tidak ada anotasi onset/offset ucapan yang memverifikasi label per klip secara independen.

CNN, TL, RNN, AE, dan baseline di `main` memakai pemuat di `src/protokol/data.py`. Gunakan API yang sama pada cabang Transformer jika jalurnya tersedia terpisah. A1 adalah bawaan. Untuk menjalankan A0, atur `$env:HALOMEJA_GESER = '0'` sebelum menjalankan runner atau evaluator pada terminal PowerShell yang sama. Untuk kembali ke A1, jalankan `Remove-Item Env:HALOMEJA_GESER`. Gunakan mode yang sama pada pelatihan dan penilaian. Simpan hasil A0 dan A1 secara terpisah agar nama keluaran bawaan tidak menimpa hasil run sebelumnya.

## Pemotongan, filter, dan fitur

1. Pakai `audio_index.csv` terakhir dalam arsip web. Baca PCM mono 16-bit di laju asli 48 kHz, lalu resample ke 16 kHz. Batas interval dihitung terhadap waktu host. Jika interval melintasi WAV, gabungkan sampel yang sesuai. Celah internal total maksimal 10 ms diinterpolasi bila kedua sisi interval tersedia. Data yang melewati ambang itu, kehilangan sampel pada ujung interval, atau terlalu pendek ditolak melalui galat.
2. Setelah membuang 1,0 detik awal interval, pilih klip tepat 1,0 detik. Untuk ucapan, pusatkan pada puncak energi jendela 50 ms dengan hop 10 ms, lalu batasi awal klip agar tetap berada dalam interval. Untuk `(diam)`, pilih klip di tengah bagian yang tersisa. Angka 50 ms mencerminkan implementasi primer di `main`; kode simulasi terpisah tetap memakai 25 ms.
3. Ubah klip menjadi log-mel 64 pita pada 20–8.000 Hz, jendela Hann 25 ms dan hop 10 ms, dengan 100 frame. Jika jalur melakukan standardisasi fitur, hitung statistiknya dari data latih dan terapkan pada validasi. Label biner positif hanya `HALO MEJA`. `halo teman` dan `meja makan` adalah pengecoh. `(diam)` adalah latar.

## Split dan mutu

Unit split adalah peserta. Pertahankan permutasi seed 2026 dari `main`: lima peserta latih (P01, P02, P04, P06, P07), satu validasi (P08), dan dua peserta uji yang dicadangkan. A0 berisi 160 latih dan 32 validasi. A1 berisi 150 latih dan 30 validasi. Pemuat dan penilai secara default memproses latih dan validasi. Data uji dicadangkan untuk Penjaga Data pada pengumpulan akhir.

Jalankan dari akar repo setelah dependensi Sprint 1 dan pytest tersedia:

```powershell
python -m src.protokol.mutu
python -m pytest -q tests/test_protokol.py
```

Audit mutu membandingkan A0 dan A1 serta memeriksa pasangan dalam peserta dan peserta yang tumpang tindih antar-split. Ambang penerimaan struktural adalah **0** pasangan lintas peserta dan **0** peserta yang muncul pada kedua split. Pada data ini, A1 mengubah label relatif terhadap kondisi asal audio pada 116/150 contoh latih dan 25/30 contoh validasi. Ini bukti sakelar mengubah pemetaan.

## Evaluasi dan batas data

Laporkan recall kata bangun dan proporsi salah picu pengecoh per interval, masing-masing dengan pembilang dan penyebut. Laporkan salah picu latar terpisah. Jika ambang probabilitas dipilih dengan sweep, gunakan validasi; target pengecoh 0,40 adalah kriteria pemilihan eksperimen. Laporkan tiga seed konfigurasi akhir dengan rerata dan simpangan baku sampel. Perubahan ukuran sampel A0 dan A1 mengikuti batas blok yang ditetapkan oleh koreksi.

Satu peserta validasi membatasi penilaian generalisasi lintas penutur. Arsip primer menyediakan percobaan terstruktur, sehingga metrik salah picu per interval belum mengukur alarm palsu per jam. Klaim alarm palsu harian memerlukan rekaman kontinu beranotasi dari domain yang relevan. Pembimbing mencatat rekaman harian tanpa percakapan memakai mikrofon lain. Laporkan penutur atau klip dari domain baru secara terpisah sebelum mempertimbangkan penggabungan dengan split utama. Sprint 2 memakai arsip asli.

## Verifikasi dengan CNN

CNN biner, ambang 0,50, seed 1, dan 10 epoch pada kedua varian. Lingkungan verifikasi memakai jalur resample FFT NumPy yang tersedia di pemuat ketika SciPy tidak terpasang.

| Varian | Latih / validasi | Recall Halo Meja | Salah picu pengecoh | Salah picu latar |
|---|---:|---:|---:|---:|
| A0 | 160 / 32 | 1/8 (12,50%) | 2/16 (12,50%) | 1/8 (12,50%) |
| A1 | 150 / 30 | 3/7 (42,86%) | 6/15 (40,00%) | 3/8 (37,50%) |

Pada seed 1, A1 menaikkan recall dan tingkat salah picu pengecoh. Tiga seed dengan A1 dan ambang 0,50 menghasilkan recall **33,33% ± 8,25 poin persentase** dan salah picu pengecoh **26,67% ± 13,33 poin persentase**. Rincian pembilang, penyebut, seed, dan audit tersimpan di [ablation_protokol.json](../../results/123450042/ablation_protokol.json).

Artefak historis pada salinan `main` yang diperiksa mencatat hash sama untuk TL, CNN, AE, RNN, dan baseline, tetapi jumlah validasinya masing-masing 32, 64, 30, 10, dan 32. Gunakan hasil run ulang dengan A1 untuk tabel komparasi tim.

## Verifikasi simulasi

Jalankan dari akar repo:

```powershell
python meja.py --simulasi jalankan .\t03-kata-bangun-simulasi.yaml
```

Salin jalur folder sesi yang dicetak simulator ke `PATH_KE_FOLDER_SESI_SIMULASI` di bawah:

```powershell
@"
from src.protokol.data import _muat_simulasi
from pathlib import Path

data = _muat_simulasi(Path(r"PATH_KE_FOLDER_SESI_SIMULASI"))
for nama, X, y in zip(("latih", "validasi", "uji"), data[::2], data[1::2]):
    print(nama, X.shape, y.shape, "positif", int(y.sum()))
"@ | python -
```

`_muat_simulasi(Path(...))` mengembalikan `(X_train, y_train, X_val, y_val, X_test, y_test)`. Hasil verifikasi 256 kondisi simulasi:

| Bagian | Bentuk X | Label positif | Partisipan |
|---|---|---:|---|
| Latih | `(128, 1, 64, 98)` | 32 | P03, P04, P05, P08 |
| Validasi | `(64, 1, 64, 98)` | 16 | P06, P07 |
| Uji | `(64, 1, 64, 98)` | 16 | P01, P02 |
