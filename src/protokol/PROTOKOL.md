# Protokol evaluasi tim — Tim 3

Diisi Penjaga Data & Evaluasi pada Sprint 0, digabung ke `main` lewat *pull request* yang
disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request*
baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Deteksi kata bangun “Halo Meja” pada audio 1 detik |
| Sumber dataset | Data primer hasil rekaman eksperimen Tim 3 pada lingkungan meja 5V (`sesi-20261116-150602` & `web-20261116-150607-e313`, 256 kondisi, 8 partisipan) |
| Jenis tugas (`TUGAS`) | `klasifikasi` |
| Target / label | `1` = `HALO MEJA` (64 kondisi), `0` = bukan `HALO MEJA` (`halo teman`, `meja makan`, `(diam)`, 192 kondisi) |
| Ukuran data latih / validasi / uji | `192` / `32` / `32` (6 / 1 / 1 partisipan; masing-masing 32 kondisi: 8 positif, 24 negatif) |
| Cara split | `src.common.split.indeks` seed `2026` pada level partisipan (`P01`..`P08`): latih `P03, P04, P05, P06, P07, P08`; validasi `P02`; uji `P01` |
| Metrik utama untuk komparasi | `val_macro_f1` & `val_acc` (`src.common.evaluate`), disertai *recall* & laju alarm palsu (*false positives*) |
| Praproses yang sama untuk semua model | Audio 48 kHz di-stitch per kondisi dengan kalibrasi offset rekaman web `+8,0 detik` (dikalibrasi murni pada partisipan latih `P03..P08` via korelasi energi pita suara 300–3500 Hz terhadap `(diam)` tanpa menyentuh `P02`/`P01`), di-resample ke 16 kHz atas jendela penuh 2,5 detik, lalu diekstrak menjadi Log-Mel 64 pita × 100 frame (`win=50ms`, `hop=25ms`) |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji | Sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) |
| `data_hash` saat dibekukan | `16dd89205a2ad73c523d5242bdaa79d9` (dari `results/baseline/metrics.json`) |

Disetujui pembimbing pada: … (tautan *pull request*)
