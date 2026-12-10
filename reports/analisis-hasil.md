# Ringkasan analisis hasil tersimpan

`data_hash`: `3630886cc3b357c2dd05e21ffcb820f3`. Ringkasan ini membaca `metrics.json` yang tersedia; tidak membaca prediksi atau label split uji.

| NIM | Model | Seed terakhir | N validasi | Akurasi | Macro-F1 | Recall | Salah picu pengecoh |
|---|---|---:|---:|---:|---:|---:|---:|
| 123450003 | tl | 3 | 32 | 0.6562 | 0.5211 | — | — |
| 123450042 | cnn | 3 | 32 | 0.7500 | 0.5897 | 0.2500 | — |
| 123450099 | ae | 3 | 30 | 0.7000 | 0.6000 | 0.4286 | 0.2667 |
| 123450124 | rnn | 3 | 32 | 0.5625 | 0.3600 | — | — |
| baseline | baseline | 3 | 32 | 0.8438 | 0.7823 | — | — |

Metrik yang tidak tersedia pada `metrics.json` ditampilkan sebagai `—`. Angka ini adalah snapshot seed terakhir, bukan rerata tiga seed; gunakan `reports/hasil_komparasi.md` untuk tabel per-seed.
