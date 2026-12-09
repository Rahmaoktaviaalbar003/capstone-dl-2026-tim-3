# Pemeriksaan mutu data Sprint 2

`data_hash`: `3630886cc3b357c2dd05e21ffcb820f3` (sesuai MANIFEST); `split seed`: `2026`.

Audit ini hanya memeriksa jumlah pasangan label/audio dan komposisi latih/validasi. Tidak melatih model dan tidak menghitung metrik pada split uji.

| Geser label | N latih | N validasi | Positif latih | Positif validasi | Pengecoh validasi | Latar validasi |
|---:|---:|---:|---:|---:|---:|---:|
| +0 | 160 | 32 | 40 | 8 | 16 | 8 |
| +2 | 150 | 30 | 36 | 7 | 15 | 8 |

Pergeseran `+2` dilakukan dalam blok peserta; dua kondisi batas tiap peserta tidak dipasangkan. Karena itu jumlah validasi turun dari 32 menjadi 30. Ini bukti ukuran data, bukan verifikasi akustik manual.
