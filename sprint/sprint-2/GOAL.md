# Sprint Goal — Sprint 2 (Tim 3 / PRISMA)

**Status Tim:** **L2** — data menjawab pertanyaan kasus setelah koreksi protokol (pergeseran label `+2`, pemfilteran pita suara 300–3500 Hz, pemusatan contoh dari peristiwa ucapan, dan split `latih P04–P08 / val P03 / uji P01–P02`).

## Sprint Goal Sprint 2
Menguatkan koreksi protokol (`+2` + peristiwa ucapan) di `src/protokol/data.py`, menyelesaikan seluruh butir **DoD A** pada protokol yang benar (termasuk *ablation* wajib sebelum vs sesudah koreksi, *sweep* ambang validasi `P03`, metrik salah picu pengecoh, dan 3 seed per jalur), serta menetapkan kandidat **B-min** yang siap dirapikan ke Portofolio tanpa menyentuh blok uji (`P01–P02` / `--final`).

## Jejak Butir DoD A & B-min (untuk Papan Tim)
- [x] **Koreksi protokol (+2 & peristiwa ucapan):** diimplementasikan di `src/protokol/data.py` & `src/protokol/PROTOKOL.md` (`latih P04–P08` 150 sampel, `val P03` 30 sampel, `uji P01–P02` 60 sampel tidak dievaluasi).
- [x] **DoD A (3 seed & metrik kasus):** seluruh jalur (TL `123450003`, CNN `123450042`, AE `123450099`, RNN `123450124`, dan pembanding Non-DL) dijalankan 3 seed (`1, 2, 3`) pada protokol baru dengan pelaporan *recall* "Halo Meja" dan *salah picu pengecoh*.
- [x] **Ablation wajib (sebelum vs sesudah koreksi + sweep ambang):** dijalankan pada seluruh jalur untuk membuktikan dampak koreksi `+2` + peristiwa ucapan dan kalibrasi ambang validasi `P03`.
- [x] **B-min:** kandidat purwarupa (`CNN 123450042` / `TL 123450003`) dipilih berdasarkan keseimbangan *recall*, selektivitas (*salah picu pengecoh*), ukuran ONNX, dan latensi CPU.
- [x] **Batas data:** ketiadaan rekaman program harian kontinu di workspace dicatat eksplisit sebagai batas pengukuran alarm palsu/jam nyata.
- [x] **AI_LOG.md & `reports/tim.md`:** diperbarui lengkap (baris `123450042` disiapkan untuk konfirmasi Feby Wulandari).
