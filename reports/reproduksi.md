# Bukti reproduksi klon bersih

- **Tanggal:** 9 Desember 2026 (waktu lokal Asia/Bangkok)
- **Lingkungan:** Windows x64, Python 3.10.11, PyTorch 2.14.1+cpu, CPU
- **Direktori:** klon lokal baru di luar folder kerja utama; arsip data Sprint 1 disalin utuh sesuai `data/MANIFEST.json`.
- **Perintah utama:** `python run_all.py --seeds 1 2 3` (tanpa `--final`)
- **Durasi:** sekitar 6 menit untuk baseline dan empat jalur model, setelah cache bobot ImageNet tersedia.
- **Hash yang dihitung:** `3630886cc3b357c2dd05e21ffcb820f3` (sama dengan MANIFEST tim).
- **Artefak:** seluruh `metrics.json` pada klon menghasilkan hash tersebut dan `n_test=0`; tabel per-seed ada di [`hasil_komparasi.md`](hasil_komparasi.md).
- **Uji smoke:** `python -m pytest -q` → `1 passed`.
- **Audit dan ringkasan:** `python -m src.protokol.mutu` berhasil membuat `reports/mutu-data.md`; `python -m src.protokol.analisis` berhasil membuat `reports/analisis-hasil.md`.

Lingkungan virtual yang dipakai saat verifikasi klon menggunakan `--system-site-packages` untuk memakai instalasi Torch CPU yang sudah tersedia pada mesin; SciPy, scikit-learn, dan pytest dipasang dari `requirements.txt`. Bobot ResNet18 diunduh sekali ke cache lokal yang diabaikan Git (`.cache/torch`). Pada penggunaan baru, unduhan bobot memerlukan internet.

Run-all awal menemukan tiga masalah yang diperbaiki sebelum reproduksi sukses: keluaran CLI Unicode pada konsol CP1252, dimensi kanal CNN yang tidak ditambahkan oleh runner, dan impor `json` AE yang hilang. Perbaikan terkait ada di `run_all.py`, `src/common/evaluate.py`, `models/123450042/run.py`, dan `models/123450099/run.py`.
