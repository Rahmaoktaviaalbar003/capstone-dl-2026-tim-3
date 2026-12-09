# AI_LOG — <Nama tim>

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-28 | 123450124 | Gemini (Antigravity) | bantu implementasi kerangka `run.py` jalur RNN/GRU/LSTM, dan skrip eksperimen | audit sinkronisasi WAV-label (+8.0 s murni di data latih), kunci `BiGRU H=64 + mean_max`, jalankan seluruh tuning/ablation/3 seed, dan sinkronisasi merge dengan `main` |
| 2026-11-29 | 123450099 | Antigravity | perancangan & implementasi 2D Conv Denoising Autoencoder (`models/123450099/run.py`), MANIFEST, dan eksperimen ablasi/3-seed | hapus mode `--simulasi` 3-kelas, pilih `latent_dim=16` dari hasil HP search, dan dokumentasikan hasil 3 seed serta 3 ablasi |
| 2026-12-08 | 123450003 | Antigravity | penyempurnaan Sprint 2 jalur TL (`run.py`, `eksperimen_sprint2.py`), 4 ablasi (+2, 3-kelas, sweep ambang, fine-tune hemat), pengukuran ONNX, dan 3 seed akhir | pisahkan pergeseran +2 khusus ablasi agar protokol `muat()`/`evaluate.py` tetap sinkron, kunci `threshold=0.30` dari sweep validasi, dan catat batas FAH kontinu |
| 2026-12-08 | 123450003 | Antigravity | skrip pembanding non-DL Sprint 2 (`models/123450003/baseline_nondl.py`), ablation fitur & bobot kelas, dan evaluasi 3 seed `results/baseline/metrics.json` | biarkan `src/common/baseline.py` utuh, hapus `probability=True` pada `SVC` agar bebas peringatan dan deterministik, kunci `svm_rbf + mfcc_delta + balanced`, dan catat sebagai batas bawah di tabel komparasi |
| 2026-12-09 | 123450099 | Codex | audit kesiapan portofolio #28, README, dependensi dan aturan berkas lokal | mengganti README starter dengan ringkasan kasus, hasil beserta batas keterbandingan, bukti data yang tersedia, cara reproduksi, dan status B-min; mempertahankan data mentah/cache lokal agar tidak masuk Git |
| 2026-12-09 | 123450099 | Codex | uji klon bersih Windows untuk `run_all.py` | mengganti simbol panah di keluaran CLI dengan ASCII setelah konsol CP1252 membuat subprocess penilai gagal saat mencetak status |
| 2026-12-09 | 123450099 | Codex | cache bobot pralatih pada reproduksi bersih | mengarahkan cache Torch ke `.cache/torch` lokal (diabaikan Git) setelah lokasi cache pengguna terhalang sandbox |
| 2026-12-09 | 123450099 | Codex | perbaikan reproduksi runner CNN | menambahkan dimensi kanal saat pemuat mengembalikan log-Mel `(N, mel, time)`, setelah uji klon bersih menemukan `IndexError` pada normalisasi |
| 2026-12-09 | 123450099 | Codex | perbaikan reproduksi runner AE | menambahkan impor `json` yang diperlukan untuk menulis `metrics.json`; klon bersih sebelumnya gagal setelah inferensi validasi selesai |
| 2026-12-09 | 123450099 | Codex | keluaran CLI AE di Windows | mengganti simbol panah di pesan selesai dengan ASCII setelah penulisan metrik sukses tetapi proses keluar dengan encoding CP1252 |
| 2026-12-09 | 123450099 | Codex | perintah audit dan analisis #28 | menambahkan modul `mutu` yang menghitung pasangan latih/validasi untuk geser label 0/+2 tanpa mengevaluasi split uji, serta `analisis` yang merangkum metrik tersimpan dengan pemeriksaan hash |
