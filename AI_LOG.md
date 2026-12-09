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
| 2026-12-09 | 123450124 | Gemini (Antigravity) | penyempurnaan Sprint 2 jalur RNN (`run.py`, `eksperimen_sprint2.py`), 3 ablation (`A0/A1`, `K0/K1`, sweep ambang), 3 seed akhir, dan pembaruan catatan/laporan | selaraskan `kriteria_val` berbobot kelas agar checkpoint tidak berhenti dini di epoch 1–4, jalankan 3 ablation pada protokol terpadu `src.protokol.data.muat_primer()`, kunci `BiGRU H=64 A1/K0 ambang 0,50` dengan 3 seed resmi |
| 2026-12-09 | 123450124 | Gemini (Antigravity) | DoD B ekspor ONNX (`halo_meja_bigru.onnx`, `inferensi_onnx.py`), benchmark ukuran/latensi CPU, contoh inferensi validasi, dan pembaruan `README.md` & `reports/tim.md` | tanamkan normalisasi per-pita & Softmax langsung di graf ONNX (203,58 KB, 0,414 ms/klip), verifikasi `max_abs_diff = 2,4e-7`, dan sajikan 5 contoh validasi `P08` (2 target, 2 pengecoh, 1 latar) |
