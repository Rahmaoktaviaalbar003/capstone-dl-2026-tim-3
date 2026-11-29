# AI_LOG — <Nama tim>

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-28 | 123450124 | Gemini (Antigravity) | bantu implementasi kerangka `run.py` jalur RNN/GRU/LSTM, dan skrip eksperimen | audit sinkronisasi WAV-label (+8.0 s murni di data latih), kunci `BiGRU H=64 + mean_max`, jalankan seluruh tuning/ablation/3 seed, dan sinkronisasi merge dengan `main` |
| 2026-11-29 | 123450099 | Antigravity | perancangan & implementasi 2D Conv Denoising Autoencoder (`models/123450099/run.py`), MANIFEST, dan eksperimen ablasi/3-seed | hapus mode `--simulasi` 3-kelas, pilih `latent_dim=16` dari hasil HP search, dan dokumentasikan hasil 3 seed serta 3 ablasi |
