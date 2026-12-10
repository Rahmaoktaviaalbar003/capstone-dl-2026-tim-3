# AI_LOG — Tim 3 (PRISMA)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-28 | 123450124 | Gemini (Antigravity) | bantu implementasi kerangka `run.py` jalur RNN/GRU/LSTM, dan skrip eksperimen | audit sinkronisasi WAV-label (+8.0 s murni di data latih), kunci `BiGRU H=64 + mean_max`, jalankan seluruh tuning/ablation/3 seed, dan sinkronisasi merge dengan `main` |
| 2026-11-29 | 123450099 | Antigravity | perancangan & implementasi 2D Conv Denoising Autoencoder (`models/123450099/run.py`), MANIFEST, dan eksperimen ablasi/3-seed | hapus mode `--simulasi` 3-kelas, pilih `latent_dim=16` dari hasil HP search, dan dokumentasikan hasil 3 seed serta 3 ablasi |
| 2026-12-08 | 123450003 | Antigravity | penyempurnaan Sprint 2 jalur TL (`run.py`, `eksperimen_sprint2.py`), 4 ablasi (+2, 3-kelas, sweep ambang, fine-tune hemat), pengukuran ONNX, dan 3 seed akhir | pisahkan pergeseran +2 khusus ablasi agar protokol `muat()`/`evaluate.py` tetap sinkron, kunci `threshold=0.30` dari sweep validasi, dan catat batas FAH kontinu |
| 2026-12-08 | 123450003 | Antigravity | skrip pembanding non-DL Sprint 2 (`models/123450003/baseline_nondl.py`), ablation fitur & bobot kelas, dan evaluasi 3 seed `results/baseline/metrics.json` | biarkan `src/common/baseline.py` utuh, hapus `probability=True` pada `SVC` agar bebas peringatan dan deterministik, kunci `svm_rbf + mfcc_delta + balanced`, dan catat sebagai batas bawah di tabel komparasi |
| 2026-12-10 | 123450003 | Gemini (Antigravity) | perbarui `src/protokol/data.py` (+2 & peristiwa ucapan 300–3500 Hz, split P04–P08/P03/P01–P02), selaraskan seluruh jalur untuk `run_all.py --seeds 1 2 3`, susun `reports/tim.md` & Sprint 2 | verifikasi jendela `+2` + bandpass pada `P04–P08`, kunci ambang tiap jalur di `P03`, pisahkan fakta vs interpretasi/dugaan, dan catat batas ketiadaan rekaman harian |
| 2026-12-10 | 123450042 | *(isi: alat AI atau "Tidak memakai AI")* | *(isi tujuan pemakaian AI pada jalur CNN / Penjaga Data)* | *(wajib diisi oleh Feby Wulandari: apa yang diubah dari keluarannya atau pernyataan tidak memakai AI)* |
