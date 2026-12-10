# Hasil komparasi (dibangkitkan dari run_all.py --seeds 1 2 3, protokol koreksi Sprint 2)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | starter logreg (`src/common/baseline.py`) | 1 | 0.4000 | 0.4000 | — | 0.1 | cpu laptop |
| baseline | non-DL (`svm_rbf + mfcc_delta + balanced`) | 3 | 0.6333 | 0.5111 | — | 0.1 | cpu laptop |
| 123450003 | tl (`thr=0.55`) | 3 | 0.6667 | 0.6250 | nan | 93.9 | cpu |
| 123450042 | cnn (`thr=0.55`) | 3 | 0.8000 | 0.7205 | nan | 2.0 | cpu laptop |
| 123450099 | ae (`thr=0.55`) | 3 | 0.7333 | 0.4231 | nan | 35.0 | cpu laptop |
| 123450124 | rnn (`BiGRU H=64`, `thr=0.30`) | 3 | 0.5667 | 0.5238 | nan | 38.0 | cpu laptop |

*(Protokol koreksi Sprint 2: geser `+2` per partisipan + peristiwa ucapan bandpass 300–3500 Hz, split `latih P04–P08` = 150, `val P03` = 30, `uji P01–P02` = 60 belum dievaluasi, `data_hash = 3630886cc3b357c2dd05e21ffcb820f3`.)*
