# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | baseline (non-DL: svm_rbf + mfcc_delta, batas bawah) | 3 | 0.8438 | 0.7823 | — | 0.1 | cpu laptop |
| 123450003 | tl | 1 | 0.7500 | 0.6667 | nan | 195 | cpu |
| 123450042 | cnn | 1 | 0.7188 | 0.5385 | nan | 76 | cpu laptop |
| 123450099 | ae | 1 | 0.6250 | 0.4514 | nan | 34 | cpu laptop |
| 123450124 | rnn | 3 | 0.8000 | 0.7917 | nan | 13 | cpu laptop |

*(Catatan pembanding non-DL: angka starter mentah `src/common/baseline.py` pada `seed=2026` adalah `val_acc=0.5312`, `val_macro_f1=0.5195`; setelah ablation fitur `mfcc_delta` + `class_weight=balanced` pada Sprint 2, rata-rata 3 seed non-DL (`seed 1, 2, 3`) adalah `val_acc=0.8438 ± 0.0000`, `val_macro_f1=0.7823 ± 0.0000`, `n_val=32`, `data_hash=3630886cc3b357c2dd05e21ffcb820f3`.)*