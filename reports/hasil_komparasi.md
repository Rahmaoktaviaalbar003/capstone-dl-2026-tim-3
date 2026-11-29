# Hasil komparasi (dibangkitkan run_all.py)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mlp dosen | 2026 | 0.5312 | 0.5195 | — | 0 | cpu laptop |
| 123450003 | tl | 1 | 0.7500 | 0.6667 | nan | 195 | cpu |
| 123450042 | cnn | 1 | 0.7188 | 0.5385 | nan | 76 | cpu laptop |
| 123450099 | ae | 1 | 0.6250 | 0.4514 | nan | 34 | cpu laptop |
| 123450124 | rnn | 3 | 0.8000 | 0.7917 | nan | 13 | cpu laptop |