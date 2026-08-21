# PenDigits — uniform thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9837 | 0.9683 | 0.9729 | +0.0046 | +0.0108 | 41.8% |
| 0.8 | 0.9837 | 0.9779 | 0.9805 | +0.0026 | +0.0032 | 24.8% |
| 0.9 | 0.9837 | 0.9813 | 0.9823 | +0.0009 | +0.0014 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0027).