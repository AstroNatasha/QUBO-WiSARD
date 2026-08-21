# PenDigits — quantile thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9826 | 0.9693 | 0.9729 | +0.0037 | +0.0097 | 41.5% |
| 0.8 | 0.9826 | 0.9762 | 0.9783 | +0.0020 | +0.0044 | 24.6% |
| 0.9 | 0.9826 | 0.9806 | 0.9800 | -0.0006 | +0.0026 | 12.5% |

QUBO beats Random at 2/3 κ (mean gain +0.0017).