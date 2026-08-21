# PenDigits — quantile thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9827 | 0.9698 | 0.9725 | +0.0027 | +0.0102 | 41.4% |
| 0.8 | 0.9827 | 0.9780 | 0.9780 | +0.0000 | +0.0047 | 24.7% |
| 0.9 | 0.9827 | 0.9805 | 0.9808 | +0.0002 | +0.0019 | 12.5% |

QUBO beats Random at 2/3 κ (mean gain +0.0010).