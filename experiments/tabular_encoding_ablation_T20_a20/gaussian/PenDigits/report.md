# PenDigits — gaussian thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9858 | 0.9733 | 0.9745 | +0.0012 | +0.0112 | 40.2% |
| 0.8 | 0.9858 | 0.9805 | 0.9809 | +0.0004 | +0.0048 | 25.0% |
| 0.9 | 0.9858 | 0.9834 | 0.9837 | +0.0003 | +0.0021 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0006).