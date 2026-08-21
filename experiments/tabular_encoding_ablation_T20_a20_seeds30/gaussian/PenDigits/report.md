# PenDigits — gaussian thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9855 | 0.9727 | 0.9762 | +0.0036 | +0.0093 | 41.7% |
| 0.8 | 0.9855 | 0.9803 | 0.9814 | +0.0011 | +0.0041 | 24.9% |
| 0.9 | 0.9855 | 0.9838 | 0.9838 | -0.0000 | +0.0017 | 12.5% |

QUBO beats Random at 2/3 κ (mean gain +0.0016).