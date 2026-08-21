# LetterRecognition — quantile thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9121 | 0.8557 | 0.8733 | +0.0176 | +0.0388 | 42.0% |
| 0.8 | 0.9121 | 0.8885 | 0.8958 | +0.0073 | +0.0163 | 24.9% |
| 0.9 | 0.9121 | 0.9017 | 0.9050 | +0.0033 | +0.0070 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0094).