# LetterRecognition — quantile thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9124 | 0.8609 | 0.8737 | +0.0128 | +0.0387 | 41.7% |
| 0.8 | 0.9124 | 0.8906 | 0.8960 | +0.0053 | +0.0164 | 24.9% |
| 0.9 | 0.9124 | 0.9029 | 0.9058 | +0.0029 | +0.0066 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0070).