# LetterRecognition — uniform thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8185 | 0.6632 | 0.7502 | +0.0870 | +0.0683 | 43.5% |
| 0.8 | 0.8185 | 0.7482 | 0.7952 | +0.0470 | +0.0233 | 25.0% |
| 0.9 | 0.8185 | 0.7854 | 0.8097 | +0.0243 | +0.0088 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0528).