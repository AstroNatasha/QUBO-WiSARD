# LetterRecognition — gaussian thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9144 | 0.8624 | 0.8778 | +0.0153 | +0.0366 | 41.9% |
| 0.8 | 0.9144 | 0.8895 | 0.8981 | +0.0086 | +0.0163 | 24.9% |
| 0.9 | 0.9144 | 0.9041 | 0.9089 | +0.0048 | +0.0055 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0096).