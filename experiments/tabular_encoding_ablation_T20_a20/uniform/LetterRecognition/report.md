# LetterRecognition — uniform thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8103 | 0.6621 | 0.7449 | +0.0828 | +0.0654 | 43.5% |
| 0.8 | 0.8103 | 0.7401 | 0.7870 | +0.0469 | +0.0233 | 25.0% |
| 0.9 | 0.8103 | 0.7777 | 0.8025 | +0.0248 | +0.0078 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0515).