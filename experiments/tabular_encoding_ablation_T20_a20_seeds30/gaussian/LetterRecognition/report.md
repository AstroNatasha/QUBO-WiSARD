# LetterRecognition — gaussian thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9163 | 0.8606 | 0.8784 | +0.0178 | +0.0379 | 42.3% |
| 0.8 | 0.9163 | 0.8914 | 0.8993 | +0.0078 | +0.0171 | 24.9% |
| 0.9 | 0.9163 | 0.9058 | 0.9090 | +0.0032 | +0.0073 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0096).