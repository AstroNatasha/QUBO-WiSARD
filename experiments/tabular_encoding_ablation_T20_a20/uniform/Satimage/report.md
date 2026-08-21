# Satimage — uniform thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=720, R=36 RAMs/class, 630 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8810 | 0.8502 | 0.8647 | +0.0144 | +0.0163 | 41.7% |
| 0.8 | 0.8810 | 0.8673 | 0.8740 | +0.0067 | +0.0070 | 22.2% |
| 0.9 | 0.8810 | 0.8754 | 0.8682 | -0.0072 | +0.0128 | 12.2% |

QUBO beats Random at 2/3 κ (mean gain +0.0046).