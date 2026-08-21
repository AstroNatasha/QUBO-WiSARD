# Satimage — quantile thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=720, R=36 RAMs/class, 630 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8929 | 0.8802 | 0.8846 | +0.0044 | +0.0083 | 41.7% |
| 0.8 | 0.8929 | 0.8864 | 0.8885 | +0.0021 | +0.0045 | 22.2% |
| 0.9 | 0.8929 | 0.8916 | 0.8904 | -0.0012 | +0.0025 | 11.1% |

QUBO beats Random at 2/3 κ (mean gain +0.0018).