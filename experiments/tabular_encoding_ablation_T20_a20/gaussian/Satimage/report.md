# Satimage — gaussian thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=720, R=36 RAMs/class, 630 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8921 | 0.8820 | 0.8841 | +0.0021 | +0.0080 | 41.5% |
| 0.8 | 0.8921 | 0.8865 | 0.8912 | +0.0047 | +0.0009 | 22.2% |
| 0.9 | 0.8921 | 0.8905 | 0.8902 | -0.0003 | +0.0019 | 11.1% |

QUBO beats Random at 2/3 κ (mean gain +0.0022).