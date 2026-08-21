# Satimage — gaussian thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=720, R=36 RAMs/class, 630 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8940 | 0.8827 | 0.8847 | +0.0020 | +0.0093 | 41.6% |
| 0.8 | 0.8940 | 0.8883 | 0.8902 | +0.0019 | +0.0038 | 22.2% |
| 0.9 | 0.8940 | 0.8920 | 0.8916 | -0.0003 | +0.0024 | 11.1% |

QUBO beats Random at 2/3 κ (mean gain +0.0012).