# Satimage — quantile thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=720, R=36 RAMs/class, 630 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8945 | 0.8791 | 0.8836 | +0.0045 | +0.0109 | 41.7% |
| 0.8 | 0.8945 | 0.8858 | 0.8899 | +0.0041 | +0.0046 | 22.2% |
| 0.9 | 0.8945 | 0.8923 | 0.8940 | +0.0018 | +0.0005 | 11.1% |

QUBO beats Random at 3/3 κ (mean gain +0.0035).