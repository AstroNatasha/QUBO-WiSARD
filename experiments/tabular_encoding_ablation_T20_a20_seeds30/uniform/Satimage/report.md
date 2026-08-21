# Satimage — uniform thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=720, R=36 RAMs/class, 630 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8792 | 0.8496 | 0.8611 | +0.0115 | +0.0181 | 41.7% |
| 0.8 | 0.8792 | 0.8655 | 0.8712 | +0.0057 | +0.0080 | 22.2% |
| 0.9 | 0.8792 | 0.8729 | 0.8618 | -0.0111 | +0.0174 | 12.5% |

QUBO beats Random at 2/3 κ (mean gain +0.0020).