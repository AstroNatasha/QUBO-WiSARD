# PenDigits — uniform thermometer (T=20, a=20)

Cost-controlled ablation cell. d_eff=320, R=16 RAMs/class, 120 couplers/class (identical across encodings).

| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |
|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9822 | 0.9667 | 0.9723 | +0.0057 | +0.0099 | 42.1% |
| 0.8 | 0.9822 | 0.9758 | 0.9804 | +0.0045 | +0.0019 | 24.9% |
| 0.9 | 0.9822 | 0.9798 | 0.9815 | +0.0017 | +0.0007 | 12.5% |

QUBO beats Random at 3/3 κ (mean gain +0.0040).