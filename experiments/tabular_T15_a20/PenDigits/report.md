# PenDigits — Tabular QUBO-WiSARD (T=15, address_size=20)

**Protocol (fixed, not tuned):** binary response, uniform thermometer T=15, address_size=20, sparse backend, kappa=[0.6, 0.8, 0.9], seeds=[1, 2, 3, 4, 5], alpha=3.0, beta=0.2, lambda=1.5, SA num_reads=500, num_sweeps=2000.

## Verified structure (from loaded data)

- samples: 10992  (train 6595 / val 1649 / test 2748)
- raw features: 16
- classes: 10
- effective binary dim after T=15: 240
- RAMs per class: 12
- QUBO variables per class: 12
- QUBO couplers per class: 66

## Results (mean over 5 seeds)

| kappa | Full | Random | QUBO | QUBO gain vs Random | Acc loss vs Full | RAM reduction | opt time/seed (s) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9803 | 0.9606 | 0.9688 | +0.0081 | +0.0116 | 39.3% | 2.12 |
| 0.8 | 0.9803 | 0.9734 | 0.9745 | +0.0011 | +0.0058 | 25.0% | 1.98 |
| 0.9 | 0.9803 | 0.9772 | 0.9777 | +0.0005 | +0.0026 | 16.7% | 1.88 |

**QUBO beats Random at 3/3 kappa settings** (mean gain +0.0032).

Full detail per seed in [`results_detailed.csv`](results_detailed.csv); aggregated in [`results_summary.csv`](results_summary.csv).
