# PenDigits — Tabular QUBO-WiSARD (T=20, address_size=20)

**Protocol (fixed, not tuned):** binary response, uniform thermometer T=20, address_size=20, sparse backend, kappa=[0.6, 0.8, 0.9], seeds=[1, 2, 3, 4, 5], alpha=3.0, beta=0.2, lambda=1.5, SA num_reads=500, num_sweeps=2000.

## Verified structure (from loaded data)

- samples: 10992  (train 6595 / val 1649 / test 2748)
- raw features: 16
- classes: 10
- effective binary dim after T=20: 320
- RAMs per class: 16
- QUBO variables per class: 16
- QUBO couplers per class: 120

## Results (mean over 5 seeds)

| kappa | Full | Random | QUBO | QUBO gain vs Random | Acc loss vs Full | RAM reduction | opt time/seed (s) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.9822 | 0.9667 | 0.9723 | +0.0057 | +0.0099 | 42.1% | 3.09 |
| 0.8 | 0.9822 | 0.9758 | 0.9804 | +0.0045 | +0.0019 | 24.9% | 2.83 |
| 0.9 | 0.9822 | 0.9798 | 0.9815 | +0.0017 | +0.0007 | 12.5% | 2.59 |

**QUBO beats Random at 3/3 kappa settings** (mean gain +0.0040).

Full detail per seed in [`results_detailed.csv`](results_detailed.csv); aggregated in [`results_summary.csv`](results_summary.csv).
