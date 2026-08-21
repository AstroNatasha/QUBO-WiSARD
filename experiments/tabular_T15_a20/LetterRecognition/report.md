# LetterRecognition — Tabular QUBO-WiSARD (T=15, address_size=20)

**Protocol (fixed, not tuned):** binary response, uniform thermometer T=15, address_size=20, sparse backend, kappa=[0.6, 0.8, 0.9], seeds=[1, 2, 3, 4, 5], alpha=3.0, beta=0.2, lambda=1.5, SA num_reads=500, num_sweeps=2000.

## Verified structure (from loaded data)

- samples: 20000  (train 12000 / val 3000 / test 5000)
- raw features: 16
- classes: 26
- effective binary dim after T=15: 240
- RAMs per class: 12
- QUBO variables per class: 12
- QUBO couplers per class: 66

## Results (mean over 5 seeds)

| kappa | Full | Random | QUBO | QUBO gain vs Random | Acc loss vs Full | RAM reduction | opt time/seed (s) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.7668 | 0.5918 | 0.6803 | +0.0885 | +0.0865 | 41.4% | 5.49 |
| 0.8 | 0.7668 | 0.6737 | 0.7317 | +0.0580 | +0.0351 | 25.0% | 5.19 |
| 0.9 | 0.7668 | 0.7089 | 0.7452 | +0.0363 | +0.0216 | 16.7% | 4.99 |

**QUBO beats Random at 3/3 kappa settings** (mean gain +0.0609).

Full detail per seed in [`results_detailed.csv`](results_detailed.csv); aggregated in [`results_summary.csv`](results_summary.csv).
