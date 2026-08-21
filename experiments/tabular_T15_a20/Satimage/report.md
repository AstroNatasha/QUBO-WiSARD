# Satimage — Tabular QUBO-WiSARD (T=15, address_size=20)

**Protocol (fixed, not tuned):** binary response, uniform thermometer T=15, address_size=20, sparse backend, kappa=[0.6, 0.8, 0.9], seeds=[1, 2, 3, 4, 5], alpha=3.0, beta=0.2, lambda=1.5, SA num_reads=500, num_sweeps=2000.

## Verified structure (from loaded data)

- samples: 6430  (train 3857 / val 965 / test 1608)
- raw features: 36
- classes: 6
- effective binary dim after T=15: 540
- RAMs per class: 27
- QUBO variables per class: 27
- QUBO couplers per class: 351

## Results (mean over 5 seeds)

| kappa | Full | Random | QUBO | QUBO gain vs Random | Acc loss vs Full | RAM reduction | opt time/seed (s) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8689 | 0.8316 | 0.8408 | +0.0092 | +0.0281 | 40.7% | 3.85 |
| 0.8 | 0.8689 | 0.8551 | 0.8536 | -0.0015 | +0.0153 | 22.2% | 3.51 |
| 0.9 | 0.8689 | 0.8651 | 0.8629 | -0.0021 | +0.0060 | 11.1% | 3.24 |

**QUBO beats Random at 1/3 kappa settings** (mean gain +0.0019).

Full detail per seed in [`results_detailed.csv`](results_detailed.csv); aggregated in [`results_summary.csv`](results_summary.csv).
