# Satimage — Tabular QUBO-WiSARD (T=20, address_size=20)

**Protocol (fixed, not tuned):** binary response, uniform thermometer T=20, address_size=20, sparse backend, kappa=[0.6, 0.8, 0.9], seeds=[1, 2, 3, 4, 5], alpha=3.0, beta=0.2, lambda=1.5, SA num_reads=500, num_sweeps=2000.

## Verified structure (from loaded data)

- samples: 6430  (train 3857 / val 965 / test 1608)
- raw features: 36
- classes: 6
- effective binary dim after T=20: 720
- RAMs per class: 36
- QUBO variables per class: 36
- QUBO couplers per class: 630

## Results (mean over 5 seeds)

| kappa | Full | Random | QUBO | QUBO gain vs Random | Acc loss vs Full | RAM reduction | opt time/seed (s) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8810 | 0.8502 | 0.8647 | +0.0144 | +0.0163 | 41.7% | 5.95 |
| 0.8 | 0.8810 | 0.8673 | 0.8740 | +0.0067 | +0.0070 | 22.2% | 5.40 |
| 0.9 | 0.8810 | 0.8754 | 0.8682 | -0.0072 | +0.0128 | 12.2% | 4.88 |

**QUBO beats Random at 2/3 kappa settings** (mean gain +0.0046).

Full detail per seed in [`results_detailed.csv`](results_detailed.csv); aggregated in [`results_summary.csv`](results_summary.csv).
