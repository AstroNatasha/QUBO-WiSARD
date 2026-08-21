# LetterRecognition — Tabular QUBO-WiSARD (T=20, address_size=20)

**Protocol (fixed, not tuned):** binary response, uniform thermometer T=20, address_size=20, sparse backend, kappa=[0.6, 0.8, 0.9], seeds=[1, 2, 3, 4, 5], alpha=3.0, beta=0.2, lambda=1.5, SA num_reads=500, num_sweeps=2000.

## Verified structure (from loaded data)

- samples: 20000  (train 12000 / val 3000 / test 5000)
- raw features: 16
- classes: 26
- effective binary dim after T=20: 320
- RAMs per class: 16
- QUBO variables per class: 16
- QUBO couplers per class: 120

## Results (mean over 5 seeds)

| kappa | Full | Random | QUBO | QUBO gain vs Random | Acc loss vs Full | RAM reduction | opt time/seed (s) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.6 | 0.8103 | 0.6621 | 0.7449 | +0.0828 | +0.0654 | 43.5% | 7.98 |
| 0.8 | 0.8103 | 0.7401 | 0.7870 | +0.0469 | +0.0233 | 25.0% | 7.47 |
| 0.9 | 0.8103 | 0.7777 | 0.8025 | +0.0248 | +0.0078 | 12.5% | 6.92 |

**QUBO beats Random at 3/3 kappa settings** (mean gain +0.0515).

Full detail per seed in [`results_detailed.csv`](results_detailed.csv); aggregated in [`results_summary.csv`](results_summary.csv).
