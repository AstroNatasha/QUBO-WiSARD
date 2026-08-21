# Tabular QUBO-WiSARD Benchmark — T=15, address_size=20

**This is the tabular protocol. It is kept separate from the MNIST/EMNIST image protocol; do not merge the two summaries without a clear label.**

## Protocol (fixed across all datasets — not tuned per dataset)

- encoding: uniform thermometer, T=15 (per-feature min-max scaling fit on train)
- address_size: 20
- response: binary (bleach=1); backend: sparse RAM
- kappa: [0.6, 0.8, 0.9]; seeds: [1, 2, 3, 4, 5]
- QUBO: alpha=3.0, beta=0.2, lambda=1.5 (formulation unchanged)
- solver: simulated annealing, num_reads=500, num_sweeps=2000
- split: test 25%, val 20% of train, stratified, seed 42

## Datasets and verified structure

| Dataset | samples | features | classes | d_eff (T=15) | RAMs/class | couplers/class | status |
|---|--:|--:|--:|--:|--:|--:|---|
| PenDigits | 10992 | 16 | 10 | 240 | 12 | 66 | completed |
| LetterRecognition | 20000 | 16 | 26 | 240 | 12 | 66 | completed |
| Satimage | 6430 | 36 | 6 | 540 | 27 | 351 | completed |

## Results (mean over 5 seeds)

| Dataset | kappa | R | Full | Random | QUBO | Gain vs Random | Loss vs Full | RAM red. | opt/seed (s) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| PenDigits | 0.6 | 12 | 0.9803 | 0.9606 | 0.9688 | +0.0081 | +0.0116 | 39.3% | 2.12 |
| PenDigits | 0.8 | 12 | 0.9803 | 0.9734 | 0.9745 | +0.0011 | +0.0058 | 25.0% | 1.98 |
| PenDigits | 0.9 | 12 | 0.9803 | 0.9772 | 0.9777 | +0.0005 | +0.0026 | 16.7% | 1.88 |
| LetterRecognition | 0.6 | 12 | 0.7668 | 0.5918 | 0.6803 | +0.0885 | +0.0865 | 41.4% | 5.49 |
| LetterRecognition | 0.8 | 12 | 0.7668 | 0.6737 | 0.7317 | +0.0580 | +0.0351 | 25.0% | 5.19 |
| LetterRecognition | 0.9 | 12 | 0.7668 | 0.7089 | 0.7452 | +0.0363 | +0.0216 | 16.7% | 4.99 |
| Satimage | 0.6 | 27 | 0.8689 | 0.8316 | 0.8408 | +0.0092 | +0.0281 | 40.7% | 3.85 |
| Satimage | 0.8 | 27 | 0.8689 | 0.8551 | 0.8536 | -0.0015 | +0.0153 | 22.2% | 3.51 |
| Satimage | 0.9 | 27 | 0.8689 | 0.8651 | 0.8629 | -0.0021 | +0.0060 | 11.1% | 3.24 |

## Summary

- Completed datasets: PenDigits, LetterRecognition, Satimage
- Skipped datasets: none
- QUBO beats Random at **7/9** (dataset, kappa) settings; mean gain +0.0220.
- Mean QUBO accuracy loss vs Full WiSARD: +0.0236.
- Total wall-clock: 2.74 min.

Figures in [`figures/`](figures/). Global data in [`tabular_summary.csv`](tabular_summary.csv) / [`tabular_summary.tex`](tabular_summary.tex). Per-dataset detail under each dataset subdirectory.
