# Tabular QUBO-WiSARD Benchmark — T=20, address_size=20

**This is the tabular protocol. It is kept separate from the MNIST/EMNIST image protocol; do not merge the two summaries without a clear label.**

## Protocol (fixed across all datasets — not tuned per dataset)

- encoding: uniform thermometer, T=20 (per-feature min-max scaling fit on train)
- address_size: 20
- response: binary (bleach=1); backend: sparse RAM
- kappa: [0.6, 0.8, 0.9]; seeds: [1, 2, 3, 4, 5]
- QUBO: alpha=3.0, beta=0.2, lambda=1.5 (formulation unchanged)
- solver: simulated annealing, num_reads=500, num_sweeps=2000
- split: test 25%, val 20% of train, stratified, seed 42

## Datasets and verified structure

| Dataset | samples | features | classes | d_eff (T=20) | RAMs/class | couplers/class | status |
|---|--:|--:|--:|--:|--:|--:|---|
| PenDigits | 10992 | 16 | 10 | 320 | 16 | 120 | completed |
| LetterRecognition | 20000 | 16 | 26 | 320 | 16 | 120 | completed |
| Satimage | 6430 | 36 | 6 | 720 | 36 | 630 | completed |

## Results (mean over 5 seeds)

| Dataset | kappa | R | Full | Random | QUBO | Gain vs Random | Loss vs Full | RAM red. | opt/seed (s) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| PenDigits | 0.6 | 16 | 0.9822 | 0.9667 | 0.9723 | +0.0057 | +0.0099 | 42.1% | 3.09 |
| PenDigits | 0.8 | 16 | 0.9822 | 0.9758 | 0.9804 | +0.0045 | +0.0019 | 24.9% | 2.83 |
| PenDigits | 0.9 | 16 | 0.9822 | 0.9798 | 0.9815 | +0.0017 | +0.0007 | 12.5% | 2.59 |
| LetterRecognition | 0.6 | 16 | 0.8103 | 0.6621 | 0.7449 | +0.0828 | +0.0654 | 43.5% | 7.98 |
| LetterRecognition | 0.8 | 16 | 0.8103 | 0.7401 | 0.7870 | +0.0469 | +0.0233 | 25.0% | 7.47 |
| LetterRecognition | 0.9 | 16 | 0.8103 | 0.7777 | 0.8025 | +0.0248 | +0.0078 | 12.5% | 6.92 |
| Satimage | 0.6 | 36 | 0.8810 | 0.8502 | 0.8647 | +0.0144 | +0.0163 | 41.7% | 5.95 |
| Satimage | 0.8 | 36 | 0.8810 | 0.8673 | 0.8740 | +0.0067 | +0.0070 | 22.2% | 5.40 |
| Satimage | 0.9 | 36 | 0.8810 | 0.8754 | 0.8682 | -0.0072 | +0.0128 | 12.2% | 4.88 |

## Summary

- Completed datasets: PenDigits, LetterRecognition, Satimage
- Skipped datasets: none
- QUBO beats Random at **8/9** (dataset, kappa) settings; mean gain +0.0200.
- Mean QUBO accuracy loss vs Full WiSARD: +0.0161.
- Total wall-clock: 3.99 min.

Figures in [`figures/`](figures/). Global data in [`tabular_summary.csv`](tabular_summary.csv) / [`tabular_summary.tex`](tabular_summary.tex). Per-dataset detail under each dataset subdirectory.
