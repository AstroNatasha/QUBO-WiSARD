# Tabular Encoding Ablation — uniform vs quantile vs gaussian (T=20, a=20)

**Cost-controlled**: for fixed T=20 every encoding yields the same d_eff, RAM count, QUBO variables and couplers. Only threshold placement changes, so any accuracy difference is a *representation* effect, not a QUBO-size effect.

| Dataset | Enc | κ | R | Full | Random | QUBO | Gain | Loss | RAM red. | opt s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| LetterRecognition | gaussian | 0.6 | 16 | 0.9144 | 0.8624 | 0.8778 | +0.0153 | +0.0366 | 41.9% | 8.17 |
| LetterRecognition | gaussian | 0.8 | 16 | 0.9144 | 0.8895 | 0.8981 | +0.0086 | +0.0163 | 24.9% | 7.57 |
| LetterRecognition | gaussian | 0.9 | 16 | 0.9144 | 0.9041 | 0.9089 | +0.0048 | +0.0055 | 12.5% | 6.99 |
| LetterRecognition | quantile | 0.6 | 16 | 0.9124 | 0.8609 | 0.8737 | +0.0128 | +0.0387 | 41.7% | 8.22 |
| LetterRecognition | quantile | 0.8 | 16 | 0.9124 | 0.8906 | 0.8960 | +0.0053 | +0.0164 | 24.9% | 7.57 |
| LetterRecognition | quantile | 0.9 | 16 | 0.9124 | 0.9029 | 0.9058 | +0.0029 | +0.0066 | 12.5% | 6.90 |
| LetterRecognition | uniform | 0.6 | 16 | 0.8103 | 0.6621 | 0.7449 | +0.0828 | +0.0654 | 43.5% | 8.08 |
| LetterRecognition | uniform | 0.8 | 16 | 0.8103 | 0.7401 | 0.7870 | +0.0469 | +0.0233 | 25.0% | 7.62 |
| LetterRecognition | uniform | 0.9 | 16 | 0.8103 | 0.7777 | 0.8025 | +0.0248 | +0.0078 | 12.5% | 7.10 |
| PenDigits | gaussian | 0.6 | 16 | 0.9858 | 0.9733 | 0.9745 | +0.0012 | +0.0112 | 40.2% | 3.15 |
| PenDigits | gaussian | 0.8 | 16 | 0.9858 | 0.9805 | 0.9809 | +0.0004 | +0.0048 | 25.0% | 2.92 |
| PenDigits | gaussian | 0.9 | 16 | 0.9858 | 0.9834 | 0.9837 | +0.0003 | +0.0021 | 12.5% | 2.64 |
| PenDigits | quantile | 0.6 | 16 | 0.9826 | 0.9693 | 0.9729 | +0.0037 | +0.0097 | 41.5% | 3.20 |
| PenDigits | quantile | 0.8 | 16 | 0.9826 | 0.9762 | 0.9783 | +0.0020 | +0.0044 | 24.6% | 2.96 |
| PenDigits | quantile | 0.9 | 16 | 0.9826 | 0.9806 | 0.9800 | -0.0006 | +0.0026 | 12.5% | 2.69 |
| PenDigits | uniform | 0.6 | 16 | 0.9822 | 0.9667 | 0.9723 | +0.0057 | +0.0099 | 42.1% | 3.11 |
| PenDigits | uniform | 0.8 | 16 | 0.9822 | 0.9758 | 0.9804 | +0.0045 | +0.0019 | 24.9% | 2.85 |
| PenDigits | uniform | 0.9 | 16 | 0.9822 | 0.9798 | 0.9815 | +0.0017 | +0.0007 | 12.5% | 2.62 |
| Satimage | gaussian | 0.6 | 36 | 0.8921 | 0.8820 | 0.8841 | +0.0021 | +0.0080 | 41.5% | 6.02 |
| Satimage | gaussian | 0.8 | 36 | 0.8921 | 0.8865 | 0.8912 | +0.0047 | +0.0009 | 22.2% | 5.34 |
| Satimage | gaussian | 0.9 | 36 | 0.8921 | 0.8905 | 0.8902 | -0.0003 | +0.0019 | 11.1% | 4.75 |
| Satimage | quantile | 0.6 | 36 | 0.8945 | 0.8791 | 0.8836 | +0.0045 | +0.0109 | 41.7% | 6.01 |
| Satimage | quantile | 0.8 | 36 | 0.8945 | 0.8858 | 0.8899 | +0.0041 | +0.0046 | 22.2% | 5.27 |
| Satimage | quantile | 0.9 | 36 | 0.8945 | 0.8923 | 0.8940 | +0.0018 | +0.0005 | 11.1% | 4.73 |
| Satimage | uniform | 0.6 | 36 | 0.8810 | 0.8502 | 0.8647 | +0.0144 | +0.0163 | 41.7% | 6.01 |
| Satimage | uniform | 0.8 | 36 | 0.8810 | 0.8673 | 0.8740 | +0.0067 | +0.0070 | 22.2% | 5.44 |
| Satimage | uniform | 0.9 | 36 | 0.8810 | 0.8754 | 0.8682 | -0.0072 | +0.0128 | 12.2% | 4.89 |

QUBO beats Random at 24/27 (dataset, encoding, κ) settings. Total wall 12.08 min.

Detailed statistics and the encoding recommendation are in `statistical_analysis.md`. Per-cell data under `<encoding>/<dataset>/`.