# Class-Aware Bit-to-RAM Assignment — Step 4 Report

**Follow-up to the Step-3 negative result.** In Step 3, minimizing within-RAM *redundancy* reduced the redundancy objective but did **not** improve WiSARD test accuracy over random mappings, and redundancy did not correlate with accuracy. Step 4 tests **supervised, class-aware** assignment objectives on the same setup. No general-improvement, quantum-advantage, or hardware claim is made.

## Setup

- dataset: **PenDigits (OpenML)** (16 raw features)
- split (stratified, seed 42): train 7034 / val 1759 / test 2199 (same as Step 3; val held out, unused)
- encoding: uniform thermometer T=5; d_eff=80; a=5; R=16; constant bits=0
- WiSARD: binary response (no count, no bleaching); identical mapping across classes; same split/encoding/R/a/inference rule for every strategy

## Class-aware scores implemented

- **Candidate A** — same-class co-activation discriminability: `S_A[i,k] = mean_c |P(x_i=1,x_k=1|y=c) - P(x_i=1,x_k=1|y!=c)|`.
- **Candidate B** — label-separation mutual information of the 2-bit pattern `p = 2*x_i + x_k`: `S_B[i,k] = MI(p; y)` (bincount MI, equal to `sklearn.metrics.mutual_info_score`).
Both symmetric, zero diagonal, normalized to [0,1].

- gamma values tested: [0.5, 1.0, 2.0] (objective `C_pair = redundancy - gamma*S`, or `-gamma*S` for ClassRewardOnly).

## Results (test accuracy; within-RAM scores)

Random (n=20): accuracy mean **0.7242**, std 0.0235, best 0.7849, worst 0.6799; within-RAM redundancy mean 29.30 (best 24.98); classA mean 69.52; classB mean 82.22.

| Strategy | method | accuracy | within-RAM red | within-RAM cA | within-RAM cB | feasible |
|---|---|--:|--:|--:|--:|:--:|
| RedundancyOnly | SA | 0.7553 | 24.16 | 70.15 | 83.60 | True |
| RedundancyOnly | LS | 0.6821 | 14.37 | 70.96 | 85.55 | True |
| ClassRewardOnly[A]g1.0 | SA | 0.7158 | 29.73 | 76.15 | 81.59 | True |
| ClassRewardOnly[A]g1.0 | LS | 0.5484 | 48.39 | 95.44 | 74.54 | True |
| ClassRewardMinusRedundancy[A]g0.5 | SA | 0.7131 | 24.78 | 70.93 | 83.12 | True |
| ClassRewardMinusRedundancy[A]g0.5 | LS | 0.7613 | 16.22 | 80.27 | 85.29 | True |
| ClassRewardMinusRedundancy[A]g1.0 | SA | 0.7253 | 25.10 | 74.00 | 83.02 | True |
| ClassRewardMinusRedundancy[A]g1.0 | LS | 0.7140 | 18.82 | 84.41 | 84.25 | True |
| ClassRewardMinusRedundancy[A]g2.0 | SA | 0.6971 | 28.64 | 76.69 | 82.29 | True |
| ClassRewardMinusRedundancy[A]g2.0 | LS | 0.6971 | 24.98 | 88.43 | 82.29 | True |
| ClassRewardOnly[B]g1.0 | SA | 0.6953 | 27.21 | 69.48 | 83.54 | True |
| ClassRewardOnly[B]g1.0 | LS | 0.7262 | 18.87 | 69.19 | 86.85 | True |
| ClassRewardMinusRedundancy[B]g0.5 | SA | 0.7290 | 24.02 | 70.66 | 83.49 | True |
| ClassRewardMinusRedundancy[B]g0.5 | LS | 0.7435 | 14.31 | 71.11 | 85.65 | True |
| ClassRewardMinusRedundancy[B]g1.0 | SA | 0.7499 | 23.41 | 71.87 | 84.19 | True |
| ClassRewardMinusRedundancy[B]g1.0 | LS | 0.7658 | 14.31 | 71.53 | 86.00 | True |
| ClassRewardMinusRedundancy[B]g2.0 | SA | 0.7617 | 23.88 | 68.22 | 83.99 | True |
| ClassRewardMinusRedundancy[B]g2.0 | LS | 0.7599 | 15.09 | 72.38 | 86.30 | True |
| Greedy-ClassMinusRed[A]g1.0 | greedy | 0.7281 | 21.15 | 79.90 | 83.61 | True |

## Correlation with accuracy (across all feasible mappings)

- corr(accuracy, within-RAM **redundancy**) = **-0.546** (expected negative if lower redundancy helps)
- corr(accuracy, within-RAM **classA** score) = **-0.540** (expected positive if class-aware grouping helps)
- corr(accuracy, within-RAM **classB** score) = **+0.647** (expected positive)

## Interpretation (cautious)

- At least one class-aware score correlates **more strongly** with accuracy than raw redundancy, and in the expected (positive) direction — the supervised signal tracks accuracy better than the unsupervised redundancy objective did in Step 3.
- At least one class-aware mapping **exceeds the random mean** (class-aware best 0.7658 vs random mean 0.7242) but not the random best; within the random spread.
- For reference, the redundancy-only strategy's best accuracy was 0.7553 (Step-3-style objective).

**Comparison with Step 3:** Step 3 (redundancy-only) reduced redundancy but did not improve accuracy (redundancy--accuracy correlation ~0). Step 4 adds supervised class-aware objectives; the table and correlations above show whether the supervised signal does better. Any positive finding here is limited to this single dataset/setting and small number of mappings.

## Limitations

- One dataset (PenDigits), one setting (T=5, d_eff=80, a=5, R=16), few mappings.
- Pairwise scores are proxies; grouping high-pair-score bits does not directly optimize accuracy, and pair scores ignore higher-order (a-tuple) interactions.
- Classical SA only (with penalty escalation for feasibility); no quantum hardware.
- gamma and penalties lightly explored; no per-dataset tuning.

## Next recommended step

If a class-aware objective shows a real (positive-direction, above-random) signal, test its robustness across seeds, more tabular datasets, and (T,a,R) settings, and consider a proper accuracy-guided or a-tuple-aware criterion. If not, the pairwise-objective route (redundancy or class-aware) is likely insufficient, and a direct accuracy-driven assignment search (or abandoning the assignment-QUBO direction) should be considered. Keep instances small enough for SA and exact verification.

*Generated 2026-07-14. Total runtime 122.5s. Class-aware objective study; classical SA only; `src/qubo_wizard/` untouched; no quantum-advantage or general-superiority claim.*