# Factorial analysis — Dataset × address_size (2×2)

Four protocols, identical pipeline (QUBO formulation, objective, SA 500×2000, seeds [1–5], κ∈{0.6,0.8,0.9], sparse backend). Only dataset and address_size vary.

## Comparison table (all four configurations)

| Dataset | Address Size | RAMs/Class | QUBO vars (total) | Couplers/class | Baseline acc | Random acc (κ=0.8) | QUBO acc (κ=0.8) | RAM reduction (κ=0.8) | QUBO solve/seed (s) | Wall time (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EMNIST | 10 | 78 | 780 | 3003 | 0.6691 ± 0.0226 | 0.6533 ± 0.0319 | 0.6609 ± 0.0335 | 21.8% | 96.20 | 7.603 |
| EMNIST | 28 | 28 | 280 | 378 | 0.7653 ± 0.0189 | 0.7520 ± 0.0157 | 0.7518 ± 0.0221 | 24.4% | 20.09 | 1.573 |
| MNIST | 10 | 78 | 780 | 3003 | 0.5294 ± 0.0226 | 0.5228 ± 0.0630 | 0.5360 ± 0.0424 | 21.7% | 99.42 | 1.607 |
| MNIST | 28 | 28 | 280 | 378 | 0.6300 ± 0.0435 | 0.6009 ± 0.0551 | 0.6134 ± 0.0460 | 21.8% | 19.30 | 1.666 |

*(accuracy = mean ± std over 5 seeds; QUBO/Random at canonical κ=0.8)*

## Deterministic problem-size quantities

`n_rams = 784 // address_size`; QUBO vars/class = n_rams; couplers/class = n_rams(n_rams−1)/2. These depend on **address_size only** — identical across datasets, zero within-cell variance — so they are reported as exact values, not ANOVA'd:

| address_size | RAMs/class | QUBO vars total | Couplers/class |
| --- | --- | --- | --- |
| 10 | 78 | 780 | 3003 |
| 28 | 28 | 280 | 378 |

## Two-way ANOVA (Dataset × address_size)

Balanced design (n=5/cell); SS computed exactly. Each response also gets the non-parametric Scheirer–Ray–Hare (SRH) test and Mann–Whitney marginals. When Shapiro/Levene flag violations, SRH is the primary read-out.

### Baseline WiSARD accuracy

- Primary test: **two_way_anova** (assumptions hold: Shapiro p=0.8864, Levene p=0.2851)

| Source | SS | df | F | p (ANOVA) | η² | SRH H | p (SRH) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dataset | 0.094531 | 1 | 115.6907 | 0.0 | 0.6057 | 11.0629 | 0.000881 |
| address_size | 0.048432 | 1 | 59.2734 | 1e-06 | 0.3103 | 5.4914 | 0.01911 |
| interaction | 2.5e-05 | 1 | 0.0302 | 0.864311 | 0.0002 | 0.0 | 1.0 |
| residual | 0.013074 | 16 | — | — | 0.0838 | — | — |

- Mann–Whitney (dataset EMNIST vs MNIST): p=0.001008, rank-biserial=-0.88
- Mann–Whitney (address 10 vs 28): p=0.021134, rank-biserial=0.62

### Random-selection accuracy (κ=0.8)

- Primary test: **two_way_anova** (assumptions hold: Shapiro p=0.7874, Levene p=0.307)

| Source | SS | df | F | p (ANOVA) | η² | SRH H | p (SRH) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dataset | 0.099095 | 1 | 47.9974 | 3e-06 | 0.577 | 11.0629 | 0.000881 |
| address_size | 0.03909 | 1 | 18.9338 | 0.000495 | 0.2276 | 3.5714 | 0.058782 |
| interaction | 0.000535 | 1 | 0.2589 | 0.617803 | 0.0031 | 0.2057 | 0.650147 |
| residual | 0.033033 | 16 | — | — | 0.1923 | — | — |

- Mann–Whitney (dataset EMNIST vs MNIST): p=0.001008, rank-biserial=-0.88
- Mann–Whitney (address 10 vs 28): p=0.064022, rank-biserial=0.5

### QUBO-WiSARD accuracy (κ=0.8)

- Primary test: **two_way_anova** (assumptions hold: Shapiro p=0.679, Levene p=0.4854)

| Source | SS | df | F | p (ANOVA) | η² | SRH H | p (SRH) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dataset | 0.086698 | 1 | 62.8577 | 1e-06 | 0.6004 | 11.5714 | 0.00067 |
| address_size | 0.035415 | 1 | 25.6762 | 0.000114 | 0.2452 | 3.8629 | 0.049366 |
| interaction | 0.000231 | 1 | 0.1676 | 0.687661 | 0.0016 | 0.0229 | 0.879829 |
| residual | 0.022068 | 16 | — | — | 0.1528 | — | — |

- Mann–Whitney (dataset EMNIST vs MNIST): p=0.000769, rank-biserial=-0.9
- Mann–Whitney (address 10 vs 28): p=0.053903, rank-biserial=0.52

### RAM reduction (QUBO, κ=0.8)

- Primary test: **two_way_anova** (assumptions hold: Shapiro p=0.4109, Levene p=0.0537)

| Source | SS | df | F | p (ANOVA) | η² | SRH H | p (SRH) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dataset | 9.398205 | 1 | 100.7715 | 0.0 | 0.332 | 5.6763 | 0.017195 |
| address_size | 9.343445 | 1 | 100.1844 | 0.0 | 0.33 | 4.2636 | 0.038938 |
| interaction | 8.077205 | 1 | 86.6072 | 0.0 | 0.2853 | 2.2768 | 0.131319 |
| residual | 1.4922 | 16 | — | — | 0.0527 | — | — |

- Mann–Whitney (dataset EMNIST vs MNIST): p=0.01914, rank-biserial=-0.6
- Mann–Whitney (address 10 vs 28): p=0.042854, rank-biserial=0.52

### QUBO optimization time (per seed, all κ)

- Primary test: **scheirer_ray_hare** (assumptions VIOLATED: Shapiro p=0.0, Levene p=0.3416)

| Source | SS | df | F | p (ANOVA) | η² | SRH H | p (SRH) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dataset | 7.381125 | 1 | 0.4485 | 0.51262 | 0.0002 | 0.0 | 1.0 |
| address_size | 30514.453205 | 1 | 1853.9535 | 0.0 | 0.9906 | 14.2857 | 0.000157 |
| interaction | 20.060045 | 1 | 1.2188 | 0.285927 | 0.0007 | 0.0514 | 0.820596 |
| residual | 263.346 | 16 | — | — | 0.0085 | — | — |

- Mann–Whitney (dataset EMNIST vs MNIST): p=1.0, rank-biserial=0.0
- Mann–Whitney (address 10 vs 28): p=0.000183, rank-biserial=-1.0

### Total compute time per seed

- Primary test: **scheirer_ray_hare** (assumptions VIOLATED: Shapiro p=0.0, Levene p=0.3482)

| Source | SS | df | F | p (ANOVA) | η² | SRH H | p (SRH) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dataset | 6.295654 | 1 | 0.3788 | 0.546907 | 0.0002 | 0.0229 | 0.879829 |
| address_size | 30882.372747 | 1 | 1858.0946 | 0.0 | 0.9906 | 14.2857 | 0.000157 |
| interaction | 19.918284 | 1 | 1.1984 | 0.289844 | 0.0006 | 0.0057 | 0.939743 |
| residual | 265.927238 | 16 | — | — | 0.0085 | — | — |

- Mann–Whitney (dataset EMNIST vs MNIST): p=0.909722, rank-biserial=-0.04
- Mann–Whitney (address 10 vs 28): p=0.000183, rank-biserial=-1.0

## How much of the accuracy change comes from each factor?

From the **baseline-accuracy** ANOVA (η² = share of total variance):
- Dataset: **60.6%**
- address_size: **31.0%**
- Interaction: **0.0%**
- Residual (seed noise): **8.4%**

For **QUBO accuracy** (κ=0.8): Dataset 60.0%, address_size 24.5%, interaction 0.2%.

## Interpretation

**Cell baseline accuracies:** EMNIST a=10 0.669, EMNIST a=28 0.765, MNIST a=10 0.529, MNIST a=28 0.630.

- **address_size effect** (a=10→28): +0.096 on EMNIST, +0.101 on MNIST — same sign, near-identical magnitude.
- **Dataset effect** (EMNIST−MNIST): +0.140 at a=10, +0.135 at a=28 — consistent across address sizes.
- The **interaction is NOT significant** (ANOVA p=0.864311, η²=0.0002): the two factors act **additively**. address_size=28 improves accuracy on *both* datasets, and EMNIST beats MNIST at *both* address sizes (parallel lines in the interaction plot).
- This resolves the original OLD-vs-NEW confound: that single comparison (EMNIST a=10 → MNIST a=28) moved the dataset (Δ≈-0.135, hurts) AND address_size (Δ≈+0.096, helps) at once, so two large, individually-significant main effects partially cancelled — making the change look minor when in fact *both* knobs matter strongly.
- QUBO complexity: a=28 cuts variables 780→280 (−64.1%) and couplers 3003→378 (−87.4%), driven by address_size only (η²=0.9906 of solve-time variance).
- **Trade-off:** because a=28 *raises* accuracy on both datasets *and* shrinks the QUBO, the size reduction is not paid for in accuracy — it is a Pareto improvement (EMNIST a=28 dominates all other cells: fewest variables AND highest QUBO accuracy; see Pareto figure). Dataset is a separate additive lever.
- **Caveat:** the binarization threshold (0.15) was kept fixed across datasets (no hyperparameter re-tuning, per the experimental constraint). It was originally tuned on EMNIST, which plausibly contributes to MNIST's lower absolute accuracy; this affects the dataset main effect's magnitude but not the address_size finding.

## Paper recommendation (quantitative)

- **Primary experiment:** the configuration that is both quantum-feasible (a=28 → 280 vars, 378 couplers) AND highest accuracy. Among the a=28 cells, EMNIST a=28 (baseline 0.765) beats MNIST a=28 (0.630). → recommend **EMNIST, a=28** as the headline quantum result.
- **Baseline / reference:** the corresponding a=10 cell of the SAME dataset (isolating the address-size effect without changing the dataset).
- **Supplementary material:** the remaining two cells, to document the full factorial and the Dataset×address_size interaction.

This recommendation is driven by the ANOVA effect sizes above and the exact QUBO-size counts, not by preference.
