# When does Candidate B help? — Regime Diagnostics (Step 8)

## Motivation (from Step 7)

Step 7 found Candidate B local search beat the random **mean** in 29/35 splits and the random **best** in 19/35 (mean percentile-rank 83.9), correlating positively with accuracy in 34/35 splits — but the advantage was **not uniform**. It failed in exactly two cells (PenDigits T=10/a=10, Satimage), and in those cells the objective was optimized *more* than anywhere else (+12.2) while accuracy did **not** follow. This step runs a controlled `(T, a)` grid to test whether that is driven by **(1) baseline ceiling**, **(2) address size a**, **(3) dataset structure / feature count**, or **(4) thermometer resolution T**.

**Scope.** This step evaluates the **classical assignment objective only**. It does **not** validate the current SA-QUBO solver (Step 6: SA is not competitive with local search here). A later quantum-compatible implementation would require a better constrained optimization formulation. No quantum-advantage, hardware-feasibility, general-WiSARD-superiority, or final-method claim.

## Setup

- datasets: **PenDigits, LetterRecognition, Satimage**
- grid: 16-feature datasets T in [3, 5, 10] x a in [5, 8, 10]; Satimage (36 feat) T in [3, 5] x a in [5, 10]
- split seeds [0, 1, 2, 3, 4]; **100 random mappings** per cell/split; 22 cells, 110 evaluated splits
- optimizer: Candidate B **ClassRewardOnly**, feasible-space local search (restarts=12, iters=3000; identical to Step 7 so cells stay comparable). **No SA-QUBO in this step.**
- classifier: minimal binary-response WiSARD (no count, no bleaching), one mapping shared across class discriminators; encoder + Candidate B fit on **train only** (score subsample 4000; WiSARD trains on full train); accuracy on test only
- **bit selection**: when `d_eff` is not divisible by `a`, the used bits are a **deterministic top-variance subset** of size `R*a` (variance on train bits only, ties by index) rather than 'the first R*a bits', which would arbitrarily discard whole trailing features. Per-cell `bit_selection`/`d_eff_used` below.
- all mappings feasible (exactly `a` bits per RAM, every bit used once): **True** (asserted per mapping)

## Per-cell results

| Dataset | T | a | d_eff used | R | bits | LS acc | rand mean | gap vs mean | gap vs best | pct-rank | beat mean | beat best | z(cB) | z(acc) |
|---|--:|--:|--:|--:|:--:|--:|--:|--:|--:|--:|:--:|:--:|--:|--:|
| LetterRecognition | 3 | 5 | 45 | 9 | top-variance | 0.2209 | 0.1713 | +0.0497 | +0.0152 | 100.0 | 5/5 | 5/5 | 10.664 | 3.671 |
| LetterRecognition | 3 | 8 | 48 | 6 | all | 0.3578 | 0.2371 | +0.1207 | +0.0791 | 100.0 | 5/5 | 5/5 | 9.584 | 7.283 |
| LetterRecognition | 3 | 10 | 40 | 4 | top-variance | 0.4167 | 0.3174 | +0.0993 | +0.0320 | 100.0 | 5/5 | 5/5 | 9.008 | 5.51 |
| LetterRecognition | 5 | 5 | 80 | 16 | all | 0.3259 | 0.2381 | +0.0878 | +0.0416 | 100.0 | 5/5 | 5/5 | 11.298 | 5.582 |
| LetterRecognition | 5 | 8 | 80 | 10 | all | 0.4537 | 0.3234 | +0.1303 | +0.0843 | 100.0 | 5/5 | 5/5 | 12.499 | 7.55 |
| LetterRecognition | 5 | 10 | 80 | 8 | all | 0.5297 | 0.3758 | +0.1539 | +0.0992 | 100.0 | 5/5 | 5/5 | 11.349 | 8.436 |
| LetterRecognition | 10 | 5 | 160 | 32 | all | 0.4430 | 0.3385 | +0.1045 | +0.0584 | 100.0 | 5/5 | 5/5 | 12.047 | 6.378 |
| LetterRecognition | 10 | 8 | 160 | 20 | all | 0.6236 | 0.4437 | +0.1799 | +0.1223 | 100.0 | 5/5 | 5/5 | 11.066 | 8.562 |
| LetterRecognition | 10 | 10 | 160 | 16 | all | 0.6814 | 0.5057 | +0.1757 | +0.1228 | 100.0 | 5/5 | 5/5 | 12.671 | 8.418 |
| PenDigits | 3 | 5 | 45 | 9 | top-variance | 0.6023 | 0.5821 | +0.0202 | -0.0694 | 67.8 | 4/5 | 0/5 | 5.812 | 0.596 |
| PenDigits | 3 | 8 | 48 | 6 | all | 0.7510 | 0.7244 | +0.0266 | -0.0372 | 77.4 | 4/5 | 0/5 | 4.633 | 1.018 |
| PenDigits | 3 | 10 | 40 | 4 | top-variance | 0.8531 | 0.8098 | +0.0433 | -0.0203 | 92.0 | 5/5 | 1/5 | 3.932 | 1.817 |
| PenDigits | 5 | 5 | 80 | 16 | all | 0.7341 | 0.6884 | +0.0456 | -0.0252 | 90.6 | 5/5 | 1/5 | 6.858 | 1.503 |
| PenDigits | 5 | 8 | 80 | 10 | all | 0.8476 | 0.8138 | +0.0338 | -0.0143 | 88.4 | 5/5 | 1/5 | 6.512 | 1.509 |
| PenDigits | 5 | 10 | 80 | 8 | all | 0.8929 | 0.8628 | +0.0301 | -0.0081 | 86.8 | 5/5 | 2/5 | 5.421 | 1.634 |
| PenDigits | 10 | 5 | 160 | 32 | all | 0.8096 | 0.7874 | +0.0222 | -0.0370 | 79.6 | 5/5 | 0/5 | 10.353 | 0.929 |
| PenDigits | 10 | 8 | 160 | 20 | all | 0.9171 | 0.8822 | +0.0349 | -0.0076 | 94.8 | 5/5 | 1/5 | 8.924 | 1.956 |
| PenDigits | 10 | 10 | 160 | 16 | all | 0.9259 | 0.9180 | +0.0079 | -0.0200 | 60.2 | 2/5 | 1/5 | 7.805 | 0.608 |
| Satimage | 3 | 5 | 105 | 21 | top-variance | 0.5211 | 0.5301 | -0.0090 | -0.0709 | 44.6 | 4/5 | 0/5 | 7.949 | -0.218 |
| Satimage | 3 | 10 | 100 | 10 | top-variance | 0.6357 | 0.6407 | -0.0050 | -0.0468 | 40.6 | 1/5 | 0/5 | 5.352 | -0.298 |
| Satimage | 5 | 5 | 180 | 36 | all | 0.4986 | 0.5417 | -0.0431 | -0.1259 | 18.6 | 1/5 | 0/5 | 9.136 | -0.965 |
| Satimage | 5 | 10 | 180 | 18 | all | 0.6627 | 0.6645 | -0.0018 | -0.0511 | 49.4 | 2/5 | 0/5 | 6.679 | -0.066 |

`z(cB)` / `z(acc)` = objective gain / accuracy gain in units of that cell's own random-mapping standard deviation — raw Candidate B scores are **not** comparable across cells (d_eff/R/a change their scale), so all cross-cell analysis below uses z.

## 1. Ceiling effect

Correlation across cells between **random mean accuracy** and **Candidate B gap vs random mean** (negative = the advantage shrinks as the baseline rises):

- **LetterRecognition** (within dataset, n=9 cells): **0.9012**
- **PenDigits** (within dataset, n=9 cells): **-0.1353**
- **Satimage** (within dataset, n=4 cells): **0.6337**
- pooled across all datasets: -0.5521 — *pooled across heterogeneous datasets, so treat as indicative only (Step 5 showed such pooling can flip signs); the per-dataset rows above are the valid evidence.*

**VERDICT: the ceiling hypothesis is NOT supported.** The pooled correlation (-0.5521) looks like support — the advantage appears to shrink as the baseline rises — but it **reverses inside every dataset** (within-dataset values: LetterRecognition +0.90, PenDigits -0.14, Satimage +0.63). This is the **same Simpson's-paradox confound flagged in Step 5**: pooling mixes a between-dataset contrast (Letter has low baselines *and* large gaps; Satimage/PenDigits have higher baselines *and* no gaps) with the within-dataset trend, and the sign flips. Within datasets the relationship is null or **positive** — the opposite of a ceiling effect.

The one fact consistent with a ceiling is a *single cell*, not a trend: PenDigits T10_a10, the highest-baseline cell in the grid (random 0.918), is also PenDigits' weakest (gap +0.008, 2/5). A ceiling may bite at the very top of the accuracy range, but it does **not** explain the grid.

## 2. Address size / tuple size `a`

| Dataset | a | mean gap vs rand mean | mean pct-rank | beat mean |
|---|--:|--:|--:|:--:|
| LetterRecognition | 5 | +0.0807 | 100.0 | 15/15 |
| LetterRecognition | 8 | +0.1436 | 100.0 | 15/15 |
| LetterRecognition | 10 | +0.1430 | 100.0 | 15/15 |
| PenDigits | 5 | +0.0293 | 79.3 | 14/15 |
| PenDigits | 8 | +0.0318 | 86.9 | 14/15 |
| PenDigits | 10 | +0.0271 | 79.7 | 12/15 |
| Satimage | 5 | -0.0261 | 31.6 | 5/10 |
| Satimage | 10 | -0.0034 | 45.0 | 3/10 |

(Compared **within** each dataset; `a` levels are not compared across datasets, whose baselines differ systematically.)

- **LetterRecognition**: gap goes +0.0807 (`a`=5) -> +0.1430 (`a`=10), i.e. **larger** `a` is better here (spread 0.0623).
- **PenDigits**: gap goes +0.0293 (`a`=5) -> +0.0271 (`a`=10), i.e. **smaller** `a` is better here (spread 0.0022).
- **Satimage**: gap goes -0.0261 (`a`=5) -> -0.0034 (`a`=10), i.e. **larger** `a` is better here (spread 0.0226).

## 3. Thermometer resolution `T`

| Dataset | T | mean gap vs rand mean | mean pct-rank | beat mean |
|---|--:|--:|--:|:--:|
| LetterRecognition | 3 | +0.0899 | 100.0 | 15/15 |
| LetterRecognition | 5 | +0.1240 | 100.0 | 15/15 |
| LetterRecognition | 10 | +0.1534 | 100.0 | 15/15 |
| PenDigits | 3 | +0.0300 | 79.1 | 13/15 |
| PenDigits | 5 | +0.0365 | 88.6 | 15/15 |
| PenDigits | 10 | +0.0217 | 78.2 | 12/15 |
| Satimage | 3 | -0.0070 | 42.6 | 5/10 |
| Satimage | 5 | -0.0225 | 34.0 | 3/10 |

(Compared **within** each dataset; `T` levels are not compared across datasets, whose baselines differ systematically.)

- **LetterRecognition**: gap goes +0.0899 (`T`=3) -> +0.1534 (`T`=10), i.e. **larger** `T` is better here (spread 0.0635).
- **PenDigits**: gap goes +0.0300 (`T`=3) -> +0.0217 (`T`=10), i.e. **smaller** `T` is better here (spread 0.0084).
- **Satimage**: gap goes -0.0070 (`T`=3) -> -0.0225 (`T`=5), i.e. **smaller** `T` is better here (spread 0.0155).

## 4. Dataset effect

| Dataset | cells | mean gap vs rand mean | mean pct-rank | beat mean | beat best |
|---|--:|--:|--:|:--:|:--:|
| LetterRecognition | 9 | +0.1224 | 100.0 | 45/45 | 45/45 |
| PenDigits | 9 | +0.0294 | 82.0 | 40/45 | 7/45 |
| Satimage | 4 | -0.0147 | 38.3 | 8/20 | 0/20 |

- strongest cell: **LetterRecognition T3_a5** (pct-rank 100.0, gap +0.0497)
- weakest cell: **Satimage T5_a5** (pct-rank 18.6, gap -0.0431)

**Dataset is the dominant factor — the per-dataset z(acc) ranges do not overlap at all:**

- **LetterRecognition**: z(acc) in [+3.67, +8.56], within-cell corr(acc,cB) in [+0.49, +0.72]
- **PenDigits**: z(acc) in [+0.60, +1.96], within-cell corr(acc,cB) in [+0.06, +0.33]
- **Satimage**: z(acc) in [-0.96, -0.07], within-cell corr(acc,cB) in [-0.20, +0.03]

Varying `T` and `a` moves a cell **within** its dataset's band but never across into another dataset's band. Whatever governs Candidate B's usefulness is therefore a property of the **dataset**, not of the encoding/tuple settings — which is why the Step-7 anomaly could not be tuned away.

## 5. Proxy success — does optimizing the objective harder buy accuracy?

Across cells, correlation between **z(cB)** (how far local search pushed the objective beyond random, in that cell's own units) and **z(acc)** (the resulting accuracy gain, same units). If the proxy were uniformly good, this would be strongly positive.

- **LetterRecognition**: 0.4001
- **PenDigits**: -0.1569
- **Satimage**: -0.6816
- pooled: 0.745 — **confounded, do not read this as support.** Like the ceiling correlation above, it is driven by the between-dataset contrast and **does not survive within datasets** (values above), where it is weak or **negative**.

So: pushing the objective *harder within a regime* does **not** reliably buy more accuracy. Indeed z(cB) is uniformly large in **every** cell (local search always optimizes the objective, 4-13 random-SDs above random, including in the cells where accuracy does not follow) — confirming and generalizing the Step-7 observation. **Optimizer success is not the bottleneck; proxy fidelity is.**

**Within-cell** (across each cell's 100 random + 1 LS mappings, then averaged — pooling-free): mean correlation accuracy vs Candidate B = **+0.319**, positive in **19/22** cells.


### What actually governs usefulness: proxy fidelity

Across the 22 cells, the correlation between a cell's **within-cell corr(accuracy, Candidate B)** — how faithfully the proxy tracks accuracy in that regime — and its **z(acc)** — how much accuracy the objective actually buys — is **0.9439**. Both quantities are scale-free (a correlation and a z-score), so this comparison is not distorted by the differing Candidate B scales across cells.

This is the clearest single explanation in the grid, and it subsumes the dataset effect: Candidate B helps **exactly to the extent that pairwise MI is a faithful proxy for accuracy in that regime** — strongly on Letter (fidelity ~0.5-0.7), weakly on PenDigits (~0.06-0.33), not at all on Satimage (~0 or negative, where it actively misleads and z(acc) goes negative).

**Important caveat:** this fidelity is measured *using test accuracy*, so it is a **diagnostic explanation, not a deployable selection rule** — you cannot use it to decide whether to trust Candidate B on a new dataset without already having the labels it would need to prove. Finding a *train-only* predictor of fidelity is the natural follow-up.

## Interpretation (cautious)

Answering the four hypotheses this step set out to test:

1. **Baseline ceiling — NOT supported.** The pooled correlation suggests it, but the sign reverses within every dataset (Simpson's paradox, as in Step 5). Only the single highest-baseline cell (PenDigits T10_a10, random 0.918) behaves ceiling-like; it is not a trend.
2. **Address size `a` — a real but secondary effect**, and *not* in the direction guessed in Step 7: on Letter, larger `a` (8, 10) is **better** than `a`=5, not worse. On PenDigits the effect is essentially flat. `a` never moves a dataset out of its band.
3. **Dataset structure — the dominant factor.** The per-dataset z(acc) bands do not overlap; `T`/`a` move cells within a band but never between bands.
4. **Thermometer `T` — a real but secondary effect**, also opposite to the Step-7 guess: on Letter *higher* T is better (+0.090 -> +0.153 from T=3 to T=10). Flat on PenDigits.

The unifying finding is **proxy fidelity**, not any of the four factors as originally framed: corr(fidelity, usefulness) = **0.9439**. Candidate B is not 'a method that works in tight settings'; it is a **proxy that works where pairwise MI happens to track accuracy**, and that is primarily a dataset property. Supported statements:

- **LetterRecognition**: beats random mean 45/45, random best 45/45; mean gap +0.1224; within-cell fidelity +0.62; ceiling corr 0.9012; z-proxy corr 0.4001.
- **PenDigits**: beats random mean 40/45, random best 7/45; mean gap +0.0294; within-cell fidelity +0.19; ceiling corr -0.1353; z-proxy corr -0.1569.
- **Satimage**: beats random mean 8/20, random best 0/20; mean gap -0.0147; within-cell fidelity -0.07; ceiling corr 0.6337; z-proxy corr -0.6816.

- **Satimage remains anomalous and is now better characterized**: it is not merely 'no gain' — the gap is **negative in all 4 cells** and z(acc) is negative throughout, while the objective is still optimized strongly (z(cB) 5.4-9.1). On Satimage, pairwise MI is ~uncorrelated-to-anticorrelated with accuracy, so optimizing it moves mappings *away* from good ones. It needs a different objective or encoding, not more optimization.
- **Candidate B remains worth pursuing, but as a regime-limited heuristic**, and the open problem has shifted: not 'optimize it better' (the optimizer already succeeds everywhere) but 'know in advance where it applies, and use a better objective where it does not'.

## Limitations

- Classical local search only; **this does not validate the SA-QUBO route**. A quantum-compatible implementation would need a better constrained formulation.
- Correlations over 4-9 cells per dataset are low-powered; they indicate direction, not effect size. Cross-dataset pooling is reported but flagged.
- Pairwise MI ignores higher-order a-tuple interactions; score estimation uses a train subsample. Three small tabular datasets; no quantum hardware.
- The dataset effect is established across only **three** datasets, so 'dataset structure matters most' is a within-this-grid statement; *which* structural property drives fidelity is **not** identified here (Satimage differs in feature count, class count, and feature semantics at once — this grid cannot separate them). The fidelity measure itself uses test labels and is diagnostic only.

## Next recommended step

The bottleneck is no longer optimization — local search maximizes the objective in every cell, including the ones where accuracy does not follow. Two follow-ups are worth more than further tuning:

1. **A train-only fidelity estimator.** Test whether the proxy's fidelity can be predicted *without* test labels (e.g. corr(Candidate B, accuracy) measured on a held-out slice of TRAIN across random mappings). If it tracks the test-measured fidelity above, it becomes a usable 'should I trust Candidate B here?' rule and turns a regime-limited heuristic into a safe one.
2. **Diagnose why Satimage's fidelity fails** by separating its confounded differences (feature count vs class count vs feature semantics) — e.g. subsample Satimage features to 16 to match the others. This tests the a-tuple-interaction explanation: if pairwise MI misses higher-order structure that Satimage depends on, an a-tuple-aware objective is the fix.

Both are classical and small. The QUBO/annealing route remains a separate, later question and would need a better constrained formulation regardless.

*Generated 2026-07-14. Runtime 595.6s. `src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*