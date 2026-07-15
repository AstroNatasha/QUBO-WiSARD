# Class-Aware MI Objective — Robustness Study (Step 5)

**Follow-up to Step 4.** Step 4 found that the label-separation mutual-information pair score (Candidate B) correlated positively with WiSARD accuracy (~+0.65) and beat the random-mapping mean (but not the random best) on one PenDigits split. Step 5 tests robustness across multiple stratified train/test splits and a second same-size dataset. No general-improvement, final-superiority, or quantum-advantage claim is made.

## Setup

- datasets used: **PenDigits, LetterRecognition** (16-feature tabular, giving the small setting d_eff=80, R=16). Satimage (36 feat -> d_eff=180, R=36) was **excluded** to keep the same small setting and bounded runtime.
- split seeds: [0, 1, 2, 3, 4] (stratified train/test, 75%/25%); encoder, redundancy, and Candidate B score fit on **train only**.
- uniform thermometer T=5; a=5; R=16; binary WiSARD response (no count, no bleaching); identical mapping across classes.
- random mappings per split: **50**. Class objective: `C_pair = redundancy - gamma*S_B`, gamma in [0.5, 1.0, 2.0] (plus ClassRewardOnly = `-gamma*S_B`). Solvers: SA-QUBO (penalty escalation from lambda=10 for feasibility) and feasible-space local search.

## Aggregate results across splits

| Strategy | method | acc mean±std | mean gap vs rand mean | splits > rand mean | splits > rand best | avg pct-rank | mean redundancy | mean classB |
|---|---|--:|--:|:--:|:--:|--:|--:|--:|
| CandidateB_ClassMinusRedg0.5 | LS | 0.4969±0.2317 | +0.0325 | 10/10 | 0/10 | 88.2 | 9.225 | 63.336 |
| CandidateB_ClassMinusRedg0.5 | SA | 0.4771±0.2258 | +0.0128 | 8/10 | 0/10 | 67.8 | 16.679 | 62.088 |
| CandidateB_ClassMinusRedg1.0 | LS | 0.5018±0.2329 | +0.0374 | 10/10 | 0/10 | 91.4 | 9.176 | 63.414 |
| CandidateB_ClassMinusRedg1.0 | SA | 0.4777±0.2325 | +0.0133 | 7/10 | 1/10 | 63.0 | 16.279 | 62.223 |
| CandidateB_ClassMinusRedg2.0 | LS | 0.4929±0.2276 | +0.0285 | 9/10 | 0/10 | 83.8 | 9.636 | 63.696 |
| CandidateB_ClassMinusRedg2.0 | SA | 0.4799±0.2361 | +0.0155 | 8/10 | 0/10 | 68.6 | 16.241 | 62.173 |
| CandidateB_ClassRewardOnlyg1.0 | LS | 0.5269±0.2170 | +0.0625 | 10/10 | 7/10 | 94.8 | 16.131 | 64.496 |
| CandidateB_ClassRewardOnlyg1.0 | SA | 0.4803±0.2347 | +0.0160 | 7/10 | 0/10 | 66.4 | 18.096 | 62.141 |
| RedundancyOnly | LS | 0.4953±0.2306 | +0.0309 | 9/10 | 1/10 | 85.0 | 9.261 | 63.214 |
| RedundancyOnly | SA | 0.4696±0.2276 | +0.0053 | 6/10 | 0/10 | 57.6 | 16.569 | 62.068 |

(`n_splits` = 10 across 2 dataset(s) x 5 seeds. avg pct-rank = mean percentile of the mapping's accuracy within that split's random-accuracy distribution; 50 = median random, 100 = above all random mappings.)

## Per-dataset accuracy level (why pooled correlations are confounded)

- PenDigits: random accuracy mean 0.689 (range [0.610, 0.769])
- LetterRecognition: random accuracy mean 0.240 (range [0.205, 0.301])

The datasets sit at very different accuracy levels (a many-class task like Letter Recognition is far harder in this tiny setting than PenDigits). **Correlations pooled across datasets therefore mostly reflect this between-dataset gap, not mapping quality**, and must not be over-interpreted (see the sign flip below). The trustworthy evidence is the *within-split* correlations and the *per-split* percentile-rank / beats-random metrics.

## Correlation with accuracy

**Pooled across all datasets/splits (CONFOUNDED — do not headline):** corr(acc, redundancy) = +0.899, corr(acc, Candidate B) = +0.994, corr(acc, combined) = -0.953. Note the redundancy correlation *flips sign* versus the within-dataset value (negative within a dataset, positive pooled) — a clear confounding artifact from mixing the two accuracy levels.

**Per-split, within-dataset (VALID evidence, n=10 splits):**

- LetterRecognition|split0: corr(acc, classB) +0.722, corr(acc, redundancy) -0.319
- LetterRecognition|split1: corr(acc, classB) +0.618, corr(acc, redundancy) -0.421
- LetterRecognition|split2: corr(acc, classB) +0.671, corr(acc, redundancy) -0.315
- LetterRecognition|split3: corr(acc, classB) +0.645, corr(acc, redundancy) -0.460
- LetterRecognition|split4: corr(acc, classB) +0.665, corr(acc, redundancy) -0.252
- PenDigits|split0: corr(acc, classB) +0.477, corr(acc, redundancy) -0.414
- PenDigits|split1: corr(acc, classB) +0.355, corr(acc, redundancy) -0.304
- PenDigits|split2: corr(acc, classB) +0.561, corr(acc, redundancy) -0.430
- PenDigits|split3: corr(acc, classB) +0.446, corr(acc, redundancy) -0.372
- PenDigits|split4: corr(acc, classB) +0.378, corr(acc, redundancy) -0.292

Candidate B is positively correlated with accuracy in **10/10** splits (mean +0.554); redundancy is negatively correlated in **10/10** splits (mean -0.358); and |classB| exceeds |redundancy| in **10/10** splits.

## Interpretation (cautious)

- **Within-split, Candidate B correlates positively with accuracy in every split** (10/10; mean +0.554), and more strongly than redundancy in 10/10 splits. The Step-4 single-split signal **replicates robustly** across splits and both datasets.
- Best Candidate B strategy by percentile-rank (**CandidateB_ClassRewardOnlyg1.0 LS**): beats the random mean in **10/10** splits and the random best in **7/10** splits; average percentile-rank **94.8** within the random distribution.
- Candidate B (local search) mappings reliably land in the **upper part** of the random-accuracy distribution — they **avoid poor random mappings** and beat the random mean, even though most do not reach the random best.
- Note that local-search mappings dominate the SA-QUBO mappings here (higher percentile-rank), as in earlier steps; the SA budget/penalty scaling is the limiting factor for the QUBO route, not the objective.

**Link to Step 4:** this study directly re-tests the single-split Step-4 finding across multiple splits and 2 datasets. The table and correlations above indicate whether the Candidate B signal is robust or split-specific.

## Limitations

- One small setting (T=5, d_eff=80, a=5, R=16); 16-feature datasets only (Satimage excluded); a handful of splits and mappings.
- Pairwise MI ignores higher-order a-tuple interactions and is a proxy for, not a measure of, accuracy.
- Classical SA only (with penalty escalation); no quantum hardware; no per-dataset tuning.

## Next recommended step

If Candidate B is robustly positive and lands in the upper part of the random distribution but still does not beat the random best, the pairwise objective is likely capturing a real-but-partial signal; consider an a-tuple-aware or directly accuracy-guided assignment criterion, or accept it as a mild, reliable heuristic. If it is not robust, deprioritize the assignment-QUBO direction. Either way, widen to more datasets/settings only after the objective is settled. Keep instances small enough for SA and exact verification.

*Generated 2026-07-14. Total runtime 332.6s. Robustness study; classical SA only; `src/qubo_wizard/` untouched; no quantum-advantage or general-superiority claim.*