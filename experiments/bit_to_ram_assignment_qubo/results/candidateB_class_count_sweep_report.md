# Does CandidateB's class-aware advantage scale with class count? (Step 18)

## Question

Step 16 found that under `count_log` CandidateB's advantage over the **class-blind** RedundancyOnly control was concentrated: the per-cell margin exceeded +0.005 in only **4/10 cells**, driven almost entirely by **Letter Recognition (26 classes)** (+0.040 vs the control's -0.004). This step asks the follow-up it recommended: **does CandidateB's advantage over Random and over RedundancyOnly increase as the number of classes increases?**

See Step 16: `run_candidateB_countlog_rebase.py` / `results/candidateB_countlog_rebase_report.md`.

**Scope.** This tests a **classical** hypothesis about *when* the CandidateB assignment objective is useful. It does **not** validate the SA-QUBO solver or a quantum implementation. No general-WiSARD-superiority, large-gain, quantum-advantage, hardware-feasibility, or final-method claim is made.

## Setup

- **Letter Recognition only.** Controlled class-subset tasks: the **alphabetically first K classes**, K in **[5, 10, 15, 20, 26]**. Letter is near-balanced (per-class 734-813, ratio ~0.90), so the first-K subset is itself balanced — a clean deterministic choice, documented rather than tuned.
- inference: **`count_log` PRIMARY**; `binary_argmax` computed but **reference only**.
- settings: **T5_a10 (primary)** and T10_a10; splits [0, 1, 2, 3, 4]; **100 random mappings** per split.
- strategies: **CandidateB_LS** (class-aware ClassRewardOnly) and **RedundancyOnly_LS** (class-blind negative control). Optimizer: feasible-space local search (no SA-QUBO).
- encoder, Candidate B scores, redundancy matrix and count memory all fit **train-only**; test labels used for evaluation only.
- all mappings feasible: **True**.

## Task profile per class count (`count_log`, T5_a10)

| K classes | n train | n test | majority baseline | random mean acc | balance ratio |
|--:|--:|--:|--:|--:|--:|
| 5 | 2898 | 966 | 0.2081 | 0.9043 | 0.91 |
| 10 | 5736 | 1912 | 0.1051 | 0.8147 | 0.91 |
| 15 | 8607 | 2869 | 0.0701 | 0.7847 | 0.91 |
| 20 | 11523 | 3841 | 0.0523 | 0.7421 | 0.91 |
| 26 | 15000 | 5000 | 0.0406 | 0.7135 | 0.90 |

More classes => lower majority baseline and lower random-mean accuracy: **class count and task difficulty are confounded on Letter** (they move together by construction). Comparison D below keeps this in view.

## A. CandidateB vs Random, per class count

### `count_log`, T5_a10 *(primary)*

| K | random mean | random best | CandidateB acc | gap vs mean | gap vs best | pct-rank | beats mean | beats best |
|--:|--:|--:|--:|--:|--:|--:|:--:|:--:|
| 5 | 0.9043 | 0.9275 | 0.9139 | **+0.0096** | -0.0137 | 78.8 | 5/5 | 0/5 |
| 10 | 0.8147 | 0.8367 | 0.8306 | **+0.0159** | -0.0061 | 91.6 | 5/5 | 1/5 |
| 15 | 0.7847 | 0.8024 | 0.8067 | **+0.0220** | +0.0043 | 98.4 | 5/5 | 3/5 |
| 20 | 0.7421 | 0.7597 | 0.7770 | **+0.0350** | +0.0173 | 100.0 | 5/5 | 5/5 |
| 26 | 0.7135 | 0.7315 | 0.7537 | **+0.0403** | +0.0222 | 100.0 | 5/5 | 5/5 |

### `count_log`, T10_a10

| K | random mean | random best | CandidateB acc | gap vs mean | gap vs best | pct-rank | beats mean | beats best |
|--:|--:|--:|--:|--:|--:|--:|:--:|:--:|
| 5 | 0.9234 | 0.9404 | 0.9340 | **+0.0106** | -0.0064 | 89.2 | 5/5 | 0/5 |
| 10 | 0.8463 | 0.8605 | 0.8619 | **+0.0156** | +0.0015 | 99.2 | 5/5 | 3/5 |
| 15 | 0.8189 | 0.8340 | 0.8508 | **+0.0318** | +0.0167 | 100.0 | 5/5 | 5/5 |
| 20 | 0.7804 | 0.7954 | 0.8176 | **+0.0372** | +0.0223 | 100.0 | 5/5 | 5/5 |
| 26 | 0.7657 | 0.7819 | 0.8049 | **+0.0393** | +0.0230 | 100.0 | 5/5 | 5/5 |

## B. CandidateB vs RedundancyOnly (class-blind control), per class count

Both objectives use the same optimizer/budget/mappings/splits; the difference isolates the **class-aware** component. Paired within each split.

### `count_log`, T5_a10 *(primary)*

| K | CandidateB acc | RedundancyOnly acc | CandidateB - control | control gap vs random | CandidateB wins |
|--:|--:|--:|--:|--:|:--:|
| 5 | 0.9139 | 0.8971 | **+0.0168** | -0.0072 | 4/5 |
| 10 | 0.8306 | 0.8152 | **+0.0155** | +0.0004 | 5/5 |
| 15 | 0.8067 | 0.7792 | **+0.0275** | -0.0054 | 5/5 |
| 20 | 0.7770 | 0.7430 | **+0.0340** | +0.0009 | 5/5 |
| 26 | 0.7537 | 0.7098 | **+0.0440** | -0.0037 | 5/5 |

### `count_log`, T10_a10

| K | CandidateB acc | RedundancyOnly acc | CandidateB - control | control gap vs random | CandidateB wins |
|--:|--:|--:|--:|--:|:--:|
| 5 | 0.9340 | 0.9176 | **+0.0164** | -0.0058 | 5/5 |
| 10 | 0.8619 | 0.8402 | **+0.0218** | -0.0062 | 5/5 |
| 15 | 0.8508 | 0.8153 | **+0.0354** | -0.0036 | 5/5 |
| 20 | 0.8176 | 0.7792 | **+0.0384** | -0.0012 | 5/5 |
| 26 | 0.8049 | 0.7616 | **+0.0433** | -0.0041 | 5/5 |

## C. Does the advantage grow with class count?

Trend fits use **split-level points** (5 K-values x 5 splits = 25 points per setting), OLS slope with Pearson/Spearman correlation.

### `count_log`, T5_a10 *(primary)*

| quantity vs K | slope per +1 class | Pearson r | Spearman r |
|---|--:|--:|--:|
| CandidateB gap vs random mean | +0.001541 | +0.8840 | +0.8943 |
| CandidateB gap vs random best | +0.001821 | +0.9027 | +0.9061 |
| CandidateB percentile-rank | +0.961004 | +0.5867 | +0.8187 |
| CandidateB - RedundancyOnly (class-aware margin) | +0.001407 | +0.7407 | +0.7689 |
| RedundancyOnly gap vs random (control) | +0.000135 | +0.1269 | +0.2000 |

### `count_log`, T10_a10

| quantity vs K | slope per +1 class | Pearson r | Spearman r |
|---|--:|--:|--:|
| CandidateB gap vs random mean | +0.001504 | +0.8694 | +0.8276 |
| CandidateB gap vs random best | +0.001514 | +0.8516 | +0.8158 |
| CandidateB percentile-rank | +0.422157 | +0.5453 | +0.7582 |
| CandidateB - RedundancyOnly (class-aware margin) | +0.001349 | +0.8399 | +0.8475 |
| RedundancyOnly gap vs random (control) | +0.000155 | +0.2196 | +0.2550 |

## D. Is the effect explained by class count, difficulty, or baseline level?

K, random-mean accuracy and majority baseline are **mutually confounded** on Letter (more classes -> harder task -> lower baseline). We report all three correlations side by side and refuse to attribute the effect to K alone when they move together.

### `count_log`, T5_a10 *(primary)*

- Confounding among explanations: corr(K, random_mean) = **-0.9624**, corr(K, majority) = **-0.8957**, corr(random_mean, majority) = **+0.9723**.
- CandidateB gain vs random correlates with: K **+0.8840**, random_mean **-0.8529**, majority **-0.7763**.
- Class-aware margin (CandidateB - control) correlates with: K **+0.7407**, random_mean **-0.6722**, majority **-0.5932**.

### `count_log`, T10_a10

- Confounding among explanations: corr(K, random_mean) = **-0.9522**, corr(K, majority) = **-0.8957**, corr(random_mean, majority) = **+0.9784**.
- CandidateB gain vs random correlates with: K **+0.8694**, random_mean **-0.8670**, majority **-0.8301**.
- Class-aware margin (CandidateB - control) correlates with: K **+0.8399**, random_mean **-0.8278**, majority **-0.7966**.

## Interpretation (cautious)

**Primary evidence is the `count_log`, T5_a10 setting.**

- CandidateB's **gap over random** vs K: slope +0.001541 per added class, Pearson r +0.8840.
- CandidateB's **class-aware margin over the control** (CandidateB - RedundancyOnly) vs K: slope +0.001407 per added class, Pearson r +0.7407. Overall that margin is mean +0.0275 (CandidateB better in 24/25 splits, sign-test p=7.7e-07).

- **Supported conclusion: CandidateB's advantage increases with class count on Letter.** Both its gap over random and, more tellingly, its margin over the class-blind control rise with K. This gives the class-aware objective a real domain — **richer multi-class settings** — consistent with the Step-16 observation that its edge was concentrated in 26-class Letter.

- **Difficulty vs class count (Comparison D).** The class-aware margin correlates with K (+0.7407), with random-mean accuracy (-0.6722) and with the majority baseline (-0.5932). Because these three are strongly confounded on Letter (corr(K, random_mean) = -0.9624), the data **cannot cleanly separate** 'more classes' from 'harder task / lower baseline'. The nominally strongest single correlate is **class count K**, but the margin is small and this is not decisive.

  So the honest reading is bounded: on Letter, CandidateB's class-aware edge is **larger where there are more classes AND the task is harder** — these are the same axis here and cannot be told apart. Equally consistent with *'CandidateB is most useful in richer multi-class settings'* and with *'CandidateB helps more when the task is harder / the baseline is lower'*.

- **What this does NOT show.** No general WiSARD superiority; no large accuracy improvement (gaps are ~0.01-0.05); no quantum advantage; no hardware feasibility; no final method. A single dataset cannot separate 'class count' from 'Letter's own structure'.

- **Explicit scope.** This step tests a **classical hypothesis about when the CandidateB assignment objective is useful. It does not validate the SA-QUBO solver or a quantum implementation.**

## Next recommended step

- The class-count signal on Letter is suggestive but **confounded with difficulty and confined to one dataset**. The clean follow-up is a **cross-dataset** test that varies class count *across* genuinely different datasets (e.g. holding difficulty roughly fixed), to separate 'many classes' from 'Letter's structure' and from 'hard task'. That is the only way to turn this bounded observation into a claim about class count as such.
- Either way: **do not** scale up the QUBO/QC pipeline on this evidence (Step 6: SA is not competitive with local search on this objective; Step 11: an a-tuple-aware objective is unmotivated).

## Reference only — `binary_argmax`

Reported for completeness; **not** a basis for any claim (Steps 12-16: the binary rule inflates the effect via tie structure).

- T5_a10 CandidateB mean gap vs random: `count_log` **+0.0245** vs `binary_argmax` +0.1328. Mean CandidateB tie fraction under `count_log`: 0.0000 (vs 0.3668 binary).

## Limitations

- **One dataset (Letter).** Class count is varied *within* Letter, so 'class count' and 'Letter's particular class structure' cannot be separated — a K=5 subset of Letter is not the same as a different 5-class dataset. This bounds the effect on Letter; it does not establish a law across datasets.
- **Class count and task difficulty are confounded** (Comparison D): they cannot be fully separated with these tasks, so any 'grows with K' reading is equally a 'grows as the task gets harder / baseline drops' reading.
- Effects are small; correlations use 25 split-level points per setting and no multiple-comparison correction is applied across settings/rules.
- The CandidateB-vs-random numbers reproduce the Step-13/16 machinery (`all_rules` imported verbatim); the genuinely new content is the **class-count sweep** and the **RedundancyOnly control across K**.
- Classical only; **does not validate the SA-QUBO route** or any quantum implementation. Count memory carries the Step-15 storage cost (~2x at a=10).

*Generated 2026-07-23. Runtime 799.6s. `src/qubo_wizard/` untouched; Letter only; classical only; no quantum-advantage claim.*