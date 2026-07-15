# Candidate B Assignment — Local-Search Benchmark (Step 7)

**Why local search, after Step 6.** Step 6 showed that simulated annealing on the penalized assignment QUBO is *not competitive* with feasible-space local search for the Candidate B objective (SA plateaued ~3 points below local search on the objective, and neither penalty nor budget tuning closed the gap). **Step 7 therefore evaluates the assignment OBJECTIVE with the optimizer that works — feasible-space local search — and does NOT validate the SA-QUBO solver.** A competitive QUBO route would need a better constrained or hardware-compatible formulation later. No quantum-advantage, hardware, general-superiority, or journal-final claim is made.

## Setup

- datasets used: **PenDigits, LetterRecognition, Satimage**
- split seeds: [0, 1, 2, 3, 4]; random mappings per split: **100**
- classifier: minimal binary-response WiSARD (no count, no bleaching), one mapping shared across class discriminators
- encoder + Candidate B + redundancy fit on **train only** (score estimation on a capped train subsample of 4000; WiSARD trains on the full train set); accuracy on the test set only
- 16-feature settings: A (T=5, a=5, R=16), B (T=5, a=10, R=8), C (T=10, a=10, R=16). Satimage (36 feat): reduced setting S (T=5, a=10, d_eff=180, R=18).
- objective: Candidate B **ClassRewardOnly** (primary) via local search; ClassRewardMinusRedundancy (gamma=1) reported as secondary.

## Aggregate per dataset / setting (ClassRewardOnly)

| Dataset | setting | T | a | R | LS acc mean±std | rand acc mean | gap vs rand mean | beat mean | beat best | avg pct-rank | avg cB impr |
|---|:--:|--:|--:|--:|--:|--:|--:|:--:|:--:|--:|--:|
| LetterRecognition | A | 5 | 5 | 16 | 0.3259±0.0181 | 0.2381 | +0.0878 | 5/5 | 5/5 | 100.0 | +2.114 |
| LetterRecognition | B | 5 | 10 | 8 | 0.5297±0.0075 | 0.3758 | +0.1539 | 5/5 | 5/5 | 100.0 | +3.289 |
| LetterRecognition | C | 10 | 10 | 16 | 0.6814±0.0131 | 0.5057 | +0.1757 | 5/5 | 5/5 | 100.0 | +6.330 |
| PenDigits | A | 5 | 5 | 16 | 0.7341±0.0169 | 0.6884 | +0.0456 | 5/5 | 1/5 | 90.6 | +4.985 |
| PenDigits | B | 5 | 10 | 8 | 0.8929±0.0184 | 0.8628 | +0.0301 | 5/5 | 2/5 | 86.8 | +6.474 |
| PenDigits | C | 10 | 10 | 16 | 0.9259±0.0161 | 0.9180 | +0.0079 | 2/5 | 1/5 | 60.2 | +12.216 |
| Satimage | S | 5 | 10 | 18 | 0.6627±0.0202 | 0.6645 | -0.0018 | 2/5 | 0/5 | 49.4 | +12.224 |

(Secondary variant ClassMinusRedg1 is in the summary/details CSVs.)

## Across all dataset/settings (ClassRewardOnly)

- total evaluated splits: **35** (= datasets x settings x 5 seeds)
- beat random mean: **29/35** (83%)
- beat random best: **19/35** (54%)
- avoid the random lower tail (> 25th percentile): **32/35** (91%)
- mean percentile-rank within random: **83.9**
- mean Candidate B improvement vs random mean: **+6.805** (objective consistently improved over random)
- **within-split** correlation accuracy vs Candidate B score (mean over 35 splits, each computed across that split's 100 random + 2 LS mappings — pooling-free): **+0.359** (positive in 34/35 splits)
- **within-split** correlation accuracy vs redundancy (mean over splits): **-0.101**
- These correlations are computed *within* each split, so they are free of the cross-dataset pooling confound flagged in Step 5.

## Which settings were strongest?

- LetterRecognition setting A (a=5, R=16): avg pct-rank 100.0, beat mean 5/5, beat best 5/5.
- LetterRecognition setting B (a=10, R=8): avg pct-rank 100.0, beat mean 5/5, beat best 5/5.
- LetterRecognition setting C (a=10, R=16): avg pct-rank 100.0, beat mean 5/5, beat best 5/5.
- PenDigits setting A (a=5, R=16): avg pct-rank 90.6, beat mean 5/5, beat best 1/5.

## Where Candidate B does NOT help

The misses are **not spread evenly** — 6 of the 6 splits that fail to beat the random mean fall in 2 cell(s):
- **PenDigits setting C** (a=10, R=16): gap vs random mean +0.0079, avg pct-rank 60.2, beat mean 2/5, beat best 1/5, random baseline 0.9180 — **no reliable advantage over random**.
- **Satimage setting S** (a=10, R=18): gap vs random mean -0.0018, avg pct-rank 49.4, beat mean 2/5, beat best 0/5, random baseline 0.6645 — **no reliable advantage over random**.

**Objective/accuracy decoupling.** These weak cells have among the *largest* Candidate B improvements over random (PenDigits C: +12.2, Satimage S: +12.2), i.e. local search optimizes the objective *successfully* there and accuracy still does not follow. Optimizing Candidate B harder is therefore **not** sufficient for accuracy; the objective is a useful proxy only in some regimes.

- Part of this is **headroom**: PenDigits C has a random baseline already above 0.90, leaving little for the mapping to gain.
- Headroom does **not** explain Satimage S (random 0.66), where the baseline is far from ceiling yet Candidate B still adds nothing. We do not have a validated explanation for this cell and do not speculate beyond noting it differs in feature count / R from the others.

## Interpretation (cautious)

- The result is **setting-dependent, not general**: Candidate B gives a clear advantage in 5/7 dataset-settings and **none** in 2/7. The aggregate figures below should be read with that split in mind, not as a uniform effect.
- Candidate B local search **beats the random mean in most splits** (29/35) and lands high in the random distribution (mean percentile-rank 84); it **reliably avoids poor random mappings** (32/35 above the random 25th percentile).
- It also beats the random **best** in a non-trivial fraction (19/35), suggesting the objective sometimes finds genuinely strong mappings.
- Strongest evidence: **LetterRecognition setting A**, **LetterRecognition setting B**, **LetterRecognition setting C** — beats the random **best** in 5/5 splits at percentile-rank 100, with large gaps vs the random mean. This is stronger than Steps 4-5, where Candidate B beat the random mean but never the random best; it is also the dataset with the weakest random baselines, so the mapping has the most to fix.
- The Candidate B objective is consistently improved over random (positive mean cB improvement), confirming local search optimizes it; whether that translates to accuracy depends on the setting (see the table).

## Limitations

- Local search only (Step 6: SA-QUBO not competitive); this does not validate the QUBO/SA route. A constrained/hardware-compatible optimizer is future work.
- Pairwise MI ignores higher-order a-tuple interactions; it is a proxy for, not a measure of, accuracy. Score estimation uses a train subsample.
- A few small tabular settings and datasets; classical only; no quantum hardware.

## Next recommended step

Candidate B (via local search) is a usable *above-average* structural-selection heuristic, and on the weak-baseline regime it beats even the random best — but it is not uniform, and the decoupling above is the most informative finding: the objective can be optimized well while accuracy does not follow. The highest-value next step is therefore to **characterize when the proxy tracks accuracy** (e.g. does the advantage vanish as the random baseline approaches ceiling, or is it feature-count / R dependent?), using the existing cells plus a couple of targeted settings — rather than widening to more datasets or re-attempting the QUBO/annealing route. An a-tuple-aware or accuracy-guided objective is the natural follow-up if the pairwise proxy proves regime-limited. A better-constrained (or hardware-compatible) optimizer remains a separate, later question. Keep instances small enough for exact verification.

*Generated 2026-07-14. Total runtime 397.2s. Objective benchmark via local search; classical only; `src/qubo_wizard/` untouched; no quantum-advantage or journal-final claim.*