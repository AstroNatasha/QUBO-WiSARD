# Class count vs difficulty, disentangled: a difficulty-matched sweep (Step 20)

## Question

Steps 18-19 showed CandidateB's advantage grows with class count, but **class count and task difficulty are confounded** (more classes -> harder task -> lower random accuracy). This step asks the decisive question: **at approximately matched random-mapping accuracy, does CandidateB still become more useful as class count increases?** If yes, class count has an effect independent of difficulty; if the trend collapses, difficulty was doing the work.

See Step 18 (`candidateB_class_count_sweep_report.md`) and Step 19 (`candidateB_cross_dataset_class_sweep_report.md`).

**Scope.** A **classical** diagnostic about *when* the CandidateB assignment objective is useful. It does **not** validate the SA-QUBO solver or a quantum implementation. No quantum-advantage, hardware, general-superiority, or large-gain claim.

## Method — difficulty matching by training-sample capping

- **Letter Recognition only** (feature semantics fixed); K in **[5, 10, 15, 20, 26]**, alphabetically first K classes; `count_log`, T5_a10; 100 random mappings, CandidateB-LS, RedundancyOnly-LS per split; splits [0..4].
- **Difficulty target = 0.71.** Chosen from a **train-only** calibration: on Letter a few-class task stays easy even with little data, so the per-K attainable random-mean ranges barely overlap (K=5 floor ~0.70 at 15/class; K=26 ceiling ~0.72 at ~400/class). 0.71 is the one common value. The brief's caps {50,100,200,400,all} cannot reach it for K in {5,10} (K=5 is ~0.79 even at 50/class), so the candidate caps were extended downward to **[15, 25, 50, 100, 150, 250, 400, 'all']** — the minimal change that makes a common target attainable for all five K.
- **Selection is train/validation only.** For each K and split: split the outer train into inner-train/inner-val; for each cap, class-balanced subsample of inner-train, fit encoder on it, evaluate 20 random mappings on inner-val; pick the cap whose val random mean is closest to the target. **Test labels are never used to choose the target or the cap.**
- Then rebuild the subset from the **full outer train** at the selected cap; fit encoder, CandidateB and redundancy on that subset only; evaluate on the **untouched outer test**.
- all mappings feasible: **True**.

## Was difficulty actually matched across K?

| K | selected caps (per split) | samples/class | n train | achieved random mean | dev from target | majority |
|--:|---|--:|--:|--:|--:|--:|
| 5 | 15|15|15|15|15 | 15 | 75 | 0.7316 | +0.0216 | 0.2039 |
| 10 | 25|50|25|25|25 | 30 | 300 | 0.6979 | -0.0121 | 0.1030 |
| 15 | 50|50|50|50|50 | 50 | 750 | 0.7064 | -0.0036 | 0.0687 |
| 20 | 150|100|100|150|150 | 130 | 2600 | 0.7077 | -0.0024 | 0.0513 |
| 26 | 250|all|400|400|all | 430 | 11460 | 0.7106 | +0.0006 | 0.0399 |

- **Across-K spread of achieved random mean: 0.0337** (target 0.71; mean |dev| 0.0120). corr(K, achieved random mean) = **-0.2590** (was ~-0.96 unmatched in Step 18).
- Difficulty is **approximately matched** across K: the strong Step-18 K/difficulty coupling is largely removed, so a residual K-trend in the CandidateB advantage can no longer be attributed to difficulty alone.

## A. CandidateB vs Random, under matched difficulty (`count_log`)

| K | random mean | random best | CandidateB | gap vs mean | gap vs best | pct-rank | beats mean | beats best |
|--:|--:|--:|--:|--:|--:|--:|:--:|:--:|
| 5 | 0.7316 | 0.7851 | 0.7381 | **+0.0065** | -0.0470 | 60.8 | 4/5 | 0/5 |
| 10 | 0.6979 | 0.7277 | 0.6913 | **-0.0066** | -0.0364 | 33.2 | 1/5 | 0/5 |
| 15 | 0.7064 | 0.7312 | 0.7145 | **+0.0081** | -0.0167 | 68.2 | 3/5 | 0/5 |
| 20 | 0.7077 | 0.7249 | 0.7144 | **+0.0067** | -0.0105 | 79.8 | 5/5 | 0/5 |
| 26 | 0.7106 | 0.7281 | 0.7422 | **+0.0316** | +0.0141 | 100.0 | 5/5 | 5/5 |

## B. CandidateB vs RedundancyOnly control, under matched difficulty (`count_log`)

| K | CandidateB | RedundancyOnly | CandidateB - control | control gap | CandidateB wins |
|--:|--:|--:|--:|--:|:--:|
| 5 | 0.7381 | 0.7242 | **+0.0139** | -0.0074 | 4/5 |
| 10 | 0.6913 | 0.6909 | **+0.0004** | -0.0070 | 3/5 |
| 15 | 0.7145 | 0.6982 | **+0.0164** | -0.0083 | 5/5 |
| 20 | 0.7144 | 0.7046 | **+0.0098** | -0.0030 | 4/5 |
| 26 | 0.7422 | 0.7073 | **+0.0349** | -0.0033 | 5/5 |

## C. Does the class-count trend survive difficulty matching?

Split-level fits (5 K x 5 splits = 25 points). **The key comparison is the matched slope here vs the unmatched Step-18 slope.**

| quantity vs K | Step 18 (unmatched) slope /r | Step 20 (matched) slope /r | Step 20 **drop K=26** slope /r |
|---|--:|--:|--:|
| CandidateB gap vs random | +0.001541 / +0.88 | +0.001255 / +0.5375 | +0.000310 / +0.1211 |
| class-aware margin (CandidateB - control) | +0.001407 / +0.74 | +0.001022 / +0.3606 | +0.000074 / +0.0208 |

**The per-K gaps are the real story** (Section A): the CandidateB gap is **flat and small for K=5,10,15,20** (means +0.007, -0.007, +0.008, +0.007) and **jumps only at K=26** (+0.032). The apparent surviving linear slope is an artifact of that single extreme: **dropping K=26 collapses the gap slope to +0.000310 (r +0.1211)** and the margin slope to +0.000074 (r +0.0208). So the *monotone* trend of Steps 18-19 does **not** survive matching except at the many-class extreme.

- Residual difficulty check: under matching, corr(K, achieved random) = **-0.2590** and corr(achieved random, CandidateB gap) = **+0.1334** — leftover difficulty is weak and does not explain the K=26 gain, so that residual is not just re-tracking difficulty either.

## Interpretation (cautious)

- **The class-aware benefit itself SURVIVES matching.** Overall mean gap vs random **+0.0093** (18/25 splits, p=0.022), and — more to the point — the class-aware margin over the class-blind control is **+0.0151** (21/25 splits, p=0.00046). So at matched difficulty CandidateB still beats both random and the class-blind objective: the benefit is **not** merely a difficulty artifact.

- **But the class-count TREND was mostly explained by difficulty.** This is the headline. Once difficulty is equalized, the gap is **flat and small for K=5-20** and rises only at the extreme **K=26** (Section A). The linear slope (+0.001255, r +0.5375, nominally ~81% of Step 18) is an **artifact of that one point**: dropping K=26 collapses it to +0.000310 (r +0.1211), and the margin slope likewise to +0.000074 (r +0.0208). So the smooth monotone rise of Steps 18-19 was **largely a task-difficulty effect**, not class count as such.

- **A residual many-class effect remains at K=26.** Even at matched difficulty, the 26-class task keeps a clearly larger gain (gap +0.032, margin +0.035) than the 5-20-class tasks. So richness at the **extreme** does add something difficulty alone does not — but it is a step at the end, not a smooth scaling law, and it rests on a single K value on a single dataset.

- **Net reading:** *both* effects are present but they are not equal partners. Task **difficulty** accounts for most of the Steps 18-19 scaling (the trend flattens once it is removed); **class count** contributes a smaller, residual effect visible only at the many-class extreme. The class-aware advantage over a class-blind objective is real at matched difficulty but roughly **level** across K=5-20.

- **What this does NOT show.** No quantum advantage; no hardware feasibility; no general WiSARD superiority; no large accuracy improvement. A single dataset matched by data starvation is a diagnostic, not a law.

- **Explicit scope.** This is a **classical diagnostic about when the CandidateB assignment objective is useful. It does not validate the SA-QUBO solver or a quantum implementation.**

## Final recommendation — freeze experiments?

**Yes — freeze the classical experiments here.** This was the last targeted diagnostic, and the Steps 16-20 picture is now coherent and bounded:

- The assignment result is a small class-aware gain (real at matched difficulty: margin +0.0151, p=0.00046) whose growth with class count is **mostly a task-difficulty effect** — the trend flattens once difficulty is matched, leaving only a residual bump at the 26-class extreme; the **inference rule still matters ~5x more** than the assignment objective (Steps 13-16).
- Further classical sweeps would refine a ~0.01-0.04 effect with diminishing returns. The open questions left are **not** empirical-tuning questions but the QC-ambition decision (Steps 6, 11, 14) — annealer-solving the assignment QUBO (inference-agnostic; blocked on a constrained formulation, not SA tuning) vs representing the WiSARD on reversible/qRAM hardware (where the Step-15 count overhead and the binary tie-artifact are the real obstacles).
- Recommended: **write up the bounded classical result** (Step-16 Option 1) leading with the inference-protocol finding, and take the QC-ambition decision to the authors rather than running more sweeps.

## Limitations

- **Matching is by data starvation.** To equalise difficulty on Letter, low-K tasks are trained on very few samples (K=5 at ~15/class = ~75 samples) while high-K tasks keep most of theirs. So 'matched difficulty' cells differ enormously in **training set size** and in **CandidateB score-estimation noise** — a new confound traded for the old one. The result is a *diagnostic*, not proof.
- Only Letter, one setting (T5_a10), 5 splits, one optimizer. The attainable-range overlap was narrow (~0.70-0.72), so the target band is thin and the caps had to be extended below the brief's suggestion (documented).
- Effects are small; 25 split-level points; no multiple-comparison correction.
- Classical only; **does not validate the SA-QUBO route** or any quantum implementation. Count memory carries the Step-15 storage cost (~2x at a=10).

*Generated 2026-07-23. Runtime 345.4s. `src/qubo_wizard/` untouched; Letter only; classical only; no quantum-advantage claim.*