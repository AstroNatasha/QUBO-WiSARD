# Is the class-count trend Letter-specific? A cross-dataset test (Step 19)

## Question

**Step 18** found that on **Letter Recognition** CandidateB's advantage over Random and over the class-blind RedundancyOnly control grew monotonically as class count rose 5->26 (`count_log`; gap-vs-random slope +0.0015/class, r=+0.88). But on Letter **class count and task difficulty are confounded** (corr(K, random-mean) = -0.96), so 'grows with class count' could equally be 'grows as the task gets harder.' This step asks: **does the trend appear in other multiclass datasets, and can looking across datasets — which differ in difficulty at the same K — separate the two?**

See Step 16 (`candidateB_countlog_rebase_report.md`) and Step 18 (`candidateB_class_count_sweep_report.md`).

**Scope.** A **classical** diagnostic about *when* the CandidateB assignment objective is useful. It does **not** validate the SA-QUBO solver or a quantum implementation. No quantum-advantage, hardware-feasibility, general-WiSARD-superiority, large-gain, or final-method claim.

## Setup

- datasets (all from Steps 7-16, local; **no MNIST/EMNIST**): LetterRecognition K[5, 10, 15, 20, 26], PenDigits K[3, 5, 10], USPS K[3, 5, 10], OptDigits K[3, 5, 10], Satimage K[3, 6]
- class subsets: **first K classes** (deterministic). USPS/OptDigits capped to 16 top-variance features (train-only, as in Steps 10-16); Satimage keeps all 36.
- inference: **`count_log` PRIMARY**; `binary_argmax` computed **reference only**.
- setting: **T5_a10** (one compact setting); splits [0, 1, 2, 3, 4]; **100 random mappings** per split.
- strategies: **CandidateB_LS** (class-aware) and **RedundancyOnly_LS** (class-blind control); feasible-space local search (no SA-QUBO).
- encoder, Candidate B scores, redundancy matrix and count memory all fit **train-only**; test labels used for evaluation only.
- all mappings feasible: **True**.

## Task profile (`count_log`)

| dataset | K | R | features | n test | majority baseline | random mean | difficulty (1-rand) | balance |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| LetterRecognition | 5 | 8 | 16 | 966 | 0.2081 | 0.9043 | 0.0957 | 0.91 |
| LetterRecognition | 10 | 8 | 16 | 1912 | 0.1051 | 0.8147 | 0.1853 | 0.91 |
| LetterRecognition | 15 | 8 | 16 | 2869 | 0.0701 | 0.7847 | 0.2153 | 0.91 |
| LetterRecognition | 20 | 8 | 16 | 3841 | 0.0523 | 0.7421 | 0.2579 | 0.91 |
| LetterRecognition | 26 | 8 | 16 | 5000 | 0.0406 | 0.7135 | 0.2866 | 0.90 |
| PenDigits | 3 | 8 | 16 | 858 | 0.3333 | 0.9262 | 0.0738 | 1.00 |
| PenDigits | 5 | 8 | 16 | 1408 | 0.2031 | 0.9425 | 0.0575 | 0.92 |
| PenDigits | 10 | 8 | 16 | 2748 | 0.1041 | 0.9403 | 0.0597 | 0.92 |
| USPS | 3 | 8 | 16 | 911 | 0.4270 | 0.9815 | 0.0185 | 0.53 |
| USPS | 5 | 8 | 16 | 1349 | 0.2879 | 0.9137 | 0.0863 | 0.53 |
| USPS | 10 | 8 | 16 | 2325 | 0.1673 | 0.6959 | 0.3041 | 0.46 |
| OptDigits | 3 | 8 | 16 | 421 | 0.3397 | 0.9940 | 0.0060 | 0.97 |
| OptDigits | 5 | 8 | 16 | 706 | 0.2026 | 0.9763 | 0.0237 | 0.97 |
| OptDigits | 10 | 8 | 16 | 1405 | 0.1018 | 0.9245 | 0.0755 | 0.97 |
| Satimage | 3 | 18 | 36 | 898 | 0.4265 | 0.9756 | 0.0244 | 0.46 |
| Satimage | 6 | 18 | 36 | 1608 | 0.2382 | 0.8367 | 0.1633 | 0.41 |

## A. CandidateB vs Random (`count_log`)

| dataset | K | random mean | random best | CandidateB | gap vs mean | gap vs best | pct-rank | beats mean | beats best |
|---|--:|--:|--:|--:|--:|--:|--:|:--:|:--:|
| LetterRecognition | 5 | 0.9043 | 0.9275 | 0.9139 | **+0.0096** | -0.0137 | 78.8 | 5/5 | 0/5 |
| LetterRecognition | 10 | 0.8147 | 0.8367 | 0.8306 | **+0.0159** | -0.0061 | 91.6 | 5/5 | 1/5 |
| LetterRecognition | 15 | 0.7847 | 0.8024 | 0.8067 | **+0.0220** | +0.0043 | 98.4 | 5/5 | 3/5 |
| LetterRecognition | 20 | 0.7421 | 0.7597 | 0.7770 | **+0.0350** | +0.0173 | 100.0 | 5/5 | 5/5 |
| LetterRecognition | 26 | 0.7135 | 0.7315 | 0.7537 | **+0.0403** | +0.0222 | 100.0 | 5/5 | 5/5 |
| PenDigits | 3 | 0.9262 | 0.9441 | 0.9235 | **-0.0027** | -0.0205 | 37.6 | 2/5 | 0/5 |
| PenDigits | 5 | 0.9425 | 0.9557 | 0.9415 | **-0.0011** | -0.0142 | 41.2 | 2/5 | 0/5 |
| PenDigits | 10 | 0.9403 | 0.9502 | 0.9426 | **+0.0023** | -0.0076 | 65.0 | 3/5 | 0/5 |
| USPS | 3 | 0.9815 | 0.9873 | 0.9820 | **+0.0005** | -0.0053 | 48.0 | 3/5 | 0/5 |
| USPS | 5 | 0.9137 | 0.9260 | 0.9191 | **+0.0054** | -0.0070 | 85.2 | 5/5 | 0/5 |
| USPS | 10 | 0.6959 | 0.7104 | 0.7067 | **+0.0109** | -0.0036 | 85.6 | 4/5 | 1/5 |
| OptDigits | 3 | 0.9940 | 0.9995 | 0.9957 | **+0.0017** | -0.0038 | 58.4 | 4/5 | 0/5 |
| OptDigits | 5 | 0.9763 | 0.9856 | 0.9790 | **+0.0028** | -0.0065 | 66.4 | 5/5 | 0/5 |
| OptDigits | 10 | 0.9245 | 0.9369 | 0.9369 | **+0.0124** | +0.0000 | 97.2 | 5/5 | 2/5 |
| Satimage | 3 | 0.9756 | 0.9833 | 0.9762 | **+0.0006** | -0.0071 | 50.4 | 3/5 | 0/5 |
| Satimage | 6 | 0.8367 | 0.8457 | 0.8478 | **+0.0111** | +0.0021 | 99.6 | 5/5 | 4/5 |

## B. CandidateB vs RedundancyOnly control (`count_log`)

| dataset | K | CandidateB | RedundancyOnly | CandidateB - control | control gap | CandidateB wins |
|---|--:|--:|--:|--:|--:|:--:|
| LetterRecognition | 5 | 0.9139 | 0.8971 | **+0.0168** | -0.0072 | 4/5 |
| LetterRecognition | 10 | 0.8306 | 0.8152 | **+0.0155** | +0.0004 | 5/5 |
| LetterRecognition | 15 | 0.8067 | 0.7792 | **+0.0275** | -0.0054 | 5/5 |
| LetterRecognition | 20 | 0.7770 | 0.7430 | **+0.0340** | +0.0009 | 5/5 |
| LetterRecognition | 26 | 0.7537 | 0.7098 | **+0.0440** | -0.0037 | 5/5 |
| PenDigits | 3 | 0.9235 | 0.9184 | **+0.0051** | -0.0078 | 4/5 |
| PenDigits | 5 | 0.9415 | 0.9416 | **-0.0001** | -0.0009 | 3/5 |
| PenDigits | 10 | 0.9426 | 0.9422 | **+0.0004** | +0.0020 | 2/5 |
| USPS | 3 | 0.9820 | 0.9838 | **-0.0018** | +0.0023 | 0/5 |
| USPS | 5 | 0.9191 | 0.9176 | **+0.0015** | +0.0039 | 3/5 |
| USPS | 10 | 0.7067 | 0.7000 | **+0.0067** | +0.0042 | 5/5 |
| OptDigits | 3 | 0.9957 | 0.9967 | **-0.0009** | +0.0027 | 0/5 |
| OptDigits | 5 | 0.9790 | 0.9770 | **+0.0020** | +0.0008 | 4/5 |
| OptDigits | 10 | 0.9369 | 0.9320 | **+0.0050** | +0.0074 | 3/5 |
| Satimage | 3 | 0.9762 | 0.9795 | **-0.0033** | +0.0039 | 0/5 |
| Satimage | 6 | 0.8478 | 0.8432 | **+0.0046** | +0.0065 | 4/5 |

## C. Class-count trend within each dataset (`count_log`)

Split-level fits (K x 5 splits per dataset). Datasets with only one K are omitted.

| dataset | K values | gap-vs-random slope/K | r | class-aware margin slope/K | r | control slope/K |
|---|---|--:|--:|--:|--:|--:|
| LetterRecognition | [5, 10, 15, 20, 26] | +0.001541 | +0.8840 | +0.001407 | +0.7407 | +0.000135 |
| PenDigits | [3, 5, 10] | +0.000703 | +0.4532 | -0.000531 | -0.3146 | +0.001233 |
| USPS | [3, 5, 10] | +0.001411 | +0.7182 | +0.001178 | +0.7841 | +0.000234 |
| OptDigits | [3, 5, 10] | +0.001606 | +0.8139 | +0.000800 | +0.4673 | +0.000805 |
| Satimage | [3, 6] | +0.003506 | +0.9267 | +0.002647 | +0.7319 | +0.000859 |

## Across datasets: class count vs difficulty (`count_log`)

Pooling all 16 (dataset, K) cells, the CandidateB **gap vs random** correlates with class count K at r=**+0.9474** and with task difficulty (1-random_mean) at r=**+0.8179**. The class-aware **margin** correlates with K at r=**+0.9066** and with difficulty at r=**+0.7761**.

**The confound-breaker — fixed K=10 across four datasets of differing difficulty.** Holding class count constant, does the gain track difficulty?

| dataset (K=10) | difficulty (1-rand) | CandidateB gap | class-aware margin |
|---|--:|--:|--:|
| PenDigits | 0.0597 | +0.0023 | +0.0004 |
| OptDigits | 0.0755 | +0.0124 | +0.0050 |
| LetterRecognition | 0.1853 | +0.0159 | +0.0155 |
| USPS | 0.3041 | +0.0109 | +0.0067 |

At fixed K=10, CandidateB gap vs difficulty across datasets: r=**+0.4334**; class-aware margin vs difficulty: r=**+0.4677**.

## Interpretation (cautious)

- **Within-dataset trends.** A positive class-count trend (Pearson r>0.3, positive slope) in the **gap vs random** appears in **5/5** datasets: ['LetterRecognition', 'OptDigits', 'PenDigits', 'Satimage', 'USPS']. In the **class-aware margin** (over the class-blind control) in **4/5**: ['LetterRecognition', 'OptDigits', 'Satimage', 'USPS'] — the lone exception is ['PenDigits'], whose margin does not rise with K. All datasets here span >=2 K, so each contributes a within-dataset slope.

- **The Letter trend is NOT unique to Letter.** At least one other multiclass dataset shows the same direction — CandidateB's advantage rising with class count — so the Step-18 result is a **regime effect, not a Letter artifact**, under the (still important) caveat below.

- **Class count vs difficulty (Comparison D).** Pooled across all cells, the CandidateB gain correlates with class count K at r=+0.9474 and with task difficulty (1-random_mean) at r=+0.8179. 
  At **fixed K=10** across four datasets (which decouples the two), the gain correlates with difficulty at r=+0.4334 — the single cleanest test here, since class count is held constant. 
  With class count held fixed the difficulty association is only **modest and noisy** (4 datasets), and it is not monotone — Letter's K=10 subset (difficulty 0.19) gains more than USPS's harder K=10 (difficulty 0.30). So at fixed K, difficulty does **not** cleanly drive the gain either; class count, difficulty and dataset structure remain entangled and cannot be fully separated on these five datasets.
  Pooled, the nominally stronger single correlate of the gain is **class count**, but the two are correlated so this is indicative only.

- **The class-aware component is real overall.** Pooled over every cell, CandidateB beats the class-blind control by mean **+0.0098** (better in 52/80 splits, sign-test p=0.0048), so the advantage over a class-blind objective is not an artifact of any one dataset — the open question is only *what governs its size*.

- **Strongest regime:** LetterRecognition K=26 (gap +0.0403, difficulty 0.287). **Weakest:** PenDigits K=3 (gap -0.0027, difficulty 0.074). The strongest cells are the harder, many-class ones; the weakest are the easy, few-class ones — consistent with a difficulty/richness reading.

- **What this does NOT show.** No quantum advantage; no hardware feasibility; no general WiSARD superiority; no large accuracy improvement (gaps ~0.00-0.05); no final method.

- **Explicit scope.** This is a **classical diagnostic about when the CandidateB assignment objective is useful. It does not validate the SA-QUBO solver or a quantum implementation.**

## Next recommended step

- The trend replicates and difficulty does not obviously dominate at fixed K: a worthwhile refinement is a **difficulty-matched** comparison (datasets/subsets chosen to hold random-mean roughly constant while varying K) to firm up 'class count' as the driver.
- Either way: **do not** scale the QUBO/QC pipeline on this evidence (Step 6: SA is not competitive with local search on this objective; Step 11: an a-tuple-aware objective is unmotivated).

## Reference only — `binary_argmax`

Reported for completeness; **not** a claim basis (Steps 12-16). Mean CandidateB tie fraction: `count_log` 0.0000 vs `binary_argmax` 0.2937.

## Limitations

- Class count is still varied *within* each dataset, so per-dataset trends mix 'class count' with that dataset's structure. The **across-dataset** and **fixed-K=10** views are what separate class count from difficulty, and they rest on a handful of datasets.
- Only three datasets reach K=10 with the digit structure plus Letter; the fixed-K correlation uses 4 points and is indicative, not conclusive.
- One compact setting (T5_a10), 5 splits, one optimizer (local search). Effects are small; no multiple-comparison correction across datasets.
- The CandidateB/random machinery is imported verbatim from Steps 13/16; the new content is the cross-dataset class-count sweep and the RedundancyOnly control.
- Classical only; **does not validate the SA-QUBO route** or any quantum implementation. Count memory carries the Step-15 storage cost (~2x at a=10).

*Generated 2026-07-23. Runtime 823.8s. `src/qubo_wizard/` untouched; no MNIST/EMNIST; classical only; no quantum-advantage claim.*