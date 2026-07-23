# Bit-to-RAM Assignment QUBO — toy prototype

A **new** QUBO formulation for WiSARD, distinct from the post-training RAM-selection
method in the main paper. Here the binary variables are *assignments of encoded input
bits to RAM nodes*, decided **before** training:

> `x_{i,r} = 1` iff input bit `i` is assigned to RAM `r`.

A valid assignment is a partition of the `d_eff` encoded bits into `R` groups of exactly
`address_size` (`a`) bits, so each RAM reads a distinct `a`-tuple.

**Current method vs. this branch**

| | Current (main paper) | This branch |
|---|---|---|
| When | after training | before training (structure learning) |
| Variables | `w_r` (keep/remove RAM) | `x_{i,r}` (bit → RAM) |
| Goal | compress a trained model | design a better bit grouping |

This first pass is a **structural sanity check only**: it poses and solves the assignment
problem as a QUBO on a tiny synthetic instance. **No WiSARD is trained, no real dataset is
used, `src/qubo_wizard/` is untouched, and no accuracy claim is made.**

## Objective

Minimize within-RAM redundancy (correlated bits should not share a RAM), subject to the
two assignment constraints:

```
E(x) =  sum_r sum_{i<k} C[i,k] x_{i,r} x_{k,r}          # within-RAM redundancy
      + lambda_bit * sum_i ( sum_r x_{i,r} - 1 )^2       # each bit assigned exactly once
      + lambda_ram * sum_r ( sum_i x_{i,r} - a )^2       # each RAM receives exactly a bits
```

No relevance (linear reward) term is included: under the full-use constraint each bit is
used exactly once, so a linear relevance reward is constant and cannot change the argmin.

## Files

- `assignment_qubo.py` — `variable_index(i, r, R)` and
  `build_assignment_qubo(C, d_eff, R, a, lambda_bit, lambda_ram)` returning a QUBO dict.
- `solve_assignment.py` — feasible-assignment generator, `decode_solution`,
  `check_constraints`, `assignment_energy`, `within_ram_redundancy`, a simulated-annealing
  solver via `dwave-neal` (`solve_sa`), and a feasible-space local-search fallback
  (`solve_local_search`).
- `run_toy_assignment.py` — end-to-end toy driver (d_eff=20, a=5, R=4); builds and solves
  the QUBO, compares against 100 random feasible assignments, and writes the report.
- `results/toy_assignment_report.md` — generated report.

### Step 2 — real redundancy matrix (tabular data)

- `real_redundancy.py` — a train-fit **uniform** thermometer encoder and a bit
  redundancy matrix `C[i,k] = |Pearson corr|` (symmetric, zero diagonal, constant bits
  handled by zeroing their correlations).
- `run_real_redundancy_assignment.py` — estimates `C` from encoded **PenDigits** bits
  (sklearn `digits` substitute if PenDigits is unavailable) and runs the assignment QUBO
  in two settings: FULL (`d_eff=80, a=5, R=16`, 1280 vars) and REDUCED
  (`40 bits, a=5, R=8`, 320 vars). Compares SA, feasible-space local search, and random
  feasible baselines.
- `results/real_redundancy_matrix.npy`, `results/real_assignment_groups.json`,
  `results/real_assignment_summary.csv`, `results/real_redundancy_assignment_report.md`
  — generated outputs.

**Step 2 is still a structural test only** (within-RAM redundancy vs. random), not a
WiSARD classification experiment; no accuracy claim is made.

### Step 3 — first classifier sanity check

- `wisard_assignment_eval.py` — a minimal **binary-response** WiSARD (one discriminator
  per class; no count response, no bleaching) that takes an explicit `[R, a]` bit-to-RAM
  mapping, plus `assign_to_mapping`, `mapping_col_counts_ok`, and a deterministic
  `greedy_redundancy_mapping` baseline.
- `run_assignment_classifier_eval.py` — trains/evaluates the WiSARD on **PenDigits**
  (uniform T=5, d_eff=80, a=5, R=16) under four mappings — 20 random, SA-QUBO,
  local-search, greedy — all sharing the same split/encoding/R/a/inference rule, and
  compares test accuracy and within-RAM redundancy.
- `results/assignment_classifier_eval_report.md`,
  `results/assignment_classifier_eval_summary.csv`,
  `results/assignment_classifier_eval_details.csv`,
  `results/assignment_classifier_mappings.json` — generated outputs.

**Step 3 finding (this setting only):** the optimizer reduces within-RAM redundancy, but
the QUBO mapping does **not** improve test accuracy over the random-mapping distribution,
and lower redundancy shows no clear relationship with accuracy. First sanity check only;
no general-improvement or quantum claim.

### Step 4 — class-aware objectives

- `class_aware_scores.py` — two supervised pairwise bit scores: **Candidate A**
  (same-class co-activation discriminability) and **Candidate B** (label-separation
  mutual information of the 2-bit pattern `2*x_i + x_k`).
- `run_class_aware_assignment_eval.py` — same PenDigits setup as Step 3; compares
  objective variants **RedundancyOnly**, **ClassRewardOnly[S]**, and
  **ClassRewardMinusRedundancy[S]** (`C_pair = redundancy - gamma*S`, `gamma ∈ {0.5,1,2}`)
  for both class scores, via SA-QUBO and local search, plus a greedy class-aware baseline,
  against 20 random mappings. Reuses the existing QUBO/solver/WiSARD modules by passing
  `C_pair` (no edits needed to them). SA uses penalty escalation (start `lambda=10`) so all
  mappings are feasible.
- `results/class_aware_assignment_eval_report.md`,
  `results/class_aware_assignment_eval_summary.csv`,
  `results/class_aware_assignment_eval_details.csv`,
  `results/class_aware_assignment_mappings.json` — generated outputs.

**Step 4 finding (this setting only):** the label-separation **MI score (Candidate B)**
correlates positively with accuracy (`corr ≈ +0.65`, the expected direction) — better than
raw redundancy and better than Candidate A (which is anti-correlated). Class-aware
mappings exceed the random **mean** accuracy but not the random **best**. Suggestive, not
decisive; no general-improvement or quantum claim.

### Step 5 — robustness of the Candidate B objective

- `run_class_aware_robustness.py` — re-tests the Step-4 Candidate B (MI) objective across
  **5 stratified train/test splits** (seeds 0–4) and two same-size 16-feature datasets
  (**PenDigits** and **Letter Recognition**; Satimage excluded as larger). Per split:
  50 random mappings, RedundancyOnly (SA/LS), CandidateB ClassRewardMinusRedundancy at
  `gamma ∈ {0.5,1,2}` (SA/LS), and CandidateB ClassRewardOnly (SA/LS). Reports per-strategy
  aggregates (mean accuracy, gap vs random mean, splits beating random mean/best, average
  percentile-rank in the random distribution) and correlations.
- `results/class_aware_robustness_report.md`, `results/class_aware_robustness_summary.csv`,
  `results/class_aware_robustness_details.csv`, `results/class_aware_robustness_config.json`
  — generated outputs.

**Step 5 finding:** within each split, Candidate B correlates **positively with accuracy in
10/10 splits** (mean +0.55) and beats the random **mean** in 10/10 splits (upper-percentile
mappings), though usually not the random best; SA-QUBO underperformed local search. (The
*pooled* cross-dataset correlations are confounded by the PenDigits-vs-Letter accuracy gap
and are flagged as such in the report.)

### Step 6 — solver/penalty tuning for the QUBO route

- `run_solver_tuning_candidateB.py` — a **solver diagnostic** (not a final benchmark) that
  sweeps SA penalty weight (`lambda`) and budget (`num_reads`, `num_sweeps`) for the
  CandidateB **ClassRewardOnly** QUBO on PenDigits, splits [0,1], to see whether SA can
  recover mappings competitive with feasible-space local search. Reports feasibility, the
  best SA setting **by Candidate B score** (the fair, objective-based selection) and, marked
  *diagnostic only*, by test accuracy; compares to random mean/best and local search.
- `results/solver_tuning_candidateB_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 6 finding:** all 12 SA settings were feasible (feasibility is not the bottleneck), but
the best SA **by Candidate B score** stayed ~2.5–3 points *below* local search on the
objective in **both** splits, and neither penalty (`lambda ∈ {10..100}`) nor budget
(reads/sweeps) closed the gap. The SA-QUBO route is **not competitive** with local search
here; the gap looks structural (penalized-QUBO landscape), not a tuning issue.

### Step 7 — Candidate B objective benchmark via local search

- `run_candidateB_local_search_benchmark.py` — because Step 6 showed SA-QUBO is not
  competitive, Step 7 evaluates the **assignment objective** with the optimizer that works
  (feasible-space local search) across **3 datasets** (PenDigits, Letter Recognition,
  Satimage), multiple encoding settings — A (T=5, a=5, R=16), B (T=5, a=10, R=8),
  C (T=10, a=10, R=16); Satimage reduced setting S (T=5, a=10, d_eff=180, R=18) — and
  **5 splits** (seeds 0–4), against **100 random mappings** per split. Primary objective
  CandidateB **ClassRewardOnly**; ClassRewardMinusRedundancy (gamma=1) secondary.
  Score estimation uses a capped train subsample (4000); the WiSARD trains on full train.
- `results/candidateB_local_search_benchmark_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 7 finding:** Candidate B beats the random **mean** in **29/35** splits and the random
**best** in **19/35** (mean percentile-rank 84); within-split accuracy-vs-Candidate-B
correlation is **+0.36, positive in 34/35 splits** (pooling-free). The effect is
**setting-dependent, not general**: it is strongest on **Letter** (beats the random *best*
5/5 in all three settings — stronger than Steps 4–5), and gives **no reliable advantage** on
**PenDigits C** (random baseline already 0.918) or **Satimage S**. Notably those two weak
cells have the *largest* objective improvement (+12.2), i.e. **the objective is optimized
well while accuracy does not follow** — Candidate B is a proxy that holds only in some
regimes. Local search only; this does **not** validate the SA-QUBO route; no
quantum/hardware/general-superiority claim.

### Step 8 — regime diagnostics: *when* does Candidate B help?

- `run_candidateB_regime_diagnostics.py` — a controlled `(T, a)` grid to diagnose the Step-7
  anomaly: is Candidate B's advantage driven by (1) baseline ceiling, (2) address size `a`,
  (3) dataset structure, or (4) thermometer `T`? PenDigits/Letter over `T ∈ {3,5,10}` ×
  `a ∈ {5,8,10}`; Satimage over `T ∈ {3,5}` × `a ∈ {5,10}` — **22 cells, 5 splits,
  100 random mappings each (110 evaluated splits)**. CandidateB ClassRewardOnly via local
  search only (no SA-QUBO), same LS budget as Step 7 so cells stay comparable. When `d_eff`
  is not divisible by `a`, bits are a **deterministic top-variance subset** of size `R*a`
  (train-only variance). Cross-cell analysis uses **z-scores against each cell's own random
  distribution**, since raw Candidate B scores are not comparable across cells.
- `results/candidateB_regime_diagnostics_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 8 finding:** overall Candidate B beats random mean **93/110** and random best
**52/110** (avg pct-rank 81.4) — but the diagnosis overturns the framing:

- **Ceiling hypothesis: NOT supported.** The pooled correlation (−0.55) appears to support it
  but **reverses within every dataset** (Letter **+0.90**, PenDigits −0.14, Satimage +0.63) —
  the *same Simpson's-paradox confound as Step 5*. Only the single highest-baseline cell
  (PenDigits T10_a10, random 0.918) behaves ceiling-like; it is not a trend.
- **`T` and `a`: real but secondary, and opposite to the Step-7 guess** — on Letter, *larger*
  `a` (8/10 > 5) and *higher* `T` (+0.090 → +0.153 from T=3 to T=10) are better.
- **Dataset structure dominates:** the per-dataset z(acc) bands **do not overlap**
  (Letter +3.7…+8.6, PenDigits +0.6…+2.0, Satimage −0.96…−0.07); `T`/`a` move cells within a
  band, never between bands — which is why the Step-7 anomaly could not be tuned away.
- **The unifying mechanism is proxy fidelity:** corr(within-cell corr(acc, cB), z(acc)) =
  **+0.94** across cells. Candidate B helps exactly to the extent that pairwise MI tracks
  accuracy in that regime. z(cB) is large in *every* cell (4–13 SDs), so **optimizer success
  is not the bottleneck — proxy fidelity is.** (Fidelity is measured with test labels →
  diagnostic only, not a deployable selection rule.)
- **Satimage is anomalous and now characterized:** gap **negative in all 4 cells**, fidelity
  ≈0/negative — optimizing the objective moves mappings *away* from good ones. It needs a
  different objective/encoding, not more optimization.

Classical objective only; this does **not** validate the SA-QUBO route; no
quantum/hardware/general-superiority/final-method claim.

### Step 9 — a validation-only trust criterion (can Candidate B be made *safe*?)

- `run_candidateB_fidelity_estimator.py` — Step 8's fidelity diagnosis used **test** labels,
  so it explained the behaviour without being deployable. Step 9 asks whether fidelity can be
  estimated with **no test labels**, using a nested protocol: outer split (seed `s`) →
  `train_outer | test`; inner split (seed `1000+s`, 25% stratified) →
  `train_inner | validation`. The **estimator stage** fits encoder + Candidate B on
  `train_inner` only, scores 50 probe mappings + a CandidateB-LS mapping, trains WiSARD on
  `train_inner`, and measures accuracy on **validation**. The **test stage** independently
  refits on the full `train_outer` and evaluates 100 random + LS mappings on test. Same
  Step-8 grid (22 cells × 5 outer seeds = 110 splits).
- `results/candidateB_fidelity_estimator_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 9 finding:** the answer depends on *which* validation signal is used, and the
important result is that the **direct** signal beats the correlation-based one:

- **The bar is 84.5%** — the precision of "accept everything" (Candidate B beats the random
  mean in 93/110 splits anyway). Rules must be judged against this, not against 50%.
- **Indirect signal** (`val_corr`, as specified in the brief): only weakly recovers the Step-8
  oracle fidelity (**+0.51**), and `val_corr>0` reaches 90.6% precision at 85/110 coverage —
  barely above the 84.5% baseline. It rejects only **9/20** Satimage splits (a coin flip, as
  expected when Satimage's true fidelity is ≈0), and **within** Satimage it is *anti*-
  predictive (corr −0.03; accepted splits succeed *less* than rejected ones).
- **Direct signal** (`val_ls_acc_pct` — does the CandidateB-LS mapping itself beat random
  mappings *on validation*?): cleanly separates regimes — Letter **100.0** in all 45 splits,
  PenDigits mean 79.1, **Satimage mean 29.4 (below the random median in 16/20)**.
  `val_ls_acc_pct>60` keeps **45/45 Letter** and 39/45 PenDigits while rejecting **19/20
  Satimage**, and the splits it rejects have a **negative** mean test gap (−0.006) versus
  +0.079 for accepted — it removes precisely the harmful cases, which the indirect rule fails
  to do.
- **Satimage failure IS detectable before test** — via the direct signal, not the correlation
  signal. **Regime-level only:** within a healthy dataset (PenDigits) the signal does not
  predict which individual splits will win, consistent with Step 8's finding that the failure
  mode is a dataset property.
- **Caveat:** the rule was built and scored on the same three datasets, and only **one**
  (Satimage) exhibits the failure mode — so these numbers are optimistic and rest on n=1 for
  the phenomenon being caught.

Candidate B becomes a **guarded** heuristic, not a proven-safe one. Classical optimizer only;
does **not** validate a quantum-compatible solver; no quantum/hardware/final-method claim.

### Step 10 — prospective test of the guard on unseen datasets

- `run_candidateB_guard_prospective.py` — Step 9's guard was built *and* scored on the same
  three datasets, so its numbers were in-sample. Step 10 fixes the guard **in advance** at
  `val_ls_acc_pct > 60` (not tuned here) and tests it on **four datasets never used in Steps
  7–9**: **USPS**, **OptDigits**, **Spambase**, **WineQualityWhite** (all OpenML; no
  MNIST/EMNIST). The script is staged so the ordering is auditable: validation → **freeze all
  accept/reject predictions to `…_predictions.json`** → only then evaluate test. Wide datasets
  are capped to 16 features by train-only variance in min-max-normalised space (scale-free,
  since the thermometer normalises per feature); Wine classes with <30 samples are dropped for
  nested stratification. 12 cells × 5 outer seeds = 60 splits.
- `results/candidateB_guard_prospective_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json`, `…_predictions.json` — generated outputs.

**Step 10 finding — the guard generalized, and made a correct falsifiable prediction:**

- Predictions frozen before any test evaluation: **43 accept / 17 reject**. Crucially the
  guard flagged **Spambase as a failing regime (14/15 rejected)** while trusting USPS,
  OptDigits and Wine.
- **That prediction was right.** Spambase turned out to be genuinely failing — mean test gap
  **−0.0022**, beating the random mean in only **4/15** splits. **This is an independent,
  unseen second instance of the failure mode**, which is exactly what Step 9 lacked (its only
  failure, Satimage, was the dataset the guard was built on).
- Overall: coverage 43/60, **precision 97.7%** vs an **80.0%** accept-everything baseline;
  mean test gap **+0.0376 (accepted)** vs **−0.0002 (rejected)**; test percentile-rank **92.8**
  vs **43.2**; 1 false accept, 6 false rejects.
- **Honest qualification:** on USPS/OptDigits/Wine the base rates are already 93–100%, so the
  guard adds nothing there — its entire value is the Spambase rejection, and the headline lift
  is driven by that one dataset. It remains a **regime-level** filter, not a per-split oracle.
- **Sanity caveat:** on WineQualityWhite the minimal WiSARD scores 0.11–0.24 against a
  **0.451** majority-class baseline, so Candidate B "winning" there is a comparison between two
  poor models — not evidence it is useful on that dataset.

Tests a validation-based trust rule for a **classical** CandidateB-LS heuristic; does **not**
validate the SA-QUBO solver or any quantum implementation.

### Step 11 — why does Candidate B fail? (failure-mechanism diagnostics)

- `run_candidateB_failure_diagnostics.py` — the Step-9/10 guard *predicts* failures but does
  not explain them. This step diagnoses the mechanism by **decomposing the causal chain**
  rather than correlating its endpoints. A RAM never reads bit *pairs*; it reads an `a`-bit
  **address**:
  `Candidate B pair score --(1)--> RAM address-label MI --(2)--> accuracy`, with
  `(0)` = corr(cB, accuracy) (the Step-8 fidelity). Link (1) broken ⇒ a genuine
  pairwise-to-tuple mismatch (motivating an a-tuple-aware objective); link (1) fine but (2)
  broken ⇒ it would not help. All correlations are computed **within** a cell across its 100
  random mappings (no pooling confound). RAM diagnostics (address-label MI, purity, entropy,
  shared-address fraction, classes/address) were **validated against sklearn's
  `mutual_info_score`**. Healthy: Letter, PenDigits, USPS, OptDigits. Failing: Satimage,
  Spambase. Wine included separately as a weak-model sanity case. Satimage keeps all 36
  features (as in Steps 8–9 where it failed) — capping would change the regime. 100 splits.
- `results/candidateB_failure_diagnostics_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 11 finding — the expected explanation is refuted:**

- **Failures faithfully reproduced** (Satimage T5_a5 gap −0.0431, matching Step 8 exactly;
  all failing cells non-positive, all healthy cells positive), so the diagnosis is valid.
- **There is NO pairwise-to-tuple mismatch.** Link (1) corr(cB, RAM MI) = **+0.900 healthy vs
  +0.892 failing** — essentially identical. Candidate B *does* improve the full a-bit address
  in the failing regimes: z(RAM MI) **+6.44**, z(purity) **+4.15**, collisions **−1.80**.
- **Link (2) is what breaks:** corr(RAM MI, accuracy) = **+0.331 healthy vs −0.038 failing**.
  Better addresses simply do not produce better accuracy there (z(acc) **−0.45** despite
  z(cB) **+8.41**).
- **This overturns Step 10's recommended next step.** An a-tuple-aware objective would
  optimize address MI — a quantity that already improves in failing regimes *without helping*.
  Cheaper to learn from a diagnostic than after implementing it.
- **The "failing" group is not one phenomenon** (averaging it manufactures a composite):
  **Spambase** is a *degenerate/weak-model* regime (62% near-constant bits, RAM MI ≈0.06 bits,
  accuracy only ~+0.01 over its 0.606 majority baseline) — closer to the Wine sanity case than
  to a real objective failure, which qualifies Step 10's reading of it. **Satimage** has a
  *healthy* encoding (6% near-constant bits, RAM MI 1.08–1.51, a real model) and still fails —
  it is the genuinely unexplained case, so real objective failure now rests on **n=1**.
- **Unexplained:** *why* link (2) breaks. Untested lead — address MI is soft/count-based while
  this WiSARD's response is **binary** (seen/not-seen, no counts, no bleaching) with shared
  votes and ties, so addresses can become more informative without changing what inference
  uses.

Diagnoses the **classical** objective; introduces no new optimizer or objective; does **not**
validate the SA-QUBO solver or a quantum implementation.

### Step 12 — binary-response diagnostics (testing Step 11's lead)

- `run_binary_response_diagnostics.py` — Step 11 left one untested lead: address-label MI is
  *soft and count-based*, while inference is **binary** (`score_c` = #RAMs whose queried
  address was seen for class `c`; `argmax` breaks ties by **lowest class index**), so address
  gains might never reach the response. This step opens up the response vector: margins, ties,
  vote-sharing, and score-vector shape, for 100 random + 1 CandidateB-LS mapping per cell.
  Scores are recomputed from the fitted `.memory` **without modifying** the validated WiSARD
  module, and were verified to reproduce `predict`'s accuracy **exactly**. Preprocessing and
  `ram_diagnostics` are imported from Step 11 so regimes are identical. 11 cells × 5 splits.
- `results/binary_response_diagnostics_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 12 finding — the lead is supported, and a much bigger problem surfaced:**

- **The address gain does not reach the binary response in Satimage.** Candidate B improves
  addresses *more* there than in healthy regimes (z(RAM MI) **+8.16** vs +6.61), but
  z(margin) is only **+2.19** (healthy **+6.20**) and — the cleanest discriminator —
  z(tie fraction) is **−0.17** vs healthy **−5.09**: in healthy regimes Candidate B
  substantially reduces top-score ties; **in Satimage it does not move them at all**. The
  translation step is where it breaks: corr(RAM MI, margin) = **+0.719 healthy vs +0.233
  Satimage**. Since ties do cost accuracy there (corr(tie, acc) = −0.40), failing to reduce
  them accounts for the null result.
- **Spambase is degenerate under the binary rule** — **89.3%** of test samples have *all*
  classes tied and only **1.11** distinct score values per sample, so `argmax` returns class 0
  almost always (accuracy 0.615 ≈ its 0.606 majority baseline). This decisively confirms
  Step 11's reclassification.
- **The bigger finding — tie-breaking destroys enormous accuracy everywhere.** An exact
  identity holds (verified to ~1e-16): `accuracy = frac_correct_in_top_tie −
  frac_correct_tied_not_selected`, so **`frac_correct_in_top_tie` is exactly the oracle
  tie-break ceiling**. The binary rule puts the correct class among the top scorers
  89–99% of the time and then discards it on class index: **Satimage loses 0.393, USPS 0.396,
  Letter 0.331, PenDigits 0.159, Wine 0.871** accuracy to tie-breaking. This is a property of
  the minimal binary rule itself, not of the failing datasets. (An oracle needs the true label,
  so this is an **upper bound** on any tie-breaker — it localises the headroom, it is not
  achievable accuracy.)

Diagnoses the **classical binary WiSARD inference rule**; introduces no new objective or
optimizer; does **not** validate the SA-QUBO solver or a quantum implementation.

### Step 13 — inference-rule diagnostics (⚠️ revises Steps 8–12)

- `run_inference_rule_diagnostics.py` — tests whether Step 12's large tie-breaking loss is an
  artifact of the minimal binary rule, comparing **7 inference rules** on identical mappings /
  splits / encodings: `binary_argmax` (**intact baseline**, asserted to reproduce
  `MinimalWiSARD.predict` exactly), `binary_expected_tie` (exact expectation under uniform
  random tie-breaking, no sampling), `binary_prior_tie`, `count_raw`, `count_norm`,
  `count_log`, `bleaching`. **Rules 2–7 are diagnostic variants, not a proposed final
  protocol.** Count memory is built in this script — `wisard_assignment_eval.py` and
  `src/qubo_wizard/` untouched. 11 cells × 5 splits × 7 rules = 385 rows, n_random=100.
- `results/inference_rule_diagnostics_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 13 findings — the inference rule dominates everything measured so far:**

- **Binary argmax was suppressing accuracy massively**: bleaching **+0.175**, count_log
  **+0.152** on the *same mappings*; tie-break loss collapses **0.347 → ~0.000**. Real rules
  recover **~50%** of Step 12's oracle headroom (which behaved exactly as the upper bound it
  was flagged to be).
- **Step 12's mechanism was wrong.** `binary_expected_tie` gains **−0.0003** — random
  tie-breaking is *no better* than lowest-class-index. The loss is **not** bad arbitration; the
  **binary quantization** destroys the information needed to resolve ties. Adding information
  fixes it (train-prior alone: **+0.069**, with no counts at all).
- **Satimage is RESOLVED**: from harmful (gap −0.022, 3/10) to **10/10 beating random mean**
  (pct-rank 94–100) under 3 of 4 count rules; accuracy 0.581 → 0.844. Its failure was a
  **binary-response pathology, not an objective failure** — closing the question Steps 8–12
  chased.
- **CandidateB's healthy-regime advantage largely evaporates**: gap **+0.072 → +0.020/+0.031**
  (count_log/bleaching), and **vanishes** under count_raw/count_norm (18/30 ≈ chance).
- **The healthy/failing taxonomy inverts** — the one genuine failure becomes the most reliable
  case. So that taxonomy, and the Steps 9–10 guard that predicts it, are substantially
  **artifacts of the binary rule**.
- **Spambase is not inherently degenerate**: accuracy 0.615 → 0.709 (above its 0.606 majority)
  once counts break the 89% all-tied responses — revising Step 11/12. Candidate B still doesn't
  help it.

**Status of Steps 3–12:** valid *as measurements*, but conditional on the binary rule — this
changes what they are measurements **of**. The inference effect is ~5× larger than any
assignment effect measured so far.

Diagnoses **classical WiSARD inference**; does **not** validate the SA-QUBO solver or any
quantum-compatible implementation.

### Step 14 — protocol decision memo (no experiments)

- `protocol_decision_memo.md` — a decision document written after Step 13, grounded entirely in
  existing `results/` files (**no new experiments run**). It records that the problem has
  shifted from *"why does the assignment objective fail?"* to *"the inference protocol dominates
  what we are measuring"*, compares the three candidate protocols (**A** minimal binary,
  **B** count-aware, **C** bleaching-like) on validity/accuracy/storage/QC implications, and
  states what each choice implies for Steps 7–12 and for the QUBO assignment idea.
- **Recommendation (cautious):** *Option 3* — keep both, with **`count_log` as the primary
  measurement basis** (fully tie-free, deterministic, no fallback) and **binary retained as an
  explicitly-labelled simplified model**. The argument is **validity, not performance**: the
  binary rule doesn't merely score lower, it *distorts mapping comparison* by rewarding
  tie-gaming. `count_log` is preferred over the more accurate `bleaching` because the Step-13
  bleaching implementation is self-declared non-canonical.
- **Key clarification in the memo:** the assignment QUBO's variables and objective are
  **independent of the inference rule**. So count-aware inference costs the QC route *nothing*
  if the ambition is "solve the assignment QUBO on an annealer"; it only matters if the ambition
  is "represent the WiSARD model itself on quantum/reversible hardware". **Which of these the
  paper intends is the single most decision-relevant unknown, and the experiments cannot settle
  it.**
- **The proposed Step 15 benchmark is already contained in Step 13's data** (same 5 cells, same
  3 rules, same seeds, same n_random) — the memo extracts its answer rather than re-running it:
  Candidate B's advantage survives at roughly a quarter to a half its former size, positive on
  4/5 cells under `count_log` (Satimage now 5/5, reversed), null on Spambase. The memo instead
  proposes a Step 15 that measures the **one input nobody has:** the real storage cost of count
  memory (occupancy + counter width), plus a free effect-size analysis of the surviving gains.

### Step 15 — count-memory storage audit (closes the Step-14 objection)

- `run_count_memory_storage_audit.py` — Step 14 recommended `count_log` as the primary
  measurement basis but flagged **one unmeasured input**: the storage cost of count memory.
  This audit measures it on the Step-13 cells (11 cells × 5 splits × 20 random + 1 CandidateB-LS).
  **Not a large experiment:** storage is a *train-time* property, so **no test data is touched
  at all**; the surviving CandidateB effect is **read from Step-13 outputs**, not recomputed.
  Storage arithmetic validated against a hand-computed case.
- `results/count_memory_storage_audit_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 15 findings — the naive "8× more memory" objection is wrong in *both* directions:**

- **Like-for-like, count memory costs ~1.9–5.3× binary (mean ~2.8×)**, comparing each scheme at
  its own best layout — not the 8–16× a dense `uint8`/`uint16` reading implies.
- **Counters are NOT small** (cuts *against* counts): max counts run **290–2066**, needing
  **9–12 bits**. A naive `uint8` layout would **silently truncate in 9/11 cells** — assuming
  `uint8` would be a bug, not a saving. The heavy addresses are near-constant-bit patterns
  (Spambase's all-zero address absorbs ~2000 samples).
- **Sparsity rescues counts** (cuts *for* counts): mean occupancy **0.123**; sparse beats dense
  binary in 8/11 cells. **Address width decides the overhead** — at `a=10` the 10-bit index
  dominates a ~10-bit counter so counts merely double a sparse entry (**~2.0×**); at `a=5` a
  5-bit index can't amortise the counter (**3.4–5.3×**).
- **Against the current implementation the objection largely dissolves:** `MinimalWiSARD` stores
  a *dense* boolean table, and in 5/11 cells a **sparse count** memory is *smaller than the
  dense binary table already in use* (e.g. Letter T10_a10: 27.2 KB vs 52.0 KB).
- **CandidateB does not materially change memory** — the storage question is about the
  *protocol*, not the mapping.
- **Surviving effect (post-hoc, read from Step 13):** under `count_log` the effect is **smaller
  but far more consistent** than under binary — **+0.0128, 48/55 splits, 10/11 cells**
  (sign-test p≈7e-9) vs binary's **+0.0393, 38/55, 7/11** (p≈3e-3); `bleaching` is positive in
  **11/11 cells**. The binary rule was inflating the effect's *size* while degrading its
  *consistency* — it manufactured both the big Letter wins and the Satimage "failure".

**Verdict:** the storage objection to `count_log` is real but **modest and bounded (~2× at
a=10)**, smallest exactly where count-aware inference helps most. It does not override the
validity argument behind Step 14's Option 3 — but it belongs in any compression claim, and it is
**not** a free lunch.

Measures **classical** memory/storage implications; does **not** validate the SA-QUBO solver or
a quantum implementation.

### Step 16 — re-base under `count_log` (the headline result)

- `run_candidateB_countlog_rebase.py` — the clean CandidateB vs random benchmark under the
  Steps 14–15 protocol decision: **`count_log` primary**, `binary_argmax` **reference only**,
  `bleaching` diagnostic. 10 tabular cells + Wine sanity × 5 seeds × 3 rules, **n_random=100**.
  Adds a **RedundancyOnly-LS negative control** (the class-blind Step-2/3 objective) — the only
  genuinely new measurement, since `all_rules` is imported verbatim from Step 13 and the
  CandidateB/random numbers **reproduce Step 13 exactly (165/165, max deviation 0.0 — verified,
  not assumed)**.
- `results/candidateB_countlog_rebase_report.md`, `…_summary.csv`, `…_details.csv`,
  `…_config.json` — generated outputs.

**Step 16 headline — under `count_log` (Wine excluded from aggregates):**

- **CandidateB: mean gap +0.0133, median +0.0088**, effect size d=0.93, positive in **9/10
  cells** and **43/50 splits** (sign-test p≈1e-7), avg percentile-rank 84.5, beats random *best*
  in 24/50.
- **Smaller but more consistent than binary** (+0.0381 → +0.0133; splits 33/50 → 43/50; cells
  6/10 → 9/10; d 0.55 → 0.93). The binary rule inflated the effect's *size* while degrading its
  *consistency*. Tie fraction 0.499 → **0.000**: under `count_log` a mapping cannot win by
  arranging favourable ties.
- **The old healthy/failing taxonomy is gone.** Satimage stays resolved (+0.0111/+0.0040);
  Spambase stays near-null (−0.0006/+0.0014). The Steps 9–10 guard has no role under `count_log`.
- **The control changes the reading.** RedundancyOnly (class-*blind*) is **also positive**
  (+0.0026, 39/50, p=4.5e-5) — so beating the random mean is a *weak bar*, and part of the
  effect is local search moving off a random partition, not class-awareness. CandidateB still
  wins head-to-head (9/10 cells) and reaches the random **best** far more often (**24/50 vs
  4/50**), but its margin over the control exceeds +0.005 in only **4/10 cells** — driven by
  **Letter** (+0.040 vs −0.004). On PenDigits T10_a10 / Satimage T5_a5 / Spambase a class-blind
  objective does essentially as well.

**Safest phrasing:** *a class-aware objective helps where class structure is rich (many
classes, hard task); elsewhere a class-blind one does about as well.* Storage caveat from
Step 15 applies (count memory ~2× at a=10, ~4× at a=5; CandidateB itself doesn't change it).

Re-bases the **classical** evaluation under a sounder inference rule; does **not** validate the
SA-QUBO solver or a quantum implementation.

### Step 17 — consolidated scientific position memo (no experiments)

- `bit_to_ram_assignment_scientific_memo.md` — a self-contained position memo for the whole
  Steps 1–16 line, written from existing `results/` (**no experiments run**). Covers the original
  motivation (pre-training bit-to-RAM assignment vs the main paper's post-training RAM
  selection), why it is a QUBO/Ising-shaped balanced-partitioning problem, the full experimental
  trajectory, the stable findings, an explicit **safe / weak / unsafe claims** split, the two
  distinct QC ambitions, a strategic assessment, next actions, and candidate titles.
- **Bottom line:** Candidate B gives a **small, consistent** gain under `count_log` (+0.0133;
  43/50 splits; 9/10 cells; beats a class-blind control 37/50) — but **the inference rule matters
  ~5× more than the assignment objective**, and `binary_argmax` both inflated the effect (~3×) and
  manufactured artificial failures. **The strongest contribution is methodological**, not the gain.
- **Recommendation:** *freeze experiments*, write the bounded result leading with the
  inference-protocol finding, send a careful update to Felix/Claudio, and only return to QUBO/QC
  after deciding whether the target is **quantum optimization of the assignment**
  (inference-agnostic; blocked on constrained formulation, not SA tuning) or **reversible/qRAM
  representation** of the model (where binary memory matters — and where the tie-artifact result
  is an obstacle to confront).

### Step 18 — does the CandidateB advantage scale with class count?

- `run_candidateB_class_count_sweep.py` — Step 16's Option 2, made concrete. Step 16 found
  CandidateB's advantage over the class-*blind* RedundancyOnly control was concentrated: the
  per-cell margin exceeded +0.005 in only 4/10 cells, driven almost entirely by **Letter (26
  classes)**. This step asks whether that advantage *scales with the number of classes*, on
  **Letter Recognition only**. Controlled class-subset tasks are the **alphabetically first K
  classes**, K ∈ {5, 10, 15, 20, 26}; Letter is near-balanced (per-class 734–813, ratio ~0.90)
  so the first-K subset is itself balanced (a clean deterministic choice, documented). Everything
  else is held to the Step-16 protocol: **`count_log` primary** (`binary_argmax` reference only),
  T5_a10 (primary) + T10_a10, 5 splits, 100 random mappings, CandidateB-LS vs RedundancyOnly-LS,
  all fitting train-only, all mappings feasible.
- `results/candidateB_class_count_sweep_{report.md,summary.csv,details.csv,config.json}`
  — generated outputs.

**Step 18 finding — the advantage does scale with class count, on Letter:**

- **CandidateB's gap over random grows monotonically with K** (`count_log`, T5_a10):
  **+0.0096 (K=5) → +0.0159 → +0.0220 → +0.0350 → +0.0403 (K=26)**; it beats the random *best*
  in **0/5 splits at K=5 but 5/5 at K=20 and K=26**. Trend slope **+0.0015 per added class**
  (Pearson **r=+0.88**, Spearman +0.89); T10_a10 is nearly identical (slope +0.0015, r=+0.87).
- **The class-aware margin over the class-blind control also grows** (CandidateB − RedundancyOnly):
  **+0.0168 (K=5) → +0.0440 (K=26)**, slope **+0.0014/class, r=+0.74** (T10_a10 r=+0.84); overall
  mean +0.0275, CandidateB better in **24/25 splits** (sign-test p≈8e-7). Crucially the **control
  itself shows no K-trend** (slope +0.0001, r≈0.13, its gap hovering near zero across all K) — so
  the scaling is **specifically class-aware**, not just "local search moving off random."
- **Supported conclusion:** *CandidateB's advantage increases with class count on Letter, and it
  is most useful in richer multi-class settings* — giving the class-aware objective the real
  domain Step 16 pointed at.
- **Honest confound (Comparison D):** on Letter, class count, task difficulty and majority
  baseline are **mutually confounded** (corr(K, random-mean) ≈ **−0.96**), so "grows with K" is
  **indistinguishable from** "grows as the task gets harder / the baseline drops." K is the
  nominally strongest single correlate of the margin (+0.74 vs −0.67 for random-mean), but this is
  not decisive. The effect is small (~0.01–0.05) and confined to one dataset — varying K *within*
  Letter cannot separate "class count" from "Letter's own structure."
- **Explicitly:** tests a **classical hypothesis about when the CandidateB assignment objective is
  useful; does not validate the SA-QUBO solver or a quantum implementation.** No general
  WiSARD superiority, large-gain, quantum-advantage, hardware, or final-method claim.
- **Next:** the clean follow-up is a **cross-dataset** test varying class count across genuinely
  different datasets (holding difficulty roughly fixed) to separate class count from difficulty
  and from Letter's structure; do **not** scale the QUBO/QC pipeline on this evidence.

### Step 19 — is the class-count trend Letter-specific? (cross-dataset test)

- `run_candidateB_cross_dataset_class_sweep.py` — Step 18's recommended follow-up. Repeats the
  controlled class-subset sweep across **five datasets already used in Steps 7–16** (no
  MNIST/EMNIST): **Letter** (K∈{5,10,15,20,26}), **PenDigits/USPS/OptDigits** (10-class,
  K∈{3,5,10}), **Satimage** (6-class, K∈{3,6}). USPS/OptDigits capped to 16 top-variance features
  (train-only, as Steps 10–16); Satimage keeps all 36 (R=18). Same Step-16 protocol: **`count_log`
  primary** (`binary_argmax` reference only), **T5_a10**, 5 splits, 100 random mappings,
  CandidateB-LS vs class-blind RedundancyOnly-LS, all train-only, all feasible. The three digit
  datasets share K∈{3,5,10} but differ in difficulty, and **four datasets reach K=10 at differing
  difficulty**, so the cross-dataset and fixed-K=10 views partially break Letter's
  class-count/difficulty confound.
- `results/candidateB_cross_dataset_class_sweep_{report.md,summary.csv,details.csv,config.json}`
  — generated outputs.

**Step 19 finding — the trend generalizes, but class count and difficulty stay entangled:**

- **The class-count trend is NOT Letter-specific.** CandidateB's **gap over random** rises with K
  (positive slope, Pearson r>0.3) in **5/5** multi-K datasets: Letter +0.0015/class (r=0.88),
  OptDigits +0.0016 (r=0.81), USPS +0.0014 (r=0.72), Satimage +0.0035 (r=0.93), PenDigits +0.0007
  (r=0.45, weakest). The **class-aware margin** over the control rises with K in **4/5** (all but
  PenDigits, r=−0.31). So Step 18 was a **regime effect, not a Letter artifact**.
- **The class-aware component is real overall** — pooled over all 16 cells CandidateB beats the
  class-blind control by mean **+0.0098** (52/80 splits, sign-test p=0.005).
- **But class count and difficulty cannot be cleanly separated.** Pooled, CandidateB gain
  correlates with K at **r=0.95** and with task difficulty (1−random-mean) at **r=0.82** — both
  strong. The confound-breaker (fixed K=10, four datasets of differing difficulty) gives only
  **r=0.43** gain-vs-difficulty, and it is **not monotone** (Letter's easier K=10 gains more than
  USPS's harder K=10). So neither "class count" nor "difficulty" cleanly dominates at fixed K;
  they, plus dataset structure, stay entangled on these five datasets.
- **Strongest regime** Letter K=26 (gap +0.040, difficulty 0.29); **weakest** PenDigits K=3 (gap
  −0.003, difficulty 0.07). The pattern across all cells: CandidateB helps most in **harder,
  richer (many-class) mapping regimes**, and adds essentially nothing on easy few-class tasks.
- **Explicitly:** a **classical diagnostic about when the CandidateB assignment objective is
  useful; does not validate the SA-QUBO solver or a quantum implementation.** No quantum-advantage,
  hardware, general-superiority, large-gain, or final-method claim.
- **Next:** a **difficulty-matched** sweep (hold random-mean roughly fixed while varying K) would
  be needed to firm up class count *as such* as the driver; do **not** scale the QUBO/QC pipeline
  (Steps 6, 11 stand).

### Step 20 — class count vs difficulty, disentangled (difficulty-matched; final diagnostic)

- `run_candidateB_difficulty_matched_sweep.py` — the decisive confound-breaker Steps 18–19 asked
  for, and the **last targeted classical diagnostic** before freezing. **Letter only** (feature
  semantics fixed), K∈{5,10,15,20,26}, `count_log`, T5_a10. For each K and split, a per-class
  **training-sample cap** is chosen on **train/validation data only** so the random-mapping
  accuracy approximately matches a common target; then CandidateB-LS, RedundancyOnly-LS and 100
  random mappings are evaluated on the **untouched outer test**. Because on Letter a few-class task
  stays easy even with little data, difficulty is matched by **data starvation** (low-K tasks
  subsampled hard, high-K tasks keep most data). A train-only calibration set **target = 0.71**
  (the narrow common overlap: K=5 floor ~0.70 at 15/class, K=26 ceiling ~0.72 at ~400/class) and
  extended the brief's caps downward to {15,25,50,100,150,250,400,all}, since {50,…} can't reach a
  common target for low K (K=5 ≈0.79 even at 50/class). Test labels never used to pick target/cap.
- `results/candidateB_difficulty_matched_sweep_{report.md,summary.csv,details.csv,config.json}`
  — generated outputs.

**Step 20 finding — the trend was mostly difficulty; the class-aware benefit itself survives:**

- **Difficulty was approximately matched** across K (achieved random means 0.698–0.732, spread
  0.034; corr(K, random) −0.26, vs −0.96 unmatched).
- **The class-aware benefit survives matching.** At matched difficulty CandidateB still beats
  random (mean gap **+0.0093**, 18/25 splits, p=0.02) and, more tellingly, the class-blind
  RedundancyOnly control (margin **+0.0151**, 21/25 splits, **p=0.0005**). So the benefit is not a
  difficulty artifact.
- **But the class-count TREND is mostly a difficulty effect.** Once difficulty is equalized the gap
  is **flat and small for K=5,10,15,20** (+0.007, −0.007, +0.008, +0.007) and rises only at the
  extreme **K=26** (+0.032). The linear slope (+0.00126, r=0.54, nominally ~81% of Step 18) is an
  **artifact of that one point**: dropping K=26 collapses it to +0.0003 (r=0.12), and the margin
  slope to +0.00007 (r=0.02). Steps 18–19's smooth monotone rise was **largely task difficulty**,
  not class count as such — with a residual many-class bump only at K=26.
- **Net:** both effects are present but unequal — **difficulty accounts for most of the scaling**;
  class count adds a smaller residual visible only at the many-class extreme. The class-aware edge
  over a class-blind objective is real at matched difficulty but roughly **level across K=5–20**.
- **Limitation:** matching by data starvation trades the old confound for a new one (matched cells
  differ hugely in training-set size and score-estimation noise), so this is a diagnostic, not
  proof. Letter only, one setting, 5 splits.
- **Explicit scope / no claims:** classical diagnostic of *when* the objective helps; **does not
  validate the SA-QUBO solver or a quantum implementation**; no quantum-advantage, hardware,
  general-superiority, or large-gain claim.
- **Recommendation: freeze the classical experiments here.** This was the last targeted
  diagnostic; the Steps 16–20 picture is coherent and bounded. Write up the bounded classical
  result (Step-16 Option 1) leading with the inference-protocol finding (the inference rule matters
  ~5× more than the assignment objective), and take the **QC-ambition decision** (annealer-solving
  the assignment QUBO vs reversible/qRAM model representation) to the authors rather than running
  more sweeps.

## Run

```bash
# Step 1 (synthetic toy)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_toy_assignment.py
# Step 2 (real redundancy from PenDigits)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_real_redundancy_assignment.py
# Step 3 (first classifier sanity check)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_assignment_classifier_eval.py
# Step 4 (class-aware objectives)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_class_aware_assignment_eval.py
# Step 5 (robustness of Candidate B across splits/datasets)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_class_aware_robustness.py
# Step 6 (solver/penalty tuning for the QUBO route)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_solver_tuning_candidateB.py
# Step 7 (Candidate B objective benchmark via local search; ~7 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_local_search_benchmark.py
# Step 8 (regime diagnostics: when does Candidate B help?; ~10 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_regime_diagnostics.py
# Step 9 (validation-only trust criterion; ~18 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_fidelity_estimator.py
# Step 10 (prospective guard test on unseen datasets; ~8 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_guard_prospective.py
# Step 11 (failure-mechanism diagnostics; ~10 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_failure_diagnostics.py
# Step 12 (binary-response diagnostics; ~6 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_binary_response_diagnostics.py
# Step 13 (inference-rule diagnostics: 7 rules compared; ~8 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_inference_rule_diagnostics.py
# Step 15 (count-memory storage audit; ~4 min, no test data used)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_count_memory_storage_audit.py
# Step 16 (re-base under count_log + class-blind control; ~11 min)  <-- headline result
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_countlog_rebase.py
# Step 18 (does CandidateB's advantage scale with class count? Letter only; ~12 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_class_count_sweep.py
# Step 19 (is the class-count trend Letter-specific? cross-dataset; ~14 min)
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_cross_dataset_class_sweep.py
# Step 20 (class count vs difficulty, disentangled; difficulty-matched; ~6 min)  <-- final diagnostic
.venv/bin/python experiments/bit_to_ram_assignment_qubo/run_candidateB_difficulty_matched_sweep.py
```

(Step 14 is `protocol_decision_memo.md` — a decision document, no script.)

Toy setting: `d_eff = 20`, `a = 5`, `R = 4` (so `R*a = 20 = d_eff`), 80 variables,
synthetic `C` with `seed = 1`.

## Next step

Step 8 answered the Step-7 question: Candidate B's usefulness is governed by **proxy
fidelity** (how well pairwise MI tracks accuracy in a regime), which is primarily a
**dataset** property — not by baseline ceiling, address size, or thermometer resolution. The
optimizer already succeeds everywhere, so *optimizing harder is not the open problem*. The
two highest-value next steps are both classical and small:

Step 9 delivered a **regime-level guard** (`val_ls_acc_pct > 60`), and **Step 10 gave it
prospective support**: fixed in advance and run on four unseen datasets, it correctly
predicted — before any test label was read — that **Spambase** is a failing regime, providing
the independent second instance of the failure mode that Step 9 lacked. Candidate B is now a
**guarded** heuristic with out-of-sample evidence for the guard.

**Step 11 then diagnosed the failure and refuted the obvious fix.** There is no
pairwise-to-tuple mismatch: Candidate B already improves the full a-bit address in the failing
regimes (z(RAM MI) +6.44) and accuracy still does not move. The break is at
`RAM MI → accuracy` (+0.331 healthy vs −0.038 failing), so an **a-tuple-aware objective is no
longer motivated** — it would optimize harder for something that already improves without
helping. Step 11 also reclassified **Spambase** as a degenerate/weak-model regime, leaving
**Satimage** as the only genuine, unexplained objective failure.

**Step 12 confirmed the lead and reframed the whole problem.** In Satimage the address gain
never reaches the binary response (z(tie fraction) −0.17 vs healthy −5.09; corr(RAM MI,
margin) +0.23 vs +0.72), which explains the null result. But the larger discovery is that
**tie-breaking destroys 0.16–0.87 accuracy in every regime, healthy ones included** — the
binary rule finds the correct class among the top scorers and then discards it on class index.
That headroom dwarfs every assignment-objective effect measured in Steps 3–11 (tens of points
vs a few).

**Step 13 answered that and inverted the picture.** Count-aware inference recovers ~50% of the
headroom (+0.175), Satimage's failure dissolves (10/10 under count rules), Candidate B's
advantage largely evaporates in the healthy regimes, and the healthy/failing taxonomy — plus
the Steps 9–10 guard built on it — turns out to be substantially an artifact of the binary
rule. Step 12's *mechanism* was also wrong: random tie-breaking is no better than lowest-index,
so the loss is binary quantization, not arbitration.

**Step 14** turned this into a written decision (`protocol_decision_memo.md`). Its recommendation
is *Option 3*: keep both protocols, with **`count_log` as the primary measurement basis** and
**binary retained as an explicitly-labelled simplified model** — on validity grounds, since the
binary rule distorts mapping comparison rather than merely scoring lower.

**Step 16 completed the re-base.** The headline is now stable and honest: **a small (~+0.013),
consistent, class-driven structural effect** under a sound inference rule (9/10 cells, 43/50
splits, d=0.93) — with the Steps 8–12 healthy/failing taxonomy dissolved and a class-blind
control showing that part of even this effect is not class-specific.

Three options, in descending order of what the evidence supports:

1. **Write it up as a bounded, limited result** — most defensible. The story is coherent and
   useful: a class-aware bit-to-RAM assignment gives a small but reliable gain; much of the
   apparent effect under a binary-response WiSARD is a **tie-breaking artifact**; and the
   inference rule matters **~5× more** than the assignment. The methodological finding
   (Steps 12–13) is arguably the stronger contribution.
2. **Probe where class-awareness clearly pays** — Letter (26 classes) is the one regime where
   CandidateB decisively beats the class-blind control (+0.040 vs −0.004). Testing whether the
   advantage scales with class count would either give the objective a real domain or bound it
   further. Small, targeted. **← Step 18 did this.**
3. **Do not scale up the QUBO/QC pipeline on this evidence** — the effect it would optimise is
   ~+0.013, its class-aware component is concentrated in one regime, and Step 6 showed SA is not
   competitive with local search on this objective. An a-tuple-aware objective remains
   unmotivated (Step 11).

**Step 18 executed Option 2 and the answer is positive but bounded.** On Letter, CandidateB's
advantage **scales monotonically with class count** — gap over random +0.010 (K=5) → +0.040
(K=26), slope +0.0015/class (r≈0.88); the *class-aware* margin over the class-blind control grows
too (+0.017 → +0.044, r≈0.74) while the control shows **no** K-trend, so the scaling is genuinely
class-specific. This gives the objective a real domain — **richer multi-class settings**. The
caveat is a hard confound: on Letter, class count is inseparable from task difficulty and
baseline level (corr(K, random-mean) ≈ −0.96), so "grows with class count" is indistinguishable
from "grows as the task gets harder."

**Step 19 ran that cross-dataset test.** The trend **generalizes** — CandidateB's gap over random
rises with K in **5/5** multi-K datasets (Letter, OptDigits, USPS, Satimage, and weakly
PenDigits) and its class-aware margin in 4/5 — so Step 18 was a regime effect, not a Letter
artifact; pooled, CandidateB beats the class-blind control by +0.0098 (52/80 splits, p=0.005).
**But the confound survives:** pooled gain correlates with K (r=0.95) and difficulty (r=0.82)
about equally, and the fixed-K=10 slice (which decouples them) gives only a modest, non-monotone
difficulty signal (r=0.43). Neither class count nor difficulty cleanly dominates. The honest,
defensible framing is therefore **CandidateB helps most in harder, richer (many-class) mapping
regimes** — with "class count" and "difficulty" entangled — rather than a clean "scales with class
count as such" law. A **difficulty-matched** sweep would be needed to isolate class count.

**Step 20 ran that difficulty-matched sweep — and it is the point at which experiments freeze.**
Holding random-mapping accuracy ≈0.71 across K (matched via train-only per-class sample capping;
corr(K, random) −0.26 vs −0.96 unmatched), the class-aware **benefit** survives (margin +0.0151,
21/25 splits, p=0.0005 over the class-blind control), but the class-count **trend** largely does
not: the gap is flat and small for K=5–20 (~+0.007) and rises only at K=26 (+0.032); dropping that
one point collapses the slope from +0.00126 (r=0.54) to +0.0003 (r=0.12). **So Steps 18–19's
monotone rise was mostly a task-difficulty effect**, with only a residual many-class bump at the
extreme. Both class count and difficulty contribute, unequally — difficulty dominates the scaling.

**Bottom line for the Steps 1–20 line.** The classical result is a **small, consistent class-aware
gain** (survives at matched difficulty), most useful in **harder/richer mapping regimes** — but
its apparent "scales with class count" behaviour is largely difficulty, and the **inference rule
matters ~5× more** than the assignment objective (Steps 13–16). This is a bounded, honest,
publishable result; further classical sweeps have diminishing returns.

**Recommendation: freeze the classical experiments.** Write up the bounded result (Step-16
Option 1) leading with the inference-protocol finding. The one genuinely open question is not
empirical but strategic — **what the QC ambition is**: solving the assignment QUBO on an annealer
(inference-agnostic; blocked on a constrained formulation, not SA tuning — Step 6) vs representing
the WiSARD on quantum/reversible hardware (where Step 15's ~2–5× count overhead, 16-bit counters,
and the binary tie-artifact are the real constraints). Take that decision to the authors rather
than running more sweeps. See `docs/bit_to_ram_qubo_assignment_plan.md` for the full plan.
