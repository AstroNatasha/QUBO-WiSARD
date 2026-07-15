# A validation-only trust criterion for Candidate B (Step 9)

## Motivation (from Step 8)

Step 8 established that Candidate B helps **exactly to the extent that its pairwise-MI score faithfully tracks WiSARD accuracy in a given regime** (corr(fidelity, usefulness) = +0.94 across 22 cells), and that dataset structure — not baseline ceiling, address size, or thermometer resolution — decides this. But that fidelity was measured **with test accuracy**, so it explained the behaviour without being usable: you could not consult it before committing to the mapping. This step asks the deployable question: **can a fidelity estimate computed without any test labels predict whether Candidate B will actually be useful on test?** If yes, a regime-limited heuristic becomes a *safe* one.

**Scope.** This step evaluates whether Candidate B can be made safe by a validation-based trust criterion. It still uses a **classical feasible-space optimizer** and does **not** validate a quantum-compatible solver. No final-method, general-superiority, quantum-advantage or hardware claim.

## Protocol (test labels never used for fitting or estimation)

```
outer split (seed s, stratified, 25% test)  ->  train_outer | test
inner split (seed 1000+s, stratified, 25%)  ->  train_inner | validation

VALIDATION STAGE (the estimator — sees no test data):
  encoder + Candidate B fit on train_inner ONLY
  50 probe random mappings + 1 CandidateB-LS mapping, scored on train_inner
  WiSARD trained on train_inner, accuracy measured on validation
  -> val_corr, val_spearman, val_slope, val_q4_minus_q1, LS percentiles

TEST STAGE (ground truth, computed independently):
  encoder + Candidate B REFIT on the full train_outer
  100 random mappings + 1 CandidateB-LS mapping from those scores
  WiSARD trained on train_outer, accuracy measured on test
  -> test_gap_mean, test_beats_mean/best, test_pct_rank
```

- datasets: **PenDigits, LetterRecognition, Satimage**
- grid: 16-feature T in [3, 5, 10] x a in [5, 8, 10]; Satimage T in [3, 5] x a in [5, 10] -> 22 cells, 110 evaluated splits (outer seeds [0, 1, 2, 3, 4])
- probe random mappings: **50**/cell/split; final random mappings: **100**/cell/split; Spearman via scipy: True
- classifier: minimal binary-response WiSARD (no count, no bleaching), one mapping shared across class discriminators; optimizer: CandidateB ClassRewardOnly local search (no SA-QUBO)
- all mappings feasible: **True** (asserted per mapping)

## Per-cell results — validation estimate vs test outcome

| Dataset | setting | val corr | val spearman | val Q4-Q1 | test gap | test pct-rank | beat mean | beat best | oracle corr (test) |
|---|:--:|--:|--:|--:|--:|--:|:--:|:--:|--:|
| LetterRecognition | T10_a10 | +0.386 | +0.375 | +0.0165 | +0.1757 | 100.0 | 5/5 | 5/5 | +0.723 |
| LetterRecognition | T10_a5 | +0.201 | +0.190 | +0.0020 | +0.1045 | 100.0 | 5/5 | 5/5 | +0.546 |
| LetterRecognition | T10_a8 | +0.321 | +0.294 | +0.0183 | +0.1799 | 100.0 | 5/5 | 5/5 | +0.715 |
| LetterRecognition | T3_a10 | +0.358 | +0.391 | +0.0186 | +0.0993 | 100.0 | 5/5 | 5/5 | +0.592 |
| LetterRecognition | T3_a5 | +0.059 | +0.050 | +0.0015 | +0.0497 | 100.0 | 5/5 | 5/5 | +0.493 |
| LetterRecognition | T3_a8 | +0.523 | +0.531 | +0.0268 | +0.1207 | 100.0 | 5/5 | 5/5 | +0.644 |
| LetterRecognition | T5_a10 | +0.642 | +0.569 | +0.0310 | +0.1539 | 100.0 | 5/5 | 5/5 | +0.655 |
| LetterRecognition | T5_a5 | +0.230 | +0.196 | +0.0085 | +0.0878 | 100.0 | 5/5 | 5/5 | +0.582 |
| LetterRecognition | T5_a8 | +0.493 | +0.476 | +0.0252 | +0.1303 | 100.0 | 5/5 | 5/5 | +0.622 |
| PenDigits | T10_a10 | -0.088 | -0.067 | -0.0029 | +0.0079 | 60.2 | 2/5 | 1/5 | +0.154 |
| PenDigits | T10_a5 | -0.004 | +0.043 | +0.0057 | +0.0222 | 79.6 | 5/5 | 0/5 | +0.267 |
| PenDigits | T10_a8 | -0.176 | -0.113 | -0.0047 | +0.0349 | 94.8 | 5/5 | 1/5 | +0.327 |
| PenDigits | T3_a10 | +0.417 | +0.400 | +0.0237 | +0.0433 | 92.0 | 5/5 | 1/5 | +0.057 |
| PenDigits | T3_a5 | +0.203 | +0.178 | +0.0208 | +0.0202 | 67.8 | 4/5 | 0/5 | +0.251 |
| PenDigits | T3_a8 | +0.075 | +0.172 | -0.0003 | +0.0266 | 77.4 | 4/5 | 0/5 | +0.183 |
| PenDigits | T5_a10 | +0.315 | +0.252 | +0.0152 | +0.0301 | 86.8 | 5/5 | 2/5 | +0.099 |
| PenDigits | T5_a5 | +0.248 | +0.235 | +0.0175 | +0.0456 | 90.6 | 5/5 | 1/5 | +0.214 |
| PenDigits | T5_a8 | +0.379 | +0.329 | +0.0235 | +0.0338 | 88.4 | 5/5 | 1/5 | +0.191 |
| Satimage | T3_a10 | -0.088 | -0.085 | -0.0049 | -0.0050 | 40.6 | 1/5 | 0/5 | -0.091 |
| Satimage | T3_a5 | +0.020 | +0.008 | +0.0047 | -0.0090 | 44.6 | 4/5 | 0/5 | -0.029 |
| Satimage | T5_a10 | +0.090 | +0.085 | +0.0078 | -0.0018 | 49.4 | 2/5 | 0/5 | +0.027 |
| Satimage | T5_a5 | +0.096 | +0.112 | +0.0067 | -0.0431 | 18.6 | 1/5 | 0/5 | -0.204 |

`oracle corr (test)` is the Step-8-style fidelity measured **with test labels** — shown only to check whether the validation estimate recovers it. It is not available to the rule.

## 1. Does the validation estimate recover the (test-measured) oracle fidelity?

Across all 110 splits, corr(val_corr, test_corr_oracle) = **0.5114**.

## 2. Does validation fidelity predict test usefulness?

Correlation with `test_gap_mean` (Candidate B test accuracy minus random mean):

| Signal | LetterRecognition | PenDigits | Satimage | pooled |
|---|--:|--:|--:|--:|
| val_corr | 0.5675 | 0.2996 | -0.033 | 0.6369 |
| val_Q4-Q1 | 0.5454 | 0.333 | -0.1027 | 0.4773 |

**Read the per-dataset columns, not the pooled one.** Steps 5 and 8 both showed that pooling across these heterogeneous datasets can invert a correlation (Simpson's paradox); the pooled figure here is dominated by the between-dataset contrast and is reported only for completeness.

## 3. Trust-rule evaluation (at the deployable unit: one dataset/setting/split)

A rule must be applied where a practitioner would apply it: on a single dataset and setting, having only train data. Coverage = share of the 110 splits accepted; precision = among accepted, the share where Candidate B actually beats the random mean on test.

**The bar to beat: 84.5%.** That is the precision of the trivial 'accept everything' rule — the share of all splits where Candidate B beats the random mean anyway. A rule earns its keep only if precision exceeds this by enough to justify the coverage it destroys. Judged against a 50% strawman instead, every rule below would look excellent; they are not.

| Rule | signal | coverage | precision (beat mean) | lift vs base | mean test gap (accepted) | mean test gap (**rejected**) | Satimage rejected | accepted composition |
|---|:--:|--:|--:|--:|--:|--:|:--:|:--|
| `val_corr>0.0` | indirect | 85/110 (77.3%) | 90.6% | +6.1pp | +0.0737 | **+0.0109** | 9/20 | Letter 43, PenDig 31, Satima 11 |
| `val_corr>0.1` | indirect | 73/110 (66.4%) | 94.5% | +10.0pp | +0.0838 | **+0.0113** | 15/20 | Letter 41, PenDig 27, Satima 5 |
| `val_corr>0.2` | indirect | 60/110 (54.5%) | 98.3% | +13.8pp | +0.093 | **+0.0192** | 17/20 | Letter 35, PenDig 22, Satima 3 |
| `val_corr>0.3` | indirect | 46/110 (41.8%) | 100.0% | +15.5pp | +0.1046 | **+0.027** | 19/20 | Letter 30, PenDig 15, Satima 1 |
| `val_q4_q1>0.005` | indirect | 72/110 (65.5%) | 91.7% | +7.2pp | +0.0771 | **+0.0259** | 12/20 | Letter 35, PenDig 29, Satima 8 |
| `val_corr>0 AND q4_q1>0.005` | indirect | 70/110 (63.6%) | 92.9% | +8.4pp | +0.0791 | **+0.025** | 13/20 | Letter 35, PenDig 28, Satima 7 |
| `val_ls_acc_pct>50` | direct | 89/110 (80.9%) | 93.3% | +8.8pp | +0.0756 | **-0.0089** | 16/20 | Letter 45, PenDig 40, Satima 4 |
| `val_ls_acc_pct>60` | direct | 85/110 (77.3%) | 94.1% | +9.6pp | +0.0788 | **-0.0063** | 19/20 | Letter 45, PenDig 39, Satima 1 |
| `val_ls_acc_pct>75` | direct | 73/110 (66.4%) | 94.5% | +10.0pp | +0.0859 | **+0.0072** | 20/20 | Letter 45, PenDig 28, Satima 0 |

Two signal families are compared:

- **indirect** (`val_corr`, `val_q4_q1`) — how well Candidate B *ranks* random mappings on validation. This is what the Step-9 brief specified.
- **direct** (`val_ls_acc_pct`) — whether the CandidateB-LS mapping *itself* beats random mappings on validation, i.e. measuring the quantity we actually care about instead of a proxy for it. Costs nothing extra: the probe mappings and the LS mapping are already evaluated on validation.

### The decisive column is `mean test gap (rejected)`

A trust rule's job is to **reject the harmful cases**. The indirect rules reject cases whose mean test gap is still **positive** — they are discarding useful work while leaving harm on the table. The direct rule at threshold 50/60 rejects cases with a **negative** mean test gap: it removes precisely the splits where Candidate B actively hurts.

### Within-dataset lift — do the rules discriminate *inside* a dataset?

Aggregate precision can be bought simply by concentrating on the easiest dataset, so this is the honest check:

| Rule | LetterRecognition (base 100.0%) | PenDigits (base 88.9%) | Satimage (base 40.0%) |
|---|--:|--:|--:|
| `val_corr>0.0` | accept 43, prec 100.0% | accept 31, prec 96.8% | accept 11, prec 36.4% |
| `val_corr>0.1` | accept 41, prec 100.0% | accept 27, prec 96.3% | accept 5, prec 40.0% |
| `val_corr>0.2` | accept 35, prec 100.0% | accept 22, prec 100.0% | accept 3, prec 66.7% |
| `val_corr>0.3` | accept 30, prec 100.0% | accept 15, prec 100.0% | accept 1, prec 100.0% |
| `val_q4_q1>0.005` | accept 35, prec 100.0% | accept 29, prec 96.6% | accept 8, prec 37.5% |
| `val_corr>0 AND q4_q1>0.005` | accept 35, prec 100.0% | accept 28, prec 96.4% | accept 7, prec 42.9% |
| `val_ls_acc_pct>50` | accept 45, prec 100.0% | accept 40, prec 87.5% | accept 4, prec 75.0% |
| `val_ls_acc_pct>60` | accept 45, prec 100.0% | accept 39, prec 87.2% | accept 1, prec 100.0% |
| `val_ls_acc_pct>75` | accept 45, prec 100.0% | accept 28, prec 85.7% | accept 0 |

## 4. Is the Satimage failure detectable before test?

- Satimage validation `val_corr`: mean **+0.029**, range [-0.224, +0.390]; positive in **11/20** splits.
- All other datasets: mean **+0.255**, range [-0.259, +0.665].
- Satimage test outcome: beats random mean in 8/20 splits; mean test gap -0.0147.

Step 8 measured Satimage's true fidelity at ~0 (-0.20..+0.03). A threshold at *exactly* zero is therefore near a coin flip on Satimage by construction: when the true correlation is ~0, sampling noise puts roughly half the estimates above 0. The threshold sweep above is the honest way to see whether a margin buys reliable rejection, and at what cost in coverage.

**The direct signal answers this cleanly where the indirect one cannot.** `val_ls_acc_pct` — the CandidateB-LS mapping's own accuracy percentile among random mappings **on validation** — separates the regimes:

- **LetterRecognition**: mean **100.0**, range [100.0, 100.0]; below the random median in **0/45** splits.
- **PenDigits**: mean **79.1**, range [2.0, 100.0]; below the random median in **5/45** splits.
- **Satimage**: mean **29.4**, range [6.0, 64.0]; below the random median in **16/20** splits.

On Satimage the Candidate-B mapping visibly loses to random mappings **on validation alone** — the failure is observable before any test label is touched. This is the main positive result of Step 9, and it did not come from the correlation-based signal the brief specified.

## 5. What the rule can and cannot do

- **Can (regime level):** flag a dataset/setting where Candidate B is harmful. `val_ls_acc_pct>60` retains every Letter split and rejects almost all Satimage splits, and the splits it rejects have a negative mean test gap.
- **Cannot (split level, inside a healthy dataset):** pick which individual PenDigits splits will work. Within PenDigits the direct signal carries essentially no information about the test gap, and it produces a handful of false rejections of splits that would have succeeded.
- This matches Step 8: the failure mode is a **dataset/regime property**, so a regime-level detector is the right instrument and a per-split oracle was never on offer.

## Interpretation (cautious)

- **Can validation fidelity predict when Candidate B is useful? Partly, and it depends entirely on which signal is used.** The *indirect* correlation signal specified in the brief only weakly recovers the Step-8 oracle fidelity (corr = 0.5114) and buys little over the 84.5% accept-everything baseline; within Satimage it carries no signal at all. The *direct* signal (does the LS mapping beat random mappings on validation?) does the job the rule exists for.
- **Can a validation-only rule identify regimes where Candidate B should be trusted? At the regime level, yes.** The direct rule keeps the regimes where Candidate B helps and rejects the one where it hurts, using no test labels.
- **Is the Satimage failure detectable before test? Yes** — via the direct signal (LS mapping below the random median on validation in 16/20 splits), **not** via the correlation signal (which rejects only ~9/20 at threshold 0, a coin flip).
- **Does Candidate B become safer? Yes, but 'safer', not 'safe'** — and it is now a guarded heuristic rather than an unguarded one. The guard is regime-level and was tuned on the same three datasets it is scored on, so its numbers are optimistic (see limitations).
- No final-method, general-superiority, quantum-advantage, or hardware claim.

## Limitations

- Classical local search only; **this does not validate the SA-QUBO route**.
- **The rule is evaluated on the same three datasets that motivated it**, and the `val_ls_acc_pct` threshold was chosen after seeing their behaviour. Its measured coverage/precision are therefore optimistic; a genuinely prospective test needs a dataset not used in Steps 7-9. This is the single biggest caveat on the positive result above.
- The 'lift vs base' figures are small in absolute terms because the base rate is already high (a heuristic that usually works is hard to improve on by filtering). The rule's value shows up in *which* cases it rejects (negative-gap ones), not in headline precision.
- Only one dataset in the grid (Satimage) actually exhibits the failure mode, so 'the rule detects failures' rests on **one** failing dataset. n=1 for the phenomenon the rule is built to catch.
- `val_corr` is estimated from only 50 probe mappings, so its standard error is roughly 1/sqrt(50) ~ 0.14 — comparable to the very effect being detected on weak-fidelity datasets. Estimator noise, not just regime, limits the rule.
- Three datasets; the rule is evaluated on the same datasets that motivated it, so its measured precision is optimistic — a genuinely prospective test needs a dataset not used in Steps 7-9.
- Pairwise MI ignores higher-order a-tuple interactions; validation costs 50 extra WiSARD trainings per setting.

## Next recommended step

1. **Prospective test of the guard on an unseen dataset.** The direct rule was built and scored on the same three datasets; the honest next move is to fix `val_ls_acc_pct>60` *in advance* and run it once on a tabular dataset not used in Steps 7-9, predicting accept/reject **before** looking at test accuracy. That converts an optimistic in-sample number into real evidence.
2. **Cheapen the guard.** It currently costs 50 probe WiSARD trainings; a handful of probes plus the LS mapping may suffice, since the direct signal needs only a percentile, not a correlation.
3. Independently, **why Satimage's fidelity fails** (Step 8's open question — feature count vs class count vs semantics) still points to an a-tuple-aware objective; the guard detects the failure but does not fix it.

*Generated 2026-07-14. Runtime 1052.6s. `src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*