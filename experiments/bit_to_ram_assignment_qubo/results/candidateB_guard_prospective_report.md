# Prospective test of the Candidate B validation guard (Step 10)

## This is a prospective test

The guard **`accept_candidateB <=> val_ls_acc_pct > 60`** was **fixed in advance** (Step-9 result, Step-10 brief) and is **not tuned here**. The script is staged so the ordering is auditable: the validation stage computes every accept/reject decision, those decisions are **frozen to `candidateB_guard_prospective_predictions.json` (43 accept / 17 reject, written 2026-07-15 10:15:54)**, and only then is the test set evaluated. Test labels are never used by the guard.

**Why this step exists.** Step 9's guard was built *and* scored on the same three datasets (PenDigits, Letter, Satimage), its threshold chosen after seeing their behaviour, and only **one** of them exhibited the failure mode — so its reported coverage/precision were optimistic and rested on n=1 for the phenomenon the guard is meant to catch. This step re-tests it on datasets the guard has never seen.

**Scope.** This tests a validation-based trust rule for a **classical** CandidateB-LS assignment heuristic. It does **not** validate the current SA-QUBO solver or any quantum implementation. No final-method, general-superiority, quantum-advantage, or hardware claim.

## Unseen datasets used

Steps 7-9 used PenDigits, Letter Recognition and Satimage. None of those appear here. No MNIST/EMNIST is used anywhere.

- **OptDigits** — OpenML 'optdigits' v1 (UCI Optical Recognition of Handwritten Digits; 8x8 pixel counts). Distinct from PenDigits (pen trajectories). sklearn's load_digits is a 1797-sample subset of this UCI data but was never used in Steps 7-9 (PenDigits was always available), so this dataset is unseen by the guard.
  - 5620 samples, 10 classes, 64 raw features -> capped to 16 (train-only top-variance in min-max-normalised space)
- **Spambase** — OpenML 'spambase' v1 (UCI Spambase; email word/char frequency statistics, binary). Non-image domain.
  - 4601 samples, 2 classes, 57 raw features -> capped to 16 (train-only top-variance in min-max-normalised space)
- **USPS** — OpenML 'usps' v1 (16x16 grayscale handwritten digits; distinct dataset from MNIST/EMNIST and from PenDigits). NOTE: OpenML flags v1 as inactive.
  - 9298 samples, 10 classes, 256 raw features -> capped to 16 (train-only top-variance in min-max-normalised space)
- **WineQualityWhite** — OpenML 'wine-quality-white' v1 (UCI Wine Quality, white); ordinal quality labels, 11 physicochemical features. Classes with <30 samples dropped for nested stratification.
  - 4873 samples, 5 classes, 11 raw features -> capped to 16 (train-only top-variance in min-max-normalised space); 2 rare class(es) (<30 samples) dropped

## Protocol

```
outer split (seed s, stratified, 25% test)  ->  train_outer | test
inner split (seed 1000+s, stratified, 25%)  ->  train_inner | validation

PHASE 1  feature cap + encoder + Candidate B fit on train_inner ONLY
         50 probe random mappings + CandidateB-LS, WiSARD trained on train_inner
         accuracy on validation -> val_ls_acc_pct -> accept = val_ls_acc_pct > 60
PHASE 2  predictions frozen to predictions.json   <-- no test data touched yet
PHASE 3  refit feature cap + encoder + Candidate B on the FULL train_outer;
         100 random mappings + CandidateB-LS; WiSARD on train_outer; accuracy on test
PHASE 4  join predictions with outcomes; score the guard
```

- outer split seeds [0, 1, 2, 3, 4]; probe random mappings **50**/split; final random mappings **100**/split; 60 evaluated splits
- classifier: minimal binary-response WiSARD (no count, no bleaching), one mapping shared across class discriminators; optimizer: CandidateB ClassRewardOnly local search (no SA-QUBO)
- all mappings feasible: **True** (asserted per mapping)

## Per-cell results (guard decision vs test outcome)

| Dataset | setting | d_eff | R | val_ls_acc_pct | accepted | test gap vs mean | test pct-rank | beat mean | beat best |
|---|:--:|--:|--:|--:|:--:|--:|--:|:--:|:--:|
| OptDigits | T10_a10 | 160 | 16 | 84.4 | 4/5 | +0.0125 | 98.8 | 5/5 | 2/5 |
| OptDigits | T5_a10 | 80 | 8 | 98.8 | 5/5 | +0.0196 | 98.2 | 5/5 | 1/5 |
| OptDigits | T5_a5 | 80 | 16 | 97.2 | 5/5 | +0.0433 | 91.0 | 5/5 | 0/5 |
| Spambase | T10_a10 | 160 | 16 | 28.0 | 0/5 | -0.0029 | 36.0 | 1/5 | 0/5 |
| Spambase | T5_a10 | 80 | 8 | 18.4 | 0/5 | -0.0006 | 48.6 | 3/5 | 0/5 |
| Spambase | T5_a5 | 80 | 16 | 50.8 | 1/5 | -0.0032 | 16.8 | 0/5 | 0/5 |
| USPS | T10_a10 | 160 | 16 | 84.0 | 5/5 | +0.0248 | 89.0 | 5/5 | 1/5 |
| USPS | T5_a10 | 80 | 8 | 86.4 | 5/5 | +0.0270 | 90.2 | 5/5 | 0/5 |
| USPS | T5_a5 | 80 | 16 | 60.0 | 3/5 | +0.0139 | 77.2 | 4/5 | 0/5 |
| WineQualityWhite | T10_a10 | 110 | 11 | 99.6 | 5/5 | +0.0946 | 100.0 | 5/5 | 5/5 |
| WineQualityWhite | T10_a5 | 110 | 22 | 96.4 | 5/5 | +0.0424 | 99.2 | 5/5 | 3/5 |
| WineQualityWhite | T5_a5 | 55 | 11 | 97.6 | 5/5 | +0.0514 | 100.0 | 5/5 | 5/5 |

## Guard evaluation (primary target: beat the random **mean**)

- **coverage**: 43/60 accepted (71.7%)
- **precision** (accepted that beat random mean on test): **97.7%**
- precision against the stricter random-**best** target: 39.5%
- **false accepts** (accepted but failed to beat random mean): **1**
- **false rejects** (rejected but would have beaten random mean): **6**
- mean test gap — accepted: **+0.0376** | rejected: **-0.0002**
- mean test percentile-rank — accepted: 92.7907 | rejected: 43.2353
- **baseline** (accept everything): 80.0% of all splits beat the random mean regardless of the guard. A guard is only informative if it separates outcomes relative to this.

### Per dataset

| Dataset | accepted | precision | false accepts | false rejects | gap (accepted) | gap (rejected) | base rate |
|---|--:|--:|--:|--:|--:|--:|--:|
| OptDigits | 14/15 | 100.0% | 0 | 1 | 0.0263 | 0.0087 | 100.0% |
| Spambase | 1/15 | 0.0% | 1 | 4 | -0.0048 | -0.0021 | 26.7% |
| USPS | 13/15 | 100.0% | 0 | 1 | 0.0241 | 0.0081 | 93.3% |
| WineQualityWhite | 15/15 | 100.0% | 0 | 0 | 0.0628 | n/a | 100.0% |

## Interpretation (cautious)

- **The pre-declared guard generalized to unseen data.** It accepted 43/60 splits at 97.7% precision (baseline 80.0%), and the splits it rejected had a clearly worse mean test gap (-0.0002 vs +0.0376).

- **OptDigits**: Candidate B beat the random mean in 15/15 splits (mean gap +0.0251); guard accepted 14/15.
- **Spambase**: Candidate B beat the random mean in 4/15 splits (mean gap -0.0022); guard accepted 1/15.
- **USPS**: Candidate B beat the random mean in 14/15 splits (mean gap +0.0219); guard accepted 13/15.
- **WineQualityWhite**: Candidate B beat the random mean in 15/15 splits (mean gap +0.0628); guard accepted 15/15.

### The decisive result: an independent second failure was caught in advance

**Spambase** turned out to be a genuinely failing regime — Candidate B's mean test gap is **-0.0022** and it beats the random mean in only 4/15 splits (base rate 26.7%). **The guard rejected 14/15 of its splits — a prediction registered before any test label was read.**

This is what Step 9 could not provide. There, the only failing regime (Satimage) was the same one the guard had been built on, so 'the guard detects failures' rested on n=1 and was in-sample. Here an **independent, unseen** failing regime appeared and the pre-declared rule caught it. That is the substantive evidence this step was run to obtain.

### Where the guard adds nothing (and why the headline overstates it)

- On **OptDigits** (base rate 100.0%), **USPS** (base rate 93.3%), **WineQualityWhite** (base rate 100.0%), Candidate B almost always works anyway, so there is nothing for a guard to improve; accepting everything would score just as well. **The guard's entire value here is the Spambase-style rejection.** The overall 97.7% vs 80.0% headline is driven by that one dataset, not by broad discrimination.
- Consistent with Steps 8-9, the guard works at the **regime level**, not the split level: within a healthy dataset it cannot pick which individual splits will win, and it produced **6 false rejects** overall.
- Of those false rejects, 4 are inside Spambase, i.e. marginal wins inside a regime whose mean gap is negative — cheap mistakes. The remaining 2 discard genuinely useful splits.

### Sanity check: absolute accuracy vs the trivial baseline

- **WineQualityWhite**: CandidateB-LS test accuracy averages **0.1565**, which is *below* the majority-class baseline of **0.4511**. The guard's verdict there is still correct in its own terms — Candidate B does beat random *mappings* — but this is a comparison **between two poor models**, and it should not be read as Candidate B being useful on this dataset. The minimal binary-response WiSARD (no count, no bleaching) is simply a weak classifier on this task.

## Limitations

- Classical local search only; **this does not validate the SA-QUBO route** or any quantum implementation.
- Wide datasets are capped to 16 features, so these are *reduced* versions; conclusions are about the guard, not about achievable accuracy on the full datasets.
- Five outer splits per cell; percentile ranks from 100 random mappings; pairwise MI ignores higher-order a-tuple interactions.
- The failure evidence still rests on **one** unseen failing dataset (Spambase) — now independent of the guard's construction, which is the point, but n=1 again for this step. Two datasets have now failed across Steps 7-10 (Satimage, Spambase); a third would strengthen the pattern.
- The guard's threshold (60) was chosen in Step 9 on other data and deliberately not retuned here, so this test is honest — but it is a test of *that one threshold*, not evidence that 60 is optimal.

## Next recommended step

The guard now has prospective support, so the open problem moves back to the objective itself:

1. **Why does pairwise MI fail on some datasets?** Two independent failing regimes (Satimage, Spambase) are now available to compare against the healthy ones — enough to start separating candidate explanations (feature semantics vs class structure vs higher-order interactions the pairwise score cannot see). The guard *detects* these regimes but does not *fix* them; an **a-tuple-aware objective** is the natural candidate.
2. **Cheapen the guard** — it costs 50 probe WiSARD trainings per setting for what is only a percentile; far fewer probes may suffice.
3. The QUBO/annealing route remains a separate, later question and would need a better constrained formulation regardless (Step 6).

*Generated 2026-07-15. Runtime 505.8s. `src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*