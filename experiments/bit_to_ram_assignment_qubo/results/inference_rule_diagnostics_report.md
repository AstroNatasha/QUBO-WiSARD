# Was binary argmax suppressing accuracy? — Inference-rule diagnostics (Step 13)

## Motivation (Step 12)

**Step 12** established an exact identity (verified to ~1e-16):

```
accuracy = frac_correct_in_top_tie - frac_correct_tied_not_selected
```

A correct class holding the *unique* maximum is always selected, so the only way to hold the max and lose is to lose the tie-break. Hence **`frac_correct_in_top_tie` is exactly the accuracy an oracle tie-breaker would reach** — and against it the minimal binary rule discards 0.16-0.87 accuracy in **every** regime (Satimage 0.393, USPS 0.396, Letter 0.331, Wine 0.871), far more than any assignment-objective effect in Steps 3-11. Step 12 also showed the address gain never reaches the response in Satimage (z(tie frac) -0.17 vs healthy -5.09) and that Spambase is degenerate (89% all-tied). This step tests whether **real, non-oracle** rules recover that headroom — and whether CandidateB-LS survives once inference is no longer dominated by arbitrary tie-breaking.

## Framing (important)

This is an **inference diagnostic**. Count response and bleaching-like tie resolution are tested here *specifically* to diagnose whether the previous binary-response protocol was dominated by arbitrary tie-breaking. Accordingly:

- **`binary_argmax` is the intact baseline** and reproduces Steps 3-12 exactly (asserted against `MinimalWiSARD.predict`).
- **Rules 2-7 are DIAGNOSTIC VARIANTS. They are NOT proposed as the final protocol** and no claim is made that they replace it.
- `src/qubo_wizard/` is untouched; `wisard_assignment_eval.py` is also untouched (Steps 3-12 depend on it) — count memory is built in this script and every rule is derived from one count tensor, so all rules see identical mappings/splits.

**Scope.** This diagnoses **classical WiSARD inference**. It does **not** validate the SA-QUBO solver or any quantum-compatible implementation. No final-inference-method, general-superiority, quantum-advantage or hardware claim.

## Setup

- datasets: **LetterRecognition, PenDigits, USPS, OptDigits, Satimage, Spambase, WineQualityWhite**
- 11 cells x 5 seeds [0, 1, 2, 3, 4] x 7 rules = 385 rows; **100 random mappings** per split + 1 CandidateB-LS
- encoder + Candidate B + count memory fit **train-only**; test labels used for evaluation only; all rules share identical mappings, splits and encodings
- all mappings feasible: **True**

## Rule comparison (averaged over all cells)

| Rule | kind | LS acc | gain vs baseline | random acc | tie-break loss | tie frac | CandB beats rand mean | avg pct-rank |
|---|:--|--:|--:|--:|--:|--:|:--:|--:|
| `binary_argmax` | baseline (Steps 3-12) | 0.6183 | **+0.0000** | 0.5790 | 0.3471 | 0.5823 | 38/55 | 70.2364 |
| `binary_expected_tie` | diagnostic variant | 0.6179 | **-0.0003** | 0.5715 | 0.3471 | 0.5823 | 49/55 | 85.3091 |
| `binary_prior_tie` | diagnostic variant | 0.6872 | **+0.0689** | 0.6492 | 0.2782 | 0.5823 | 42/55 | 72.6 |
| `count_raw` | diagnostic variant | 0.6516 | **+0.0334** | 0.6515 | 0.0004 | 0.0013 | 38/55 | 52.4182 |
| `count_norm` | diagnostic variant | 0.6705 | **+0.0522** | 0.6738 | 0.0000 | 0.0000 | 36/55 | 61.8182 |
| `count_log` | diagnostic variant | 0.7702 | **+0.1519** | 0.7574 | 0.0000 | 0.0000 | 48/55 | 85.9273 |
| `bleaching` | diagnostic variant | 0.7930 | **+0.1747** | 0.7713 | 0.0565 | 0.1398 | 46/55 | 79.1455 |

`gain vs baseline` is the CandidateB-LS accuracy change relative to `binary_argmax` on the *same* mapping. `binary_expected_tie` is not a usable rule — it is the exact expectation under random tie-breaking, included to isolate how much the *deterministic class-index* choice costs by itself.

## Was binary argmax suppressing accuracy? Yes — but not for the reason Step 12 implied

- **Accuracy was being suppressed, substantially**: the best non-oracle rule (**`bleaching`**) reaches 0.7930 vs the baseline's 0.6183 — **+0.1747** on the *same mappings* — and collapses tie-break loss from 0.3471 to 0.0565 (tie fraction 0.5823 -> 0.1398).

- **But the tie-break *choice* was not the culprit.** `binary_expected_tie` — the exact expectation under *uniform random* tie-breaking — scores **-0.0003** relative to the baseline on identical scores. Breaking ties at random is therefore **no better than** the deterministic lowest-class-index rule. Step 12 framed the loss as accuracy 'discarded by breaking the tie on class index'; that framing is **wrong in its mechanism**. The arbitration is not biased — the **binary quantization itself** destroys the information needed to resolve the tie at all.

- **The loss is recovered by adding information, not by arbitrating better.** Using only the training prior to break ties — no counts whatsoever — already gains **+0.0689**. Restoring the counts the binary rule threw away gains **+0.1747**, i.e. **50%** of the 0.3471 oracle headroom Step 12 identified. The Step-12 oracle ceiling behaved exactly as flagged there: an upper bound, roughly half of which real rules reach.

## Does CandidateB-LS survive better inference?

This is the question that matters for Steps 7-11, whose rankings were all measured under the binary rule.

| health | rule | LS acc | gap vs random mean | beats random mean | avg pct-rank |
|:--|---|--:|--:|:--:|--:|
| healthy | `binary_argmax` | 0.7163 | +0.0716 | 27/30 | 89.8667 |
| healthy | `binary_expected_tie` | 0.7071 | +0.0798 | 30/30 | 97.9667 |
| healthy | `binary_prior_tie` | 0.7415 | +0.0698 | 29/30 | 92.3 |
| healthy | `count_raw` | 0.6616 | -0.0096 | 18/30 | 56.2667 |
| healthy | `count_norm` | 0.6680 | -0.0086 | 18/30 | 55.6 |
| healthy | `count_log` | 0.8435 | +0.0196 | 28/30 | 93.6667 |
| healthy | `bleaching` | 0.8582 | +0.0309 | 29/30 | 92.0667 |
| failing | `binary_argmax` | 0.5807 | -0.0224 | 3/10 | 34.0 |
| failing | `binary_expected_tie` | 0.6027 | +0.0010 | 5/10 | 53.0 |
| failing | `binary_prior_tie` | 0.7119 | -0.0001 | 5/10 | 49.1 |
| failing | `count_raw` | 0.7678 | +0.0297 | 10/10 | 99.7 |
| failing | `count_norm` | 0.8190 | +0.0252 | 10/10 | 98.3 |
| failing | `count_log` | 0.8318 | +0.0075 | 10/10 | 94.7 |
| failing | `bleaching` | 0.8442 | +0.0028 | 6/10 | 58.4 |
| degenerate-reference | `binary_argmax` | 0.6150 | -0.0019 | 3/10 | 32.7 |
| degenerate-reference | `binary_expected_tie` | 0.5495 | +0.0028 | 9/10 | 72.3 |
| degenerate-reference | `binary_prior_tie` | 0.6150 | -0.0019 | 3/10 | 32.7 |
| degenerate-reference | `count_raw` | 0.6057 | +0.0002 | 10/10 | 19.8 |
| degenerate-reference | `count_norm` | 0.6906 | -0.0167 | 5/10 | 51.3 |
| degenerate-reference | `count_log` | 0.6432 | +0.0004 | 5/10 | 47.0 |
| degenerate-reference | `bleaching` | 0.7089 | +0.0035 | 6/10 | 53.7 |
| weak-model-sanity | `binary_argmax` | 0.1121 | +0.0513 | 5/5 | 100.0 |
| weak-model-sanity | `binary_expected_tie` | 0.2501 | +0.0238 | 5/5 | 100.0 |
| weak-model-sanity | `binary_prior_tie` | 0.4566 | +0.0033 | 5/5 | 81.2 |
| weak-model-sanity | `count_raw` | 0.4512 | -0.0000 | 0/5 | 0.0 |
| weak-model-sanity | `count_norm` | 0.3485 | -0.0017 | 3/5 | 47.2 |
| weak-model-sanity | `count_log` | 0.4610 | +0.0073 | 5/5 | 99.8 |
| weak-model-sanity | `bleaching` | 0.4678 | +0.0406 | 5/5 | 94.0 |

- **Healthy regimes: the advantage shrinks sharply.** CandidateB-LS's gap vs random mean is **+0.0716** under the binary baseline (beats mean 27/30), but under count-aware rules: `count_raw` -0.0096 (18/30), `count_norm` -0.0086 (18/30), `count_log` +0.0196 (28/30), `bleaching` +0.0309 (29/30).
- Under `count_raw`, `count_norm` the advantage **disappears entirely** (gap <= 0, beats-mean near chance). Under `count_log`/`bleaching` it survives but at roughly a third of its former size.
- **Implication for Steps 7-11:** a large part of what was measured there as an *assignment* effect was really the mapping helping the **binary rule** break ties favourably. Once inference uses the counts, most of that edge is gone. Those rankings must be read as **conditional on the binary rule**.

## Satimage: does better inference rescue it?

| rule | accuracy | gap vs random mean | beats random mean | pct-rank |
|---|--:|--:|:--:|--:|
| `binary_argmax` | 0.5807 | -0.0224 | 3/10 | 34.0 |
| `count_raw` | 0.7678 | +0.0297 | 10/10 | 99.7 |
| `count_norm` | 0.8190 | +0.0252 | 10/10 | 98.3 |
| `count_log` | 0.8318 | +0.0075 | 10/10 | 94.7 |
| `bleaching` | 0.8442 | +0.0028 | 6/10 | 58.4 |

**Resolved.** Under the binary rule Candidate B was harmful on Satimage (gap -0.0224, beats mean 3/10, pct-rank 34.0). Under **3 of the 4 count-aware rules it beats the random mean in **10/10 splits** at percentile-ranks 94-100, and Satimage's accuracy itself rises from 0.581 to 0.844. **Satimage's failure was a binary-response pathology, not a property of the assignment objective.** The absolute gaps are modest (+0.01 to +0.03), so the claim is that Candidate B stops being *harmful* and becomes *reliably positive* there — not that it becomes a large effect. This closes the question Steps 8-12 chased.

### The healthy/failing split inverts

Under the binary rule, Satimage was *the* failing regime and Letter/PenDigits/USPS/OptDigits were healthy. Under count-aware inference, Satimage becomes the **most reliable** case (10/10, pct-rank ~99) while the healthy group's advantage collapses toward chance under raw/normalised counts. The healthy-vs-failing taxonomy built across Steps 8-12 — and the guard of Steps 9-10 that predicts it — is therefore substantially **an artifact of the binary inference rule**, not a property of the datasets. This is the most consequential finding of this step.

## Spambase: still degenerate?

- accuracy 0.6150 (baseline) -> 0.7089 (`bleaching`); tie fraction 0.8926 -> 0.5743.
- **Count information recovers a real classifier** on Spambase: the near-total ties (89% all-tied under the binary rule, Step 12) break up and accuracy moves meaningfully above its ~0.606 majority baseline. Its Step-11/12 'degeneracy' was substantially a property of the **binary rule**, not of the data — a second revision to the Steps 11-12 picture.
- Candidate B itself still does **not** help Spambase (gap +0.0035, beats mean 6/10): better inference raises the model, but the assignment objective adds nothing there.

## What this means for Steps 3-12

Every accuracy number in Steps 3-12 was produced under the binary rule, which this step shows was discarding ~50% of a large recoverable headroom and, worse, **distorting the comparison between mappings**. Concretely:

- The Steps 7-11 'Candidate B beats random' effects are **partly a binary-rule artifact** — they shrink to roughly a third (healthy regimes) or vanish (raw/normalised counts) under count-aware inference.
- The **healthy/failing taxonomy inverts**: the one genuine failure (Satimage) becomes the most reliable case.
- The **Steps 9-10 guard** predicts a failure mode that is largely an artifact of the binary rule. Its prospective success in Step 10 stands as reported, but what it predicts is 'this mapping will not break binary ties favourably', not a property of the objective.

None of this invalidates the earlier measurements *as measurements*; it changes what they are measurements **of**. They remain valid conditional on the binary rule, which is the protocol of the paper as it stands.

## Next recommended step

1. **Decide the protocol question first** (a decision, not an experiment): is the minimal binary-response WiSARD the intended model, or an artifact of this branch's simplification? Everything downstream depends on it. This step does **not** settle it — count memory changes the storage/hardware profile, which matters for the paper's compression framing and is not evaluated here.
2. **If a count-aware rule is adopted**, re-run the Step-7/8 assignment comparison under it before any further objective work: the current evidence says Candidate B's advantage is much smaller than Steps 7-11 suggested, and the regime taxonomy is different. Everything from Step 8 onward would need re-basing.
3. **If the binary rule is retained**, then Steps 7-11 stand as-is, but they should be reported explicitly as conditional on an inference rule that forfeits ~50% of reachable accuracy — and the Satimage 'failure' should be described as a binary-rule pathology rather than an objective failure.
4. Do not resume assignment-objective work (a-tuple-aware or otherwise) until (1) is settled — the inference effect is roughly 5x larger than any assignment effect measured so far.
5. The QUBO/annealing route remains a separate, later question (Step 6).

## Limitations

- **Diagnostic only.** Rules 2-7 are not proposed as a final protocol; the binary baseline remains the protocol of Steps 3-12 until a separate decision is made.
- The bleaching rule is a **simple diagnostic**, not a canonical implementation (threshold capped at h=64; fallback fraction reported).
- Count memory changes the model's storage/hardware profile; nothing here evaluates that cost, which matters for the paper's compression framing.
- Classical only; **does not validate the SA-QUBO route** or any quantum implementation. Five splits per cell; genuine objective failure still rests on Satimage alone (Step 11).

*Generated 2026-07-15. Runtime 486.9s. `src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*