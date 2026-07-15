# Does the binary response rule explain the failure? — Diagnostics (Step 12)

## Motivation (Step 11)

**Step 11** decomposed `Candidate B --(1)--> RAM address-label MI --(2)--> accuracy` and found **link (1) intact in both groups** (+0.900 healthy vs +0.892 failing; the LS mapping improves address MI by **z = +6.44** even where it fails), while **link (2) breaks** (+0.331 vs **-0.038**). That refuted the pairwise-to-tuple mismatch and removed the motivation for an a-tuple-aware objective. It left one untested lead:

> Address-label MI is a **soft, count-based** measure of a RAM's training addresses, but inference here is **binary** (address seen / not seen per class, no counts, no bleaching), votes are shared across discriminators, and `argmax` breaks ties by **lowest class index**. A mapping could make addresses more informative in the MI sense while leaving the binary seen/not-seen pattern — the only thing inference actually uses — unchanged or tied.

This step tests that lead by opening up the response vector:

```
score_c(x) = number of RAMs whose queried address was observed for class c in training
prediction = argmax_c score_c(x)        (numpy argmax: ties -> lowest class index)
```

**Scope.** This diagnoses the **classical binary WiSARD inference rule**. It does **not** validate the SA-QUBO solver or a quantum implementation, and introduces no new objective or optimizer. No general-superiority, quantum-advantage, or hardware claim.

## Setup

- datasets: **LetterRecognition, PenDigits, USPS, OptDigits, Satimage, Spambase, WineQualityWhite**
- 11 cells, 55 splits, seeds [0, 1, 2, 3, 4], **100 random mappings** per split + 1 CandidateB-LS mapping
- classifier: minimal **binary-response** WiSARD (no count, no bleaching), one mapping shared across class discriminators; encoder + Candidate B fit **train-only**; diagnostics on **test** responses (accuracy is a test quantity here by construction — this is a diagnostic of the inference rule, not a model-selection procedure)
- preprocessing, feature/bit capping and the validated `ram_diagnostics` are **imported from the Step-11 module**, so regimes are exactly comparable
- health labels are prior knowledge from Steps 8-11. Following Step 11, **Spambase is listed as a degenerate/weak-model reference**, not as a peer of Satimage — Satimage is the only genuine unexplained failure.
- all mappings feasible: **True**

## Headline: healthy vs failing vs degenerate

| Quantity | healthy | failing (Satimage) | degenerate (Spambase) | reading |
|---|--:|--:|--:|---|
| z(RAM MI) of LS | +6.606 | +8.163 | +4.943 | did addresses improve? [Step 11] |
| z(normalised margin) of LS | +6.199 | +2.190 | +1.494 | did the response margin improve? |
| z(top-score tie frac) of LS | -5.093 | -0.171 | -1.005 | did ties fall? (neg = fewer) |
| z(vote-collision rate) of LS | -4.849 | -2.193 | -1.565 | did vote sharing fall? |
| z(accuracy) of LS | +3.813 | -0.516 | -0.412 | did accuracy improve? |
| corr(RAM MI, margin) | +0.719 | +0.233 | +0.399 | does address info become margin? |
| corr(margin, accuracy) | +0.616 | +0.133 | +0.296 | does margin become accuracy? |
| corr(tie frac, accuracy) | -0.704 | -0.403 | -0.493 | do ties cost accuracy? |
| corr(vote collisions, accuracy) | -0.352 | -0.018 | -0.312 | does sharing cost accuracy? |

## Response pathology profile (CandidateB-LS mapping)

| Quantity | healthy | failing (Satimage) | degenerate (Spambase) |
|---|--:|--:|--:|
| fraction of test samples with a top-score tie | 0.4056 | 0.6015 | 0.8926 |
| mean tie size at the max score | 1.9159 | 2.1311 | 1.8926 |
| fraction all-tied | 0.0000 | 0.0032 | 0.8926 |
| fraction all-zero response | 0.0000 | 0.0000 | 0.0000 |
| fraction zero-margin | 0.4056 | 0.6015 | 0.8926 |
| mean normalised top-2 margin | 0.1520 | 0.0839 | 0.0232 |
| fraction with correct class in the top tie | 0.9496 | 0.9737 | 0.9958 |
| **correct class tied but NOT selected** | 0.2333 | 0.3931 | 0.3808 |
| mean classes voted per RAM event | 9.3615 | 4.7913 | 1.9748 |
| fraction of RAM events voting for >1 class | 0.9101 | 0.9304 | 0.9758 |
| fraction of RAM events voting for 0 classes | 0.0084 | 0.0015 | 0.0009 |
| score concentration max/sum | 0.1905 | 0.2374 | 0.5072 |
| score-vector entropy | 3.4057 | 2.4476 | 0.9968 |
| distinct score values per sample | 6.1686 | 4.3111 | 1.1074 |
| accuracy | 0.7163 | 0.5806 | 0.6151 |
| test gap vs random mean | 0.0716 | -0.0225 | -0.0019 |

## Per-cell

| health | dataset | setting | R | z(ramMI) | z(margin) | z(tie) | z(acc) | tie frac | all-zero | corr(mar,acc) | test gap |
|:--|---|:--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| degenerate-reference | Spambase | T5_a5 | 16 | +5.70 | +1.62 | -1.26 | -0.97 | 0.897 | 0.000 | +0.25 | -0.00 |
| degenerate-reference | Spambase | T5_a10 | 8 | +4.19 | +1.37 | -0.75 | +0.15 | 0.888 | 0.000 | +0.34 | -0.00 |
| failing | Satimage | T5_a5 | 36 | +9.23 | +1.09 | +0.41 | -0.96 | 0.697 | 0.000 | +0.13 | -0.04 |
| failing | Satimage | T5_a10 | 18 | +7.09 | +3.29 | -0.75 | -0.07 | 0.506 | 0.000 | +0.13 | -0.00 |
| healthy | LetterRecognition | T5_a10 | 8 | +7.92 | +9.58 | -10.66 | +8.44 | 0.630 | 0.000 | +0.86 | +0.15 |
| healthy | LetterRecognition | T10_a10 | 16 | +8.16 | +10.36 | -10.85 | +8.42 | 0.422 | 0.000 | +0.87 | +0.18 |
| healthy | OptDigits | T5_a10 | 8 | +5.58 | +4.76 | -2.37 | +2.27 | 0.055 | 0.000 | +0.68 | +0.02 |
| healthy | PenDigits | T5_a5 | 16 | +6.17 | +3.50 | -2.09 | +1.50 | 0.487 | 0.000 | +0.50 | +0.05 |
| healthy | PenDigits | T10_a10 | 16 | +6.80 | +4.69 | -1.67 | +0.61 | 0.098 | 0.000 | +0.38 | +0.01 |
| healthy | USPS | T5_a10 | 8 | +5.02 | +4.30 | -2.91 | +1.65 | 0.740 | 0.000 | +0.41 | +0.03 |
| weak-model-sanity | WineQualityWhite | T5_a5 | 11 | +4.26 | +2.74 | -2.91 | +5.61 | 0.984 | 0.000 | +0.20 | +0.05 |

## The bigger finding: how much accuracy tie-breaking destroys

These diagnostics satisfy an exact identity (verified to ~1e-16; any deviation in the CSVs is 5-dp rounding):

```
accuracy = frac_correct_in_top_tie - frac_correct_tied_not_selected
```

because a correct class holding the unique maximum is always selected — the only way to hold the max and still lose is to lose the tie-break. So **`frac_correct_in_top_tie` is exactly the accuracy an *oracle* tie-breaker would achieve**, and the gap to actual accuracy is precisely what `argmax`'s lowest-class-index rule throws away.

| health | dataset | accuracy | oracle tie-break ceiling | accuracy lost to ties |
|:--|---|--:|--:|--:|
| degenerate-reference | Spambase | 0.615 | 0.996 | **+0.381** |
| failing | Satimage | 0.581 | 0.974 | **+0.393** |
| healthy | LetterRecognition | 0.606 | 0.936 | **+0.331** |
| healthy | OptDigits | 0.937 | 0.960 | **+0.023** |
| healthy | PenDigits | 0.830 | 0.989 | **+0.159** |
| healthy | USPS | 0.490 | 0.886 | **+0.396** |
| weak-model-sanity | WineQualityWhite | 0.112 | 0.983 | **+0.871** |

The binary response therefore **identifies the correct class among the top scorers the overwhelming majority of the time** — and then discards it by breaking the tie on class index. This is large in *every* regime, healthy ones included (e.g. USPS loses 0.396), so it is a property of the minimal binary rule itself, not something specific to the failing datasets.

**Read this as an upper bound, not a promise.** An oracle tie-breaker needs the true label, so this is the ceiling for *any* tie-breaking rule, not accuracy a real mechanism (counts, bleaching — both deliberately omitted from this minimal WiSARD) would actually reach. What it does establish is *where the headroom lives*: in tie resolution, not in the bit-to-RAM assignment.

## Diagnosis

- **Addresses improve in both groups** (z(RAM MI): healthy +6.61, failing +8.16) — reconfirming Step 11 on this grid.
- **The address gain does NOT reach the binary margin in the failing regime**: z(normalised margin) = +6.20 (healthy) vs +2.19 (failing). This is exactly the Step-11 lead, and it is **supported**: more informative addresses do not become a larger binary response margin there.
- corr(margin, accuracy) = +0.616 (healthy) vs +0.133 (failing): even the margin does not track accuracy in the failing regime, so the break is **not** localised at the margin either.
- **The cleanest discriminator is ties.** z(tie fraction) of the LS mapping = **-5.09** (healthy) vs **-0.17** (failing). In healthy regimes Candidate B substantially *reduces* top-score ties; in the failing regime it does not move them at all — despite improving addresses **more** there (z(RAM MI) +8.16 vs +6.61). Since ties do cost accuracy in the failing regime (corr(tie, acc) = -0.403), failing to reduce them is a sufficient account of why the address gain buys nothing.
- The translation step itself is where it breaks: corr(RAM MI, margin) = **+0.719** (healthy) vs **+0.233** (failing). Address information converts into binary response margin in healthy regimes and largely fails to in the failing one.

### Is Spambase degenerate under the binary rule?

Spambase (LS mapping): all-zero responses 0.0000, all-tied 0.8926, tie fraction 0.8926, distinct score values per sample 1.11, vote-collision rate 0.9758, mean classes voted per RAM 1.975.

**Yes — the response is degenerate**, consistent with Step 11's reclassification of Spambase as a weak-model regime rather than a genuine objective failure.

### Verdict on the binary-response hypothesis

**Partly supported.** The address gain does not reach the margin in the failing regime — the pathology the lead predicted. But the margin itself is also a weak predictor of accuracy there, so 'fix the margin' does not follow cleanly; the response measures localise the break without yet identifying a fix.

## Limitations

- **Diagnostic, not causal.** Associations across mappings within cells; no intervention was run, so 'explains' means 'is consistent with and localises', not 'proven'.
- Response diagnostics are measured on the **test** split by construction (they describe the inference rule's behaviour). Nothing here is used to select a mapping or tune anything, so it creates no leakage into any earlier step's protocol — but these numbers are **not** available to a deployable rule.
- The genuine failure still rests on **Satimage alone** (Step 11 reclassified Spambase as degenerate), so n=1 for the phenomenon of interest.
- Classical only; **does not validate the SA-QUBO route** or any quantum implementation.
- The oracle tie-break ceiling is an **upper bound** requiring the true label; it measures headroom, not achievable accuracy.

## Next recommended step

The evidence has shifted the problem away from the assignment objective entirely:

1. **Test a tie-resolving inference rule** (count response and/or bleaching — both deliberately omitted from this minimal WiSARD) on the *existing* mappings, and measure how much of the oracle ceiling it recovers. This is the highest-value next experiment: the headroom above dwarfs every assignment-objective effect measured in Steps 3-11 (tens of accuracy points vs a few). It changes no objective and reuses everything already built.
2. **Then re-ask the Step-7/8 question under that rule.** Candidate B's usefulness was measured against a classifier whose accuracy is dominated by arbitrary tie-breaking; the healthy/failing split itself may not survive a rule that resolves ties, since it is partly a story about which mappings happen to break ties favourably. Until then, treat the Steps 7-11 rankings as conditional on the binary rule.
3. **Do not** build an a-tuple-aware objective (Step 11 removed its motivation) and do not further tune the assignment objective until (1) is settled.
4. The QUBO/annealing route remains a separate, later question (Step 6).

*Generated 2026-07-15. Runtime 317.3s. `src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*