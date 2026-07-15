# Why does Candidate B fail on some regimes? — Diagnostics (Step 11)

## Motivation (Steps 8-10)

**Step 8** established that Candidate B helps exactly to the extent that its pairwise score tracks accuracy in a regime (corr(fidelity, usefulness) = +0.94), and that this is a dataset property. **Step 9** built a validation-only guard (`val_ls_acc_pct > 60`). **Step 10** showed that guard generalizes prospectively: it flagged **Spambase** as failing before any test label was read, and Spambase did fail. So we can now *predict* the failure — but the guard neither **explains** nor **fixes** it. This step diagnoses the mechanism. Healthy regimes: **Letter, PenDigits, USPS, OptDigits**. Failing: **Satimage, Spambase**. (Health labels are prior knowledge from Steps 8-10, not fitted here.)

**Scope.** This step diagnoses the **classical** objective and introduces **no new optimizer or objective**. It does **not** validate the SA-QUBO solver or a quantum implementation. No general-superiority, quantum-advantage, or hardware claim.

## Method: decompose the chain, don't just correlate its ends

A WiSARD RAM never reads bit *pairs* — it reads an `a`-bit **address**. Candidate B scores pairs. So the objective can only work if pair quality implies address quality, and address quality implies accuracy:

```
   Candidate B pair score --(1)--> RAM address-label MI --(2)--> accuracy
                          \_____________(0)__________________/

   (0) corr(cB, accuracy)     proxy fidelity           [the Step-8 quantity]
   (1) corr(cB, RAM MI)       pairwise-to-tuple alignment
   (2) corr(RAM MI, accuracy) tuple-to-accuracy relevance
```

Link (0) alone cannot distinguish two very different failures: **(1) broken** means pairwise MI does not capture what the full address does — a genuine *pairwise-to-tuple mismatch*, which would motivate an a-tuple-aware objective; **(1) fine but (2) broken** means address-label MI is not what drives accuracy in that regime, and an a-tuple-aware objective would **not** help. All correlations are computed **within** a single dataset/setting/split across its 100 random mappings, so none of them is exposed to the cross-dataset pooling confound that Steps 5 and 8 both hit.

## Setup

- datasets: **LetterRecognition, PenDigits, USPS, OptDigits, Satimage, Spambase, WineQualityWhite**
- 20 cells, 100 splits, seeds [0, 1, 2, 3, 4], **100 random mappings** per split + 1 CandidateB-LS mapping
- classifier: minimal binary-response WiSARD (no count, no bleaching), one mapping shared across class discriminators; encoder + Candidate B fit **train-only**; accuracy on test only; RAM diagnostics computed on a train subsample
- **Satimage keeps all 36 features** (d_eff=180) exactly as in Steps 8-9 where it failed; capping it to 16 would change the regime and break comparability. USPS/OptDigits/Spambase keep the Step-10 cap of 16 features.
- all mappings feasible: **True**

## Validity check: are the failures actually reproduced here?

A diagnosis is only meaningful if the thing being diagnosed is present in *this* run. Test gap vs random mean per cell:

- **healthy**: LetterRecognition T5_a5 +0.0878, LetterRecognition T5_a10 +0.1539, LetterRecognition T10_a10 +0.1757, OptDigits T5_a5 +0.0433, OptDigits T5_a10 +0.0196, OptDigits T10_a10 +0.0125, PenDigits T5_a5 +0.0456, PenDigits T5_a10 +0.0301, PenDigits T10_a10 +0.0079, USPS T5_a5 +0.0139, USPS T5_a10 +0.0270, USPS T10_a10 +0.0248
- **failing**: Satimage T5_a5 -0.0431, Satimage T5_a10 -0.0018, Spambase T5_a5 -0.0032, Spambase T5_a10 -0.0006, Spambase T10_a10 -0.0029
- **weak-model-sanity**: WineQualityWhite T5_a5 +0.0514, WineQualityWhite T10_a5 +0.0424, WineQualityWhite T10_a10 +0.0946

Every failing cell reproduces a non-positive gap (5/5) and every healthy cell a positive one (12/12), matching Steps 8 and 10 (Satimage T5_a5 reproduces its -0.0431 exactly). The diagnosis below therefore rests on a faithful reproduction, not a different regime.

## Headline: healthy vs failing

| Quantity | healthy | failing | reading |
|---|--:|--:|---|
| (0) corr(cB, accuracy) | +0.279 | -0.036 | proxy fidelity |
| (1) corr(cB, RAM MI) | +0.900 | +0.892 | does optimizing pairs improve addresses? |
| (2) corr(RAM MI, accuracy) | +0.331 | -0.038 | do better addresses mean accuracy? |
| z(cB) of LS | +7.620 | +8.413 | how hard the objective was pushed |
| z(RAM MI) of LS | +6.793 | +6.440 | did addresses actually improve? |
| z(address purity) of LS | +6.247 | +4.146 | did address purity improve? |
| z(shared-address frac) of LS | -2.507 | -1.796 | did class collisions fall? (neg = fewer) |
| z(accuracy) of LS | +3.050 | -0.453 | did accuracy improve? |
| test gap vs random mean | +0.053 | -0.010 | the outcome |

## Per-cell diagnostics

| health | dataset | setting | R | (0) cB→acc | (1) cB→ramMI | (2) ramMI→acc | z(cB) | z(ramMI) | z(purity) | z(acc) | test gap |
|:--|---|:--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| failing | Satimage | T5_a5 | 36 | -0.190 | +0.900 | -0.181 | +9.136 | +9.232 | +8.816 | -0.965 | -0.043 |
| failing | Satimage | T5_a10 | 18 | +0.037 | +0.829 | -0.005 | +6.679 | +7.094 | +5.862 | -0.066 | -0.002 |
| failing | Spambase | T5_a5 | 16 | -0.036 | +0.959 | -0.032 | +7.575 | +5.700 | +3.022 | -0.972 | -0.003 |
| failing | Spambase | T5_a10 | 8 | -0.014 | +0.862 | +0.000 | +8.273 | +4.186 | +0.859 | +0.147 | -0.001 |
| failing | Spambase | T10_a10 | 16 | +0.024 | +0.909 | +0.028 | +10.402 | +5.989 | +2.169 | -0.407 | -0.003 |
| healthy | LetterRecognition | T5_a5 | 16 | +0.383 | +0.950 | +0.353 | +11.298 | +9.074 | +5.462 | +5.582 | +0.088 |
| healthy | LetterRecognition | T5_a10 | 8 | +0.343 | +0.898 | +0.359 | +11.349 | +7.916 | +7.565 | +8.436 | +0.154 |
| healthy | LetterRecognition | T10_a10 | 16 | +0.463 | +0.918 | +0.491 | +12.671 | +8.158 | +8.984 | +8.418 | +0.176 |
| healthy | OptDigits | T5_a5 | 16 | +0.443 | +0.958 | +0.499 | +6.544 | +6.589 | +6.383 | +1.480 | +0.043 |
| healthy | OptDigits | T5_a10 | 8 | +0.595 | +0.924 | +0.629 | +5.757 | +5.576 | +5.871 | +2.269 | +0.020 |
| healthy | OptDigits | T10_a10 | 16 | +0.324 | +0.924 | +0.367 | +7.656 | +7.502 | +7.246 | +2.462 | +0.013 |
| healthy | PenDigits | T5_a5 | 16 | +0.161 | +0.939 | +0.194 | +6.858 | +6.167 | +5.515 | +1.503 | +0.046 |
| healthy | PenDigits | T5_a10 | 8 | +0.028 | +0.864 | +0.098 | +5.421 | +3.975 | +3.855 | +1.634 | +0.030 |
| healthy | PenDigits | T10_a10 | 16 | +0.150 | +0.866 | +0.262 | +7.805 | +6.796 | +6.271 | +0.608 | +0.008 |
| healthy | USPS | T5_a5 | 16 | +0.198 | +0.916 | +0.218 | +5.516 | +6.349 | +5.914 | +0.778 | +0.014 |
| healthy | USPS | T5_a10 | 8 | +0.148 | +0.868 | +0.278 | +4.008 | +5.021 | +4.564 | +1.647 | +0.027 |
| healthy | USPS | T10_a10 | 16 | +0.108 | +0.769 | +0.224 | +6.551 | +8.393 | +7.338 | +1.787 | +0.025 |
| weak-model-sanity | WineQualityWhite | T5_a5 | 11 | +0.030 | +0.981 | +0.062 | +4.409 | +4.261 | +3.205 | +5.612 | +0.051 |
| weak-model-sanity | WineQualityWhite | T10_a5 | 22 | +0.131 | +0.972 | +0.155 | +5.948 | +5.968 | +4.690 | +4.469 | +0.042 |
| weak-model-sanity | WineQualityWhite | T10_a10 | 11 | -0.077 | +0.904 | +0.128 | +5.815 | +5.644 | +3.060 | +4.846 | +0.095 |

## Address collision / purity (LS vs random mean)

| health | dataset | setting | RAM MI (LS/rand) | purity (LS/rand) | shared-addr frac (LS/rand) | classes/addr (LS/rand) |
|:--|---|:--:|--:|--:|--:|--:|
| failing | Satimage | T5_a5 | 1.0771 / 0.9216 | 0.6293 / 0.5586 | 0.6954 / 0.6974 | 3.0524 / 3.1006 |
| failing | Satimage | T5_a10 | 1.5128 / 1.3428 | 0.7496 / 0.6891 | 0.4881 / 0.4868 | 2.1117 / 2.1236 |
| failing | Spambase | T5_a5 | 0.0366 / 0.0322 | 0.6254 / 0.6233 | 0.4539 / 0.5011 | 1.4539 / 1.5011 |
| failing | Spambase | T5_a10 | 0.068 / 0.0603 | 0.6408 / 0.6391 | 0.3418 / 0.3943 | 1.3418 / 1.3943 |
| failing | Spambase | T10_a10 | 0.0931 / 0.0812 | 0.6591 / 0.6531 | 0.3263 / 0.3842 | 1.3263 / 1.3842 |
| healthy | LetterRecognition | T5_a5 | 0.6476 / 0.5649 | 0.1378 / 0.1267 | 0.8218 / 0.8136 | 8.6575 / 10.4539 |
| healthy | LetterRecognition | T5_a10 | 1.3801 / 1.1884 | 0.2593 / 0.2239 | 0.6005 / 0.6609 | 3.961 / 5.8407 |
| healthy | LetterRecognition | T10_a10 | 1.3034 / 1.123 | 0.2467 / 0.2131 | 0.598 / 0.6604 | 4.2968 / 5.9811 |
| healthy | OptDigits | T5_a5 | 1.5722 / 1.3535 | 0.5387 / 0.4767 | 0.9811 / 0.9752 | 5.6263 / 6.0972 |
| healthy | OptDigits | T5_a10 | 2.657 / 2.3269 | 0.8094 / 0.719 | 0.4226 / 0.5718 | 1.6775 / 2.1444 |
| healthy | OptDigits | T10_a10 | 2.6047 / 2.26 | 0.7953 / 0.702 | 0.4364 / 0.5809 | 1.729 / 2.2169 |
| healthy | PenDigits | T5_a5 | 1.5709 / 1.3509 | 0.5225 / 0.4597 | 0.8039 / 0.8325 | 3.8043 / 4.2724 |
| healthy | PenDigits | T5_a10 | 2.4813 / 2.2409 | 0.7675 / 0.6982 | 0.3783 / 0.4853 | 1.7012 / 2.019 |
| healthy | PenDigits | T10_a10 | 2.4356 / 2.1836 | 0.754 / 0.6837 | 0.4073 / 0.497 | 1.7738 / 2.0725 |
| healthy | USPS | T5_a5 | 1.2933 / 1.1127 | 0.4989 / 0.4469 | 0.9337 / 0.9329 | 5.6825 / 5.9371 |
| healthy | USPS | T5_a10 | 1.9105 / 1.6905 | 0.6369 / 0.5818 | 0.636 / 0.6524 | 2.5443 / 2.7768 |
| healthy | USPS | T10_a10 | 1.8677 / 1.6502 | 0.6255 / 0.5714 | 0.6544 / 0.666 | 2.68 / 2.9058 |
| weak-model-sanity | WineQualityWhite | T5_a5 | 0.0828 / 0.0667 | 0.4688 / 0.4635 | 0.6978 / 0.7475 | 2.8829 / 3.2485 |
| weak-model-sanity | WineQualityWhite | T10_a5 | 0.0789 / 0.0646 | 0.4663 / 0.4621 | 0.6764 / 0.74 | 2.847 / 3.2306 |
| weak-model-sanity | WineQualityWhite | T10_a10 | 0.1703 / 0.1339 | 0.485 / 0.4782 | 0.5668 / 0.6636 | 2.3393 / 2.7174 |

`purity` is the frequency-weighted max-class share of an address = the accuracy of 'predict this address's majority class', so it is directly interpretable.

## Dataset / encoding structure

| health | dataset | setting | classes | majority base | bit rate | bit entropy | near-const bits | mean pair cB | mean redundancy |
|:--|---|:--:|--:|--:|--:|--:|--:|--:|--:|
| failing | Satimage | T5_a5 | 6 | 0.2381 | 0.481 | 0.5689 | 0.0589 | 0.4617 | 0.2432 |
| failing | Satimage | T5_a10 | 6 | 0.2381 | 0.481 | 0.5689 | 0.0589 | 0.4617 | 0.2432 |
| failing | Spambase | T5_a5 | 2 | 0.606 | 0.0178 | 0.1054 | 0.6275 | 0.131 | 0.0662 |
| failing | Spambase | T5_a10 | 2 | 0.606 | 0.0178 | 0.1054 | 0.6275 | 0.131 | 0.0662 |
| failing | Spambase | T10_a10 | 2 | 0.606 | 0.0244 | 0.1238 | 0.615 | 0.0824 | 0.0693 |
| healthy | LetterRecognition | T5_a5 | 26 | 0.0406 | 0.3616 | 0.4447 | 0.235 | 0.2551 | 0.0743 |
| healthy | LetterRecognition | T5_a10 | 26 | 0.0406 | 0.3616 | 0.4447 | 0.235 | 0.2551 | 0.0743 |
| healthy | LetterRecognition | T10_a10 | 26 | 0.0406 | 0.3831 | 0.4209 | 0.2225 | 0.2475 | 0.0741 |
| healthy | OptDigits | T5_a5 | 10 | 0.1018 | 0.5213 | 0.9274 | 0.0 | 0.6176 | 0.1726 |
| healthy | OptDigits | T5_a10 | 10 | 0.1018 | 0.5213 | 0.9274 | 0.0 | 0.6176 | 0.1726 |
| healthy | OptDigits | T10_a10 | 10 | 0.1018 | 0.5224 | 0.9112 | 0.0 | 0.5932 | 0.1746 |
| healthy | PenDigits | T5_a5 | 10 | 0.1041 | 0.508 | 0.758 | 0.03 | 0.5114 | 0.1849 |
| healthy | PenDigits | T5_a10 | 10 | 0.1041 | 0.508 | 0.758 | 0.03 | 0.5114 | 0.1849 |
| healthy | PenDigits | T10_a10 | 10 | 0.1041 | 0.5084 | 0.7423 | 0.0312 | 0.4865 | 0.1837 |
| healthy | USPS | T5_a5 | 10 | 0.167 | 0.3703 | 0.8513 | 0.0 | 0.5548 | 0.3319 |
| healthy | USPS | T5_a10 | 10 | 0.167 | 0.3703 | 0.8513 | 0.0 | 0.5548 | 0.3319 |
| healthy | USPS | T10_a10 | 10 | 0.167 | 0.3689 | 0.8226 | 0.0 | 0.5315 | 0.3184 |
| weak-model-sanity | WineQualityWhite | T5_a5 | 5 | 0.4511 | 0.2081 | 0.3171 | 0.4109 | 0.1433 | 0.064 |
| weak-model-sanity | WineQualityWhite | T10_a5 | 5 | 0.4511 | 0.2323 | 0.3005 | 0.46 | 0.1317 | 0.0634 |
| weak-model-sanity | WineQualityWhite | T10_a10 | 5 | 0.4511 | 0.2323 | 0.3005 | 0.46 | 0.1317 | 0.0634 |

## The 'failing' group is not one phenomenon

Before reading any healthy-vs-failing average, note that the two failing datasets look **structurally opposite**. Averaging them produces a composite profile that describes neither — the same pooling trap Steps 5 and 8 hit, in a new guise.

| dataset | health | near-const bits | bit entropy | RAM MI (LS) | LS acc | majority base | margin over majority |
|---|:--|--:|--:|--:|--:|--:|--:|
| Satimage | failing | 0.059 | 0.569 | 1.295 | 0.581 | 0.238 | +0.343 |
| Spambase | failing | 0.623 | 0.112 | 0.066 | 0.620 | 0.606 | +0.014 |
| LetterRecognition | healthy | 0.231 | 0.437 | 1.110 | 0.512 | 0.041 | +0.472 |
| OptDigits | healthy | 0.000 | 0.922 | 2.278 | 0.900 | 0.102 | +0.798 |
| PenDigits | healthy | 0.030 | 0.753 | 2.163 | 0.851 | 0.104 | +0.747 |
| USPS | healthy | 0.000 | 0.842 | 1.691 | 0.457 | 0.167 | +0.290 |
| WineQualityWhite | weak-model-sanity | 0.444 | 0.306 | 0.111 | 0.157 | 0.451 | -0.295 |

- **Spambase is a degenerate/weak-model regime.** 62% of its encoded bits are near-constant, its RAM address-label MI is **0.066 bits** (essentially no information), and the WiSARD lands only **+0.014** from the majority-class baseline. There is almost nothing for *any* bit-to-RAM assignment to exploit, so 'Candidate B fails here' partly means 'the model barely learns here'. This is qualitatively closer to the WineQualityWhite weak-model sanity case than to a genuine objective failure — a caveat on the Step-10 reading of Spambase as a clean second failure.
- **Satimage is the genuinely puzzling case.** Its encoding is *healthy* (6% near-constant bits, RAM MI **1.295 bits** — comparable to the healthy datasets) and the WiSARD is a real model (+0.343 over majority), yet Candidate B still gives no benefit. Encoding degeneracy does **not** explain it.

So the two failures have different causes, and **only Satimage** is an unexplained failure of the objective itself. Any healthy-vs-failing average below mixes these two and should be read with that in mind.

## Diagnosis

- **The objective is pushed just as hard in both groups**: z(cB) = +7.62 (healthy) vs +8.41 (failing). Local search succeeds at optimizing Candidate B everywhere, confirming Steps 7-8 — optimizer strength is not the issue.
- **Link (1) is intact in both groups** (healthy +0.900, failing +0.892): optimizing pairs does improve address-label MI even where Candidate B fails. So a pairwise-to-tuple mismatch is **not** the explanation.
- **Link (2) is also weak in failing regimes**: corr(RAM MI, accuracy) = +0.331 (healthy) vs -0.038 (failing). Even address-label MI does not track accuracy there, so an a-tuple-aware objective built on address MI would **not** obviously rescue these regimes.
- **Did the LS mapping actually improve the addresses?** z(RAM MI) = +6.79 (healthy) vs +6.44 (failing). Both groups improve address quality.

### Is an a-tuple-aware objective justified?

**Not clearly.** Address-label MI itself does not track accuracy in the failing regimes (link 2 weak), so simply scoring tuples instead of pairs would optimize a quantity that also fails to predict accuracy there. The failure looks deeper than pair-vs-tuple granularity, and a-tuple-aware objectives should not be assumed to fix it.

This **overturns the next step recommended at the end of Step 10.** That recommendation ('an a-tuple-aware objective is the natural candidate') rested on the plausible assumption that pairwise scoring was too coarse to capture what a RAM reads. The diagnostics contradict the assumption directly: Candidate B already improves the full a-bit address substantially in the failing regimes (z(RAM MI) = +6.44, purity +4.15, collisions -1.80) and accuracy still does not move (z(acc) = -0.45). Building an objective that targets address MI would optimize harder for something that already improves without helping. Better to have found this with a cheap diagnostic than after implementing it.

### What remains unexplained

Why link (2) breaks is **not** answered here. One lead, consistent with the numbers but **not** tested: address-label MI is a *soft, count-based* measure of a RAM's train-set addresses, whereas this WiSARD's response is **binary** (address seen / not seen for a class, no counts, no bleaching) and votes are shared across discriminators. A mapping can therefore make addresses more informative in the MI sense while leaving the binary seen/not-seen pattern — the only thing inference actually uses — unchanged or tied. Testing that would mean measuring the binary response pattern directly rather than address MI, which is the natural Step 12 and is a *diagnostic*, not a new objective.

## Limitations

- **Diagnostic, not causal.** These are observed associations across mappings within cells; nothing here is an intervention, so 'mechanism' means 'consistent with', not 'proven'.
- Two failing datasets only. Both are also the non-digit datasets, so dataset domain and the diagnostic quantities are confounded — this grid cannot separate them.
- RAM address-label MI is itself only a proxy for what the binary-response WiSARD does at inference (it ignores the shared-mapping vote across discriminators and the tie behaviour). Diagnostics use a train subsample.
- Classical local search only; **does not validate the SA-QUBO route** or any quantum implementation.
- One of the two failing datasets (Spambase) turns out to be a degenerate/weak-model regime, so the evidence for a *genuine* objective failure effectively rests on **Satimage alone** — n=1 again for the phenomenon of real interest.

## Next recommended step

1. **Measure the binary response pattern directly** (diagnostic, not a new objective). The one lead for link (2) is that address-label MI is soft and count-based while inference is binary seen/not-seen with shared votes and ties. Measure, per mapping: the fraction of test samples whose discriminator responses are all-tied, the response margin between the top-2 classes, and how often the correct class is in a tie. If the failing regimes are tie-saturated, that explains link (2) and points at the *inference rule*, not the objective.
2. **Do NOT build an a-tuple-aware objective yet** — these diagnostics remove its motivation (see Diagnosis).
3. **Find a third genuine failing regime.** With Spambase reclassified as degenerate, real objective failure rests on Satimage alone; a structurally healthy dataset that still fails would make the phenomenon testable.
4. The QUBO/annealing route remains a separate, later question (Step 6).

*Generated 2026-07-15. Runtime 531.9s. `src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*