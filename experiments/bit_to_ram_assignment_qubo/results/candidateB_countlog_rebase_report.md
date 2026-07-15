# CandidateB vs random, re-based under `count_log` (Step 16)

## Protocol (decided in Steps 14-15)

- **`count_log` — PRIMARY practical inference rule.** All headline numbers below are under this rule.
- **`binary_argmax` — REFERENCE ONLY.** The simplified, quantum/reversible-friendly binary model used in Steps 3-12. Reported *only* for comparison; it is **not** the basis of any claim here.
- **`bleaching` — DIAGNOSTIC variant.** High-performing but not the primary protocol (its Step-13 implementation is self-declared non-canonical).

**Why re-base.** Step 13 showed the inference rule *dominates*: `binary_argmax` forfeits ~50% of reachable accuracy and, more seriously, **distorts mapping comparison** by rewarding tie-gaming — inflating Candidate B's apparent effect while manufacturing the Satimage 'failure'. Step 14 recommended `count_log` on validity grounds (it is fully tie-free). Step 15 measured the storage cost and found it bounded (~2x at a=10).

**Scope.** This re-bases the **classical** evaluation under a sounder inference rule. It does **not** validate the SA-QUBO solver or a quantum implementation. No final-method, large-gain, general-superiority, quantum-advantage or hardware claim.

## Setup

- datasets: **LetterRecognition, PenDigits, USPS, OptDigits, Satimage, Spambase, WineQualityWhite**
- 11 cells x 5 seeds [0, 1, 2, 3, 4] x 3 rules = 165 rows; **100 random mappings** per split
- strategies: **CandidateB_LS** (ClassRewardOnly) and **RedundancyOnly_LS** — the Step-2/3 objective, included as a **negative control**. Optimizer: feasible-space local search (no SA-QUBO).
- encoder, Candidate B scores, redundancy matrix and count memory all fit **train-only**; test labels used for evaluation only
- **WineQualityWhite is excluded from all aggregates** and shown separately: its WiSARD is below its own majority-class baseline (Step 10), so it is a weak-model sanity case, not evidence.
- all mappings feasible: **True**

### Reproduction check against Step 13

`all_rules` is imported verbatim from the Step-13 module, so the CandidateB/random numbers here should reproduce Step 13 exactly. Verified rather than assumed: **165** overlapping (cell, split, rule) accuracies compared, max absolute deviation **0.00e+00**, 165/165 exact. Reproduces: **True**. The CandidateB-vs-random figures are therefore not a new measurement — they are Step 13's, re-framed under the decided protocol. **The RedundancyOnly control is the only new measurement.**

## Primary results — `count_log`

| metric | CandidateB_LS | RedundancyOnly_LS (control) |
|---|--:|--:|
| mean gap vs random mean | **+0.0133** | +0.0026 |
| median gap | **+0.0088** | +0.0034 |
| paired effect size (mean/std) | 0.9268 | 0.4845 |
| splits beating random mean | **43/50** | 39/50 |
| splits beating random **best** | 24/50 | 4/50 |
| dataset/settings with positive mean gap | **9/10** | 8/10 |
| average percentile rank | 84.5 | 66.8 |
| sign test over splits (one-sided) | 1e-07 | 4.5e-05 |

(Aggregates exclude the WineQualityWhite sanity cell. The sign test asks only whether the *direction* is chance; it says nothing about whether the magnitude matters.)

## Per dataset/setting (`count_log`)

| dataset | setting | random mean | CandidateB acc | gap | pct-rank | beats mean | beats best | Redundancy control gap |
|---|:--:|--:|--:|--:|--:|:--:|:--:|--:|
| LetterRecognition | T10_a10 | 0.7657 | 0.8049 | **+0.0393** | 100.0 | 5/5 | 5/5 | -0.0041 |
| LetterRecognition | T5_a10 | 0.7135 | 0.7537 | **+0.0403** | 100.0 | 5/5 | 5/5 | -0.0037 |
| OptDigits | T5_a10 | 0.9245 | 0.9369 | **+0.0124** | 97.2 | 5/5 | 2/5 | +0.0074 |
| PenDigits | T10_a10 | 0.9427 | 0.9490 | **+0.0063** | 90.8 | 5/5 | 3/5 | +0.0049 |
| PenDigits | T5_a5 | 0.9013 | 0.9096 | **+0.0083** | 88.4 | 4/5 | 2/5 | +0.0027 |
| Satimage | T5_a10 | 0.8367 | 0.8478 | **+0.0111** | 99.6 | 5/5 | 4/5 | +0.0065 |
| Satimage | T5_a5 | 0.8118 | 0.8158 | **+0.0040** | 89.8 | 5/5 | 2/5 | +0.0038 |
| Spambase | T5_a10 | 0.6637 | 0.6631 | **-0.0006** | 40.2 | 2/5 | 0/5 | +0.0029 |
| Spambase | T5_a5 | 0.6219 | 0.6233 | **+0.0014** | 53.8 | 3/5 | 0/5 | +0.0010 |
| USPS | T5_a10 | 0.6959 | 0.7067 | **+0.0109** | 85.6 | 4/5 | 1/5 | +0.0042 |
| WineQualityWhite *(sanity)* | T5_a5 | 0.4538 | 0.4610 | **+0.0073** | 99.8 | 5/5 | 4/5 | +0.0020 |

## The RedundancyOnly control (the only new measurement in this step)

`RedundancyOnly_LS` optimises the Step-2/3 objective — minimise within-RAM bit redundancy, **no class information** — with the same optimizer, budget, mappings and splits. It answers a confound the random baseline cannot: *is Candidate B's gain about class-awareness, or would **any** structured (non-random) objective do as well?*

| | mean gap | median | splits beating random mean | beating random **best** | cells positive | avg pct-rank |
|---|--:|--:|:--:|:--:|:--:|--:|
| **CandidateB_LS** | **+0.0133** | +0.0088 | 43/50 | **24/50** | 9/10 | 84.5 |
| RedundancyOnly_LS (control) | +0.0026 | +0.0034 | 39/50 | **4/50** | 8/10 | 66.8 |

**The control is also positive** (mean +0.0026, 39/50 splits, sign-test p=4.5e-05). So *beating the random mean is a weak bar*: a class-blind structural objective clears it too, and part of what Steps 4-12 read as a class-aware effect is simply **local search moving away from a random partition**. The random baseline alone could never have shown this — which is why the control was worth adding.

### Head-to-head: does class information add anything? (paired, per split)

- CandidateB beats the class-blind control in **37/50** splits and **9/10** cells; mean paired difference **+0.0108** (median +0.0041, effect size 0.6179), sign-test p=0.00047.
- The strongest single discriminator is the **random best**: Candidate B reaches it in 24/50 splits versus only 4/50 for the control. Class information is what finds genuinely *top* mappings, not merely above-average ones.
- **But the advantage is concentrated, not broad.** The per-cell margin exceeds +0.005 in only **4/10** cells:

| cell | CandidateB − control |
|---|--:|
| LetterRecognition T5_a10 | +0.0440 |
| LetterRecognition T10_a10 | +0.0433 |
| USPS T5_a10 | +0.0067 |
| PenDigits T5_a5 | +0.0056 |
| OptDigits T5_a10 | +0.0050 |
| Satimage T5_a10 | +0.0046 |
| PenDigits T10_a10 | +0.0014 |
| Spambase T5_a5 | +0.0003 |
| Satimage T5_a5 | +0.0001 |
| Spambase T5_a10 | -0.0035 |

**Reading this honestly:** the class-aware advantage is real and directionally consistent, but it is driven by 4 of 10 cells (LetterRecognition T10_a10, LetterRecognition T5_a10, PenDigits T5_a5, USPS T5_a10). On the remaining 6 (OptDigits T5_a10, PenDigits T10_a10, Satimage T5_a10, Satimage T5_a5, Spambase T5_a10, Spambase T5_a5) a **class-blind objective does essentially as well**. So 'Candidate B works because it is class-aware' holds where classes are many and the task is hard, and is **not** demonstrated elsewhere.

## Comparison with `binary_argmax` (reference only — not a claim basis)

| | `count_log` (primary) | `binary_argmax` (reference) | `bleaching` (diagnostic) |
|---|--:|--:|--:|
| mean gap | **+0.0133** | +0.0381 | +0.0198 |
| median gap | +0.0088 | +0.0179 | +0.0104 |
| splits beating random mean | **43/50** | 33/50 | 41/50 |
| cells positive | **9/10** | 6/10 | 10/10 |
| paired effect size | 0.9268 | 0.553 | 0.7455 |
| CandidateB tie fraction | 0.0000 | 0.5823 | 0.1398 |

- **The gap shrinks to ~35%** of its binary value (+0.0381 -> +0.0133) — the binary rule was inflating the effect's *size*.
- **Consistency improves**: 43/50 splits and 9/10 cells positive under `count_log`, versus 33/50 and 6/10 under binary. Smaller **and** more trustworthy.
- **The tie confound is gone**: CandidateB's tie fraction is 0.0000 under `count_log` vs 0.5823 under binary. Under `count_log` a mapping cannot win by arranging favourable ties.

### Does the old healthy/failing taxonomy survive? **No.**

- **Satimage**: binary gap -0.0225 (3/10) -> `count_log` gap **+0.0075** (10/10).
- **Spambase**: binary gap -0.0019 (3/10) -> `count_log` gap **+0.0004** (5/10).

- **Satimage remains resolved** under `count_log` (gap +0.0075), confirming Step 13: its 'failure' was a binary tie pathology, not a property of the assignment objective.
- **Spambase stays near-null** — the one cell where Candidate B genuinely adds nothing, consistent with Steps 11-13 (its encoding is information-poor).
- With Satimage resolved and the big Letter wins deflated, **the healthy/failing split of Steps 8-12 no longer describes anything**: it was an artifact of the binary rule. The Steps 9-10 validation guard predicted that artifact, so it has no role under `count_log`.

## Storage caveat (from Step 15)

`count_log` requires **count memory**, which is not free:

- like-for-like overhead **1.86x-5.33x** (mean **2.82x**) vs binary, comparing each at its best layout: **~2.0x at a=10**, **~4.3x at a=5** (address width decides the overhead);
- mean occupancy 0.123, so **sparse count memory is smaller than the dense binary table currently implemented in 5/11 cells**;
- counters need ~**10 bits** — a naive `uint8` layout would silently truncate;
- **Candidate B does not materially change storage** — the cost is a property of the protocol, not of the mapping.

Any compression claim must carry this cost.

## Interpretation (cautious)

- **Candidate B has a small but consistent positive effect under `count_log`**: mean gap **+0.0133**, median +0.0088, positive in **9/10** dataset/settings and **43/50** splits.
- **It is smaller than under `binary_argmax`** (+0.0381), which inflated it via the tie structure — and simultaneously *more* consistent.
- **`count_log` removes the binary tie confound**, so a mapping can no longer win by arranging favourable ties. This is why the re-based numbers are the ones worth trusting.
- **Candidate B is not a large accuracy-improvement method.** A ~0.013 mean gain, rarely beating the random *best* (24/50 splits), is a modest structural effect — it selects an above-average mapping, not a strong one.
- **The assignment formulation remains interesting as structural optimization** — a reliably-positive, class-driven, pre-training structural choice — but on this evidence its practical accuracy payoff is small, and that should be stated plainly rather than aggregated away.
- **The class-blind control also beats random** (+0.0026, 39/50 splits), so part of the effect is structural rather than class-specific. Candidate B's advantage *over the control* is concentrated in the many-class hard case (Letter) and is negligible on several cells. The safest phrasing is: **a class-aware objective helps where class structure is rich; elsewhere a class-blind one does about as well.**
- No final-method, large-gain, general-superiority, quantum-advantage or hardware claim is made. This does not validate the SA-QUBO solver (Step 6: SA is not competitive with local search here) or any quantum implementation.

## Next recommended step

The re-base is done and the headline is stable: **a small (~+0.013), consistent, class-driven structural effect under a sound inference rule**, with the Steps 8-12 healthy/failing taxonomy dissolved. Three honest options, in descending order of what this evidence supports:

1. **Write it up as a bounded negative/limited result** — the most defensible path. The story is coherent and genuinely useful to the field: a class-aware bit-to-RAM assignment objective gives a small but reliable gain; a large part of the apparent effect in a binary-response WiSARD is a **tie-breaking artifact**; and the inference rule matters ~5x more than the assignment. The methodological finding (Steps 12-13) is arguably the stronger contribution.
2. **Probe the one place class-awareness clearly pays** — the many-class regime (Letter) is where Candidate B decisively beats the class-blind control. Testing whether the advantage scales with class count would either give the objective a real domain or bound it further. This is a small, targeted experiment.
3. **Do not** scale up the QUBO/QC pipeline on this evidence: the effect it would optimise is ~+0.013, the class-aware component of it is concentrated in one regime, and Step 6 already showed SA is not competitive with local search on this objective. An a-tuple-aware objective remains unmotivated (Step 11).

## Limitations

- The CandidateB-vs-random numbers **reproduce Step 13** (verified above); they are a re-framing, not independent confirmation. Only the RedundancyOnly control is new.
- Six tabular datasets, 5 splits per cell, one optimizer (local search). `count_log` is a *reasonable* primary rule, not an established one — `bleaching` scores higher and a canonical formulation was never built.
- Effects are small; the sign test addresses direction only. No multiple-comparison correction is applied across rules.
- Classical only; **does not validate the SA-QUBO route** or any quantum implementation. Count memory carries the Step-15 storage cost.

*Generated 2026-07-15. Runtime 725.6s. `src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*