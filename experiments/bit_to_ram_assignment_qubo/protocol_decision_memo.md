# Protocol decision memo (Step 14)

**Status:** decision document. No new experiments were run for this memo; every number below
is read from existing `results/` files (Steps 7–13). **This memo does not decide anything by
itself** — the central question is a research-direction call that belongs to the author.

**Scope reminder:** everything in this branch is classical. Nothing here validates the SA-QUBO
solver or any quantum implementation, and no quantum-advantage or hardware-feasibility claim is
made.

---

## 1. What exactly changed after Step 13

**The problem changed category.** Steps 7–12 were investigating an *assignment-objective*
question: "why does Candidate B help on some datasets and fail on others?" Step 13 showed that
question was partly malformed, because the thing being measured against — the minimal
binary-response WiSARD — was not a neutral yardstick.

Three findings drive this (all from `results/inference_rule_diagnostics_*`, 11 cells × 5 splits
× 7 rules, n_random=100):

| Rule | LS accuracy | gain vs baseline | tie-break loss | tie fraction |
|---|--:|--:|--:|--:|
| `binary_argmax` (**the Steps 3–12 protocol**) | 0.6183 | — | 0.3471 | 0.582 |
| `binary_expected_tie` (random tie-break) | 0.6179 | **−0.0003** | 0.3471 | 0.582 |
| `binary_prior_tie` | 0.6872 | +0.0689 | 0.2782 | 0.582 |
| `count_raw` | 0.6516 | +0.0334 | 0.0004 | 0.001 |
| `count_norm` | 0.6705 | +0.0522 | 0.0000 | 0.000 |
| `count_log` | 0.7702 | +0.1519 | 0.0000 | 0.000 |
| `bleaching` | 0.7930 | **+0.1747** | 0.0565 | 0.140 |

1. **The inference rule dominates.** Moving from `binary_argmax` to `bleaching` gains **+0.175**
   accuracy *on identical mappings*. Every assignment effect measured in Steps 3–11 is between
   +0.01 and +0.07. The inference choice is roughly **5× larger** than the entire phenomenon
   under study.

2. **Step 12's mechanism was wrong, and this matters.** Step 12 attributed the loss to
   "breaking the tie on class index". `binary_expected_tie` — the exact expectation under
   *uniform random* tie-breaking — gains **−0.0003**, i.e. random arbitration is no better.
   The arbitration was never biased; **binary quantization destroys the information needed to
   resolve the tie at all**. Correspondingly, the fix is *information*, not arbitration: the
   train prior alone (no counts) recovers +0.069; counts recover +0.175, about **50% of the
   oracle headroom** Step 12 identified. (The Step-12 oracle ceiling behaved exactly as the
   upper bound it was flagged to be.)

3. **The binary rule did not merely lower accuracy — it distorted the comparison between
   mappings.** This is the finding with real consequences:
   - **Satimage**, the one genuine "objective failure" that Steps 8–12 chased, **dissolves**:
     from harmful (gap −0.0224, beats random mean 3/10) to **10/10 at percentile-rank 94–100**
     under 3 of 4 count-aware rules. It was a binary-response pathology.
   - **Candidate B's healthy-regime advantage largely evaporates**: gap **+0.0716 → +0.0196**
     (`count_log`) / **+0.0309** (`bleaching`), and goes **negative** under `count_raw`
     (−0.0096, 18/30) and `count_norm` (−0.0086, 18/30 ≈ chance).
   - **Spambase** is not inherently degenerate either: 0.615 → 0.709 (above its 0.606 majority
     baseline) once counts break its 89%-all-tied responses.
   - **The healthy/failing taxonomy inverts.** The one "failing" dataset becomes the most
     reliable case; the "healthy" group collapses toward chance under raw/normalised counts.

**Consequence for Steps 7–12.** They remain valid *as measurements*; what changed is **what
they are measurements of**. Read literally, a substantial part of the "Candidate B beats random
mapping" effect was Candidate B producing mappings that **break binary ties favourably** — not
mappings that are structurally better for a WiSARD. The Steps 8–12 healthy/failing taxonomy,
and the Steps 9–10 validation guard built on top of it, are substantially **artifacts of the
binary rule**. (Step 10's prospective success stands as reported; but what the guard predicts
is "this mapping will not break binary ties favourably", not a property of the objective.)

---

## 2. Candidate protocols

### A. Minimal binary WiSARD (the status quo, Steps 3–12)

Binary memory; `score_c` = #RAMs whose queried address was seen for class `c`; deterministic
`argmax`.

- **For:** simplest possible model; smallest memory (1 bit per class/RAM/address); the most
  plausible basis for a future reversible / qRAM-style representation of the *model*; it is
  what Steps 3–12 already measured, so nothing needs re-basing.
- **Against:** 58% of test samples land in a top-score tie; tie-break loss 0.347; it forfeits
  ~50% of reachable accuracy. Critically, **it is not a neutral yardstick for comparing
  mappings** — it rewards tie-gaming, which is precisely what Steps 7–12 were interpreting as
  structural quality.

### B. Count-aware WiSARD (`count_raw` / `count_norm` / `count_log`)

Store counts per class/RAM/address; score by raw, class-normalised, or `log1p` counts.

- **For:** eliminates ties entirely (tie fraction 0.000, tie-break loss 0.000). `count_log`
  gains +0.152 and is deterministic, single-pass, with no threshold schedule and no fallback —
  the cleanest available *measurement basis*.
- **Against:** requires counters instead of bits per address, changing the memory/storage
  profile — **which this branch has never quantified**. That profile is central to the paper's
  compression framing. Note also that `count_raw`/`count_norm` are *worse* than `count_log` and
  actively erase Candidate B's advantage; the three variants are not interchangeable.

### C. Bleaching-like WiSARD

Count memory with a thresholded decision: raise `h` until the top class is unique.

- **For:** best diagnostic accuracy (+0.175); closest to canonical WiSARD tie resolution, so
  the most defensible against the WiSARD literature.
- **Against:** **the Step-13 implementation is explicitly a diagnostic, not a canonical
  bleaching algorithm** (capped at `h=64`, with a deterministic fallback; residual tie fraction
  0.140, tie-break loss 0.057). It would need a proper formulation before being treated as a
  protocol. It also still requires count memory, so it inherits B's storage question.

---

## 3. What each choice implies for the bit-to-RAM assignment idea

**A clarification that bears on all three.** The assignment QUBO's variables (`x_{i,r}`) and its
pairwise objective are **independent of the inference rule**. The inference rule only affects
how a resulting mapping is *evaluated*. So:

- if the QC ambition is **"solve the assignment problem on an annealer"**, the inference rule is
  *orthogonal* and adopting count-aware inference costs the QC route nothing;
- if the QC ambition is **"represent/run the WiSARD model itself on quantum/reversible
  hardware"**, then binary memory genuinely matters and B/C complicate it.

**Which of these the paper intends is the single most decision-relevant unknown, and it is not
something the experiments can settle.**

| | **A. Binary** | **B. Count-aware** | **C. Bleaching-like** |
|---|---|---|---|
| **Re-evaluate Candidate B?** | No — already done | **Yes, and it is already partly done** (Step 13) | Yes, after a canonical formulation |
| **Do Steps 7–12 remain valid?** | Yes, as-is | Valid as measurements, but **the interpretation must be re-based**: Satimage is not a failure, the guard predicts a binary artifact, effects shrink ~3× | Same as B |
| **Is the assignment QUBO still meaningful?** | Yes, but it optimizes a mapping for a rule that forfeits half its accuracy | **Yes** — and arguably *more* meaningful, since gains are no longer tie-gaming. But the honest effect size drops to **+0.008…+0.040** | Yes; effect +0.004…+0.071 |
| **QC route easier or harder?** | Easiest *if* the goal is representing the model | **Unchanged** if the goal is solving the QUBO; **harder** if the goal is representing the model | Same as B |
| **Scientifically safe claim** | "Under a minimal binary-response WiSARD — a simplified model that forfeits ~50% of reachable accuracy — a class-aware assignment objective yields above-random mappings." | "Under tie-free count-aware inference, a class-aware assignment objective yields a small but consistent above-random gain (~+0.01–0.04) on most tabular sets tested." | As B, pending a canonical formulation |

---

## 4. Recommended next path

**Recommendation: Option 3 (maintain both), with `count_log` as the primary *measurement*
basis and binary retained as an explicitly-labelled simplified/conceptual model.**

Reasoning, in order of weight:

1. **Validity, not performance, is the argument.** The decisive problem with A is not that it
   scores lower — it is that it *distorts mapping comparison*. Any assignment claim measured
   under A is partly a claim about tie-gaming. If the paper's contribution is "this assignment
   objective finds structurally better mappings", that claim cannot rest on A alone.
2. **`count_log` over `bleaching` as the primary basis**, despite bleaching's higher accuracy
   (+0.175 vs +0.152): `count_log` is fully tie-free (tie fraction 0.000 vs 0.140), fully
   specified, deterministic, and needs no threshold schedule or fallback — so it removes the
   confound *completely* rather than mostly. The Step-13 bleaching implementation is
   self-declared non-canonical and should not be promoted to a protocol without a proper
   formulation. Keep bleaching as a canonical cross-check.
3. **Keep binary — but relabel it.** If the QC ambition is model representation, binary is
   load-bearing and should be retained as the conceptual/simplified model, reported *with* its
   tie limitation stated rather than silently.

**Cautions on this recommendation.** Option 3 has a real cost: two protocols means two sets of
numbers and a standing risk of quoting whichever is more favourable. It is only honest if the
primary basis is fixed *in advance* and the other is always reported alongside. And the
recommendation is contingent on the storage question in §6 — if count memory turns out to be
prohibitive for the paper's compression framing, Option 1 (binary, explicitly framed as
limited) becomes the defensible choice instead.

---

## 5. What should NOT be done next

- **Do not build an a-tuple-aware objective.** Step 11 removed its motivation directly:
  Candidate B already improves the full a-bit address in the failing regime (z(RAM MI) +6.44)
  and accuracy still did not move. Step 13 then dissolved the failure entirely.
- **Do not continue tuning Candidate B** until the inference protocol is fixed. Tuning against
  a yardstick that rewards tie-gaming optimises the wrong thing.
- **Do not return to SA-QUBO tuning.** Step 6 already showed SA is not competitive with local
  search on this objective, and the gap was structural rather than a tuning issue.
- **Do not make quantum-advantage or hardware-feasibility claims.** Nothing in Steps 1–13
  supports either; the entire branch is classical.
- **Do not quietly re-base Steps 7–12.** If the protocol changes, the earlier interpretation
  must be revised *explicitly*, not silently overwritten.

---

## 6. What Step 15 should be

### First: the proposed Step 15 is already answered

The Step-15 sketch (CandidateB vs random under `binary_argmax` / `bleaching` / `count_log`, on
Letter T5_a10, PenDigits T5_a5, Satimage T5_a10, Spambase T5_a10, USPS T5_a10, seeds 0–4,
n_random=100) is **entirely contained in Step 13's data** — same cells, same rules, same seeds,
same n_random. Re-running it would reproduce identical numbers. Its answer, extracted from
`results/inference_rule_diagnostics_details.csv`:

| cell | `binary_argmax` | `count_log` | `bleaching` |
|---|--:|--:|--:|
| Letter T5_a10 | +0.1539 (5/5) | +0.0403 ± 0.0025 (5/5) | +0.0713 ± 0.0074 (5/5) |
| PenDigits T5_a5 | +0.0456 (5/5) | +0.0083 ± 0.0047 (4/5) | +0.0091 ± 0.0051 (5/5) |
| Satimage T5_a10 | −0.0018 (2/5) | **+0.0111 ± 0.0018 (5/5)** | +0.0041 ± 0.0085 (3/5) |
| Spambase T5_a10 | −0.0006 (3/5) | −0.0006 ± 0.0053 (2/5) | +0.0061 ± 0.0096 (4/5) |
| USPS T5_a10 | +0.0270 (5/5) | +0.0109 ± 0.0062 (4/5) | +0.0180 ± 0.0092 (5/5) |

**Answering the three stated goals of Step 15 directly:**

- *How much advantage survives realistic inference?* Roughly a quarter to a half of it. Letter
  +0.154 → +0.040; PenDigits +0.046 → +0.008; USPS +0.027 → +0.011.
- *Does Candidate B remain useful after tie resolution?* **Yes, but small and no longer
  uniform**: positive and consistent on 4/5 cells under `count_log` (Satimage now 5/5 —
  reversed), null on Spambase.
- *Which rule should the objective be evaluated under going forward?* See §4 — `count_log` as
  primary, binary reported alongside.

### Recommended Step 15 instead: the storage/cost accounting

The protocol decision in §4 turns on the one input **nobody has measured**: what count memory
actually costs. Step 13 flagged this explicitly and did not evaluate it. A small, cheap study
(no training, no new large experiment) would settle it:

1. **Storage accounting** — binary memory (`n_classes × R × 2^a` bits) vs count memory (same
   shape × bits-per-counter) for every cell already used, plus the *actual* occupancy: what
   fraction of the `2^a` addresses per RAM are ever seen in training, and what the maximum
   count is (i.e. how many bits a counter really needs). Sparse occupancy and small maxima would
   make count memory far cheaper than the naive bound and largely defuse the objection to
   Option 3.
2. **Effect-size honesty** — a paired analysis, over the existing Step-13 splits, of whether the
   surviving +0.008…+0.040 gains are distinguishable from noise. This is free (the data exists)
   and it determines whether the assignment idea is worth continued investment at all.
3. **Only if bleaching is to be a candidate** — a canonical bleaching formulation to replace the
   Step-13 diagnostic version.

---

## 7. Unresolved decisions (author's call, not the experiments')

1. **What is the QC ambition?** Solving the assignment QUBO on an annealer (inference-agnostic —
   count-aware inference costs nothing) versus representing the WiSARD model itself on
   quantum/reversible hardware (binary is load-bearing). §3 turns on this and the experiments
   cannot answer it.
2. **Does count memory break the paper's compression framing?** Unmeasured; recommended Step 15.
3. **Is a +0.01–0.04 assignment effect worth a QUBO/QC pipeline at all?** Under sound inference
   the honest effect is small. This is a strategic question about the contribution's weight, and
   it deserves an explicit answer before more steps are spent.

*Prepared Step 14. No experiments run; all figures read from existing `results/`. Classical
only; `src/qubo_wizard/` untouched; no quantum-advantage claim.*
