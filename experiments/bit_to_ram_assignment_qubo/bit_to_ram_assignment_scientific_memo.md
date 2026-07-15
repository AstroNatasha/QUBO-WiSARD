# Bit-to-RAM Assignment in WiSARD: consolidated scientific position (Steps 1–16)

**Status:** position memo. No experiments were run for this document; every figure is read from
existing `results/` files. Self-contained — it should be readable without the intermediate
reports.

**Scope, stated once and applying throughout:** every result in this line is **classical**.
Nothing here validates a quantum implementation, and **no quantum-advantage claim is made or
supported**.

---

## 1. Original motivation

Felix suggested optimising **which encoded input bits are assigned to which RAM** in a WiSARD
network. This is a different problem from the one in the main paper, and the distinction is the
whole point of the line:

| | **Main paper: RAM selection** | **This line: bit-to-RAM assignment** |
|---|---|---|
| **When** | *after* training | *before* training |
| **Variables** | `w_r` — keep/remove RAM `r` | `x_{i,r}` — bit `i` → RAM `r` |
| **Goal** | compress a trained model | design a better bit grouping |
| **Nature** | post-hoc pruning / compression | **structure learning** |

A WiSARD's RAMs each read an `a`-bit tuple of the encoded input. Conventionally that grouping is
**random**. The hypothesis is that the grouping is a real design variable — that some partitions
of the encoded bits into RAMs are better than others, and that a principled objective can find
them before any training happens.

## 2. Why this is a QUBO/Ising-relevant problem

Binary variables:

```
x_{i,r} = 1  iff encoded bit i is assigned to RAM r
```

Constraints:

```
sum_r x_{i,r} = 1        for every bit i          (each bit assigned exactly once)
sum_i x_{i,r} = a        for every RAM r          (each RAM receives exactly address_size bits)
```

Objective (pairwise, within-RAM):

```
E(x) = sum_r sum_{i<k} C[i,k] · x_{i,r} · x_{k,r}   + penalty terms for the two constraints
```

This is a **balanced assignment / graph-partitioning problem**: partition `d_eff` bits into `R`
groups of exactly `a`. It is naturally QUBO/Ising-shaped — binary variables, quadratic
within-group interactions, linear equality constraints that become quadratic penalties. The
search space is the number of balanced partitions, which grows super-exponentially in `d_eff`
(for `d_eff=80, a=5, R=16` it is already astronomically large), so exact enumeration is out of
reach and heuristics are required.

**That size argument motivates studying the problem as combinatorial optimisation. It is not,
and must not be presented as, an argument for quantum advantage** — a large search space says
nothing about whether a quantum solver would beat a classical one, and our own evidence
(§3A, §4) points the other way at this scale.

## 3. Experimental trajectory (Steps 1–16)

### A. Toy QUBO (Step 1)
Synthetic redundancy matrix, `d_eff=20, a=5, R=4`. The QUBO was posed and solved; SA beat random
feasible assignments on the objective; **feasible-space local search was already stronger than
SA**. Structural sanity check only — no WiSARD trained.

### B. Real redundancy (Step 2)
Real PenDigits redundancy matrix (`|Pearson corr|` between encoded bits), thermometer encoding
fit train-only. SA reduced within-RAM redundancy relative to random. **Still purely structural**
— no accuracy claim.

### C. First classifier test (Step 3)
Trained a minimal binary-response WiSARD over the optimised mappings. **Negative result:** the
optimizer reduced within-RAM redundancy but did **not** improve test accuracy over the
random-mapping distribution, and lower redundancy showed no clear relationship with accuracy.
The objective was optimising something that didn't matter.

### D. Candidate B (Steps 4–5)
Introduced **class-aware** pairwise scores. **Candidate B** = mutual information between the
2-bit pattern `p_ik = 2·x_i + x_k` and the label. Candidate A (same-class co-activation) was
anti-correlated with accuracy and rejected. Candidate B correlated positively with accuracy
(+0.55 mean, positive in 10/10 splits) and beat the random mean — under **binary inference**.
Robust across splits and datasets at the time; **later reinterpreted** (§3G–H).

### E. Validation guard (Steps 8–10)
Step 8 found Candidate B's usefulness was governed by **proxy fidelity** (how well pairwise MI
tracks accuracy in a regime; corr(fidelity, usefulness) = **+0.94**), a dataset property — not
by baseline ceiling, address size, or thermometer resolution. Step 9 built a **validation-only
guard** (`val_ls_acc_pct > 60`). Step 10 tested it **prospectively** on four unseen datasets: it
predicted, before any test label was read, that **Spambase would fail** — and it did.
*A genuine prospective success.* **But** Step 13 showed what the guard predicts is largely a
**binary-inference artifact**, not a property of the objective. The guard has no role under
`count_log`.

### F. Failure diagnostics (Step 11)
Tested the natural hypothesis — that pairwise scoring is too coarse for what a RAM actually
reads (an `a`-bit address). **Refuted.** Decomposing the chain
`cB → RAM address-label MI → accuracy`: link (1) was **intact in both healthy and failing
regimes** (+0.900 vs +0.892), and Candidate B *improved* address MI even where it failed
(z = **+6.44**). The break was link (2): better addresses simply didn't yield accuracy
(+0.331 vs **−0.038**). This **removed the motivation for an a-tuple-aware objective** — cheaply,
before implementing one. Step 11 also reclassified **Spambase** as a degenerate/weak-model regime
(62% near-constant bits), leaving Satimage as the only genuine failure (n=1).

### G. Binary response diagnostics (Step 12)
Opened the response vector and found an **exact identity** (verified to ~1e-16):

```
accuracy = frac_correct_in_top_tie − frac_correct_tied_not_selected
```

so `frac_correct_in_top_tie` is exactly the **oracle tie-break ceiling**. Measured against it,
the minimal binary rule discards enormous accuracy in **every** regime: Satimage 0.393, USPS
0.396, Letter 0.331, PenDigits 0.159, Wine 0.871. In Satimage the address gain never reached the
response (z(tie fraction) −0.17 vs healthy −5.09). Spambase was 89% all-tied.

### H. Inference rule diagnostics (Step 13) — the pivot
Compared 7 rules on identical mappings:

| rule | accuracy | gain vs binary | tie-break loss | tie fraction |
|---|--:|--:|--:|--:|
| `binary_argmax` (Steps 3–12 protocol) | 0.6183 | — | 0.3471 | 0.582 |
| `binary_expected_tie` (random tie-break) | 0.6179 | **−0.0003** | 0.3471 | 0.582 |
| `binary_prior_tie` | 0.6872 | +0.0689 | 0.2782 | 0.582 |
| `count_raw` | 0.6516 | +0.0334 | 0.0004 | 0.001 |
| `count_norm` | 0.6705 | +0.0522 | 0.0000 | 0.000 |
| **`count_log`** | 0.7702 | **+0.1519** | **0.0000** | **0.000** |
| `bleaching` | 0.7930 | **+0.1747** | 0.0565 | 0.140 |

Three consequences:
- **The inference rule dominates**: +0.175 vs assignment effects of +0.01–0.07 — roughly **5×**.
- **Step 12's mechanism was wrong.** Random tie-breaking is *no better* than lowest-index
  (−0.0003). The loss is not bad arbitration; **binary quantization destroys the information
  needed to resolve ties**. Adding information fixes it (train prior alone: +0.069).
- **Satimage's failure disappeared** (harmful → 10/10 beating random mean under count rules), and
  the **healthy/failing taxonomy of Steps 8–12 inverted** — the one "failure" became the most
  reliable case. That taxonomy, and the guard predicting it, were **binary-rule artifacts**.

### I. Storage audit (Step 15)
The naive "count memory costs 8×" objection is wrong **in both directions**:
- **Counters are not small** (against counts): max counts 290–2066, needing **9–12 bits**; a naive
  `uint8` layout would silently truncate in 10/11 cells.
- **Sparsity rescues counts** (for counts): mean occupancy **0.123**. Address width decides the
  overhead — at `a=10` a 10-bit index dominates a ~10-bit counter (**~2.0×**); at `a=5` it can't
  amortise it (**~4.3×**). Like-for-like mean **2.82×**.
- Against the *currently implemented* dense boolean table, **sparse count memory is smaller in
  5/11 cells**.
- **Candidate B does not materially change storage** — the cost belongs to the protocol, not the
  mapping.

### J. `count_log` re-base (Step 16)
The clean benchmark under the decided protocol, plus a **class-blind RedundancyOnly control**
(the only new measurement; CandidateB/random figures reproduce Step 13 **exactly**, 165/165,
deviation 0.0):

| | mean gap | median | d | splits > random mean | > random **best** | cells positive |
|---|--:|--:|--:|:--:|:--:|:--:|
| **CandidateB_LS** | **+0.0133** | +0.0088 | **0.93** | **43/50** | **24/50** | **9/10** |
| RedundancyOnly_LS (control) | +0.0026 | +0.0034 | 0.48 | 39/50 | **4/50** | 8/10 |

The control is **also positive** — so *beating the random mean is a weak bar*, and part of the
effect is local search moving off a random partition rather than class-awareness. Candidate B
still wins head-to-head (**37/50 splits, 9/10 cells**, p=4.7e-4) and reaches the random **best**
far more often (**24/50 vs 4/50**) — but its margin over the control exceeds +0.005 in only
**4/10 cells**, driven by **Letter** (+0.044/+0.043). On Satimage T5_a5, Spambase, and PenDigits
T10_a10 a class-blind objective does essentially as well.

## 4. Final stable findings

1. **Candidate B (ClassRewardOnly) gives a small, consistent improvement under `count_log`**:
   mean gap **+0.0133** vs random mean, median +0.0088, effect size **d = 0.93**.
2. Positive in **43/50 splits** and **9/10 dataset/settings** (sign test p ≈ 1e-7); average
   percentile-rank 84.5.
3. It beats the class-blind **RedundancyOnly control directly in 37/50 splits** (9/10 cells,
   p ≈ 4.7e-4).
4. **Stronger top-mapping behaviour** than the control: reaches the random *best* in **24/50**
   splits versus **4/50**. Where the class-aware objective earns its keep is in finding *top*
   mappings, not merely above-average ones.
5. **The effect is not large enough to sell as a major accuracy improvement** (~+0.013 mean).
6. **The inference rule matters more than the assignment objective** — ~+0.175 vs ~+0.013, about
   **5×**.
7. **`binary_argmax` inflated assignment effects** (+0.0381 vs +0.0133) **and created artificial
   failures** (Satimage) — while being *less* consistent (33/50 splits, 6/10 cells, d=0.55 vs
   43/50, 9/10, d=0.93). It was inflating size and degrading reliability at the same time.
8. **`count_log` should be the primary practical evaluation protocol** — it is fully tie-free
   (tie fraction 0.000), deterministic, single-pass, and removes the confound entirely.
9. **`binary_argmax` should be retained only as a simplified quantum/reversible-friendly
   reference**, explicitly labelled, never as a claim basis.
10. **The class-aware advantage is regime-dependent**, concentrated where class structure is rich
    (Letter, 26 classes). Elsewhere a class-blind objective does about as well.

## 5. What claims are safe?

### Safe (supported by the evidence)
- A bit-to-RAM assignment problem in WiSARD **can be formulated as a constrained binary
  optimization problem** (balanced partitioning; QUBO/Ising-shaped).
- A **class-aware pairwise-MI objective produces small but consistent gains over random
  mappings** under `count_log` inference (+0.0133; 43/50 splits; 9/10 cells).
- **Inference protocol choice strongly affects assignment evaluation** — it can invert which
  datasets look "healthy" and inflate apparent effects.
- **Binary-response WiSARD can be dominated by tie artifacts** (58% of samples in a top-score
  tie; a 0.347 tie-break loss).
- **Count-aware inference reduces tie artifacts at moderate storage cost** (ties → 0.000;
  ~2× at a=10, ~4× at a=5).
- **The current penalized QUBO + SA implementation is not competitive with feasible-space local
  search** (Step 6: SA plateaued ~3 points below LS on the objective in 0/2 splits competitive;
  neither penalty nor budget scaling closed the gap).

### Weak / conditional (directionally supported, not established)
- Candidate B is **useful mainly in regimes with rich class structure** — the head-to-head margin
  over a class-blind control is meaningful in only 4/10 cells, driven by Letter. Suggestive; the
  class-count hypothesis has **not** been tested directly.
- The assignment objective may be **more useful for robustness / top-mapping selection than for
  large average accuracy gains** (24/50 vs 4/50 on random-best is the sharpest signal we have).
- The QUBO formulation **remains interesting as structural optimization**, especially if future
  solvers handle the equality constraints natively rather than via penalties.

### Unsafe (NOT supported — do not claim)
- **Quantum advantage.** Nothing in Steps 1–16 speaks to it; the entire line is classical.
- **Large accuracy improvement.** The honest figure is ~+0.013.
- **General WiSARD superiority.** Six small tabular datasets, one optimizer, one encoder family.
- **A final quantum WiSARD implementation.** None exists here.
- **That QUBO/SA is currently a better optimizer than classical local search.** The measured
  evidence says the opposite.
- **That Candidate B universally improves WiSARD.** It is null on Spambase and matched by a
  class-blind objective on several cells.

## 6. Relation to quantum computing

Two ambitions are routinely conflated. They have **different requirements**, and the distinction
determines what this line should do next.

### A. Quantum **optimizer** route
Use quantum annealing / QAOA / hybrid solvers to solve the **structural assignment QUBO**.
- WiSARD inference **stays classical** and can be count-aware.
- The assignment QUBO's variables and objective are **independent of the inference rule** — so
  **count memory does not block this route at all**, and Step 15's storage overhead is irrelevant
  to it.
- Current blocker is **formulation, not hardware**: penalty-based constraint handling is what
  makes SA underperform local search (Step 6). A constrained/hardware-compatible formulation is
  the prerequisite, and *more SA tuning is not*.

### B. Quantum / reversible **WiSARD** route
Represent the WiSARD (qRAM) model itself with qubits or reversible circuits.
- **Binary memory is far more natural** here — 1 bit per address slot.
- **Count memory complicates it materially**: ~2–5× storage and ~10–16-bit counters per slot.
- This is closer to the prior quantum WNN / qRAM literature and should be **treated as a separate
  research question**, not folded into the assignment study.

**Which the current evidence supports.** The **optimization-route framing (A)** is better
supported. The assignment problem is genuine, well-posed, and solver-agnostic; the inference rule
can be chosen on classical scientific merit without prejudicing it. Route B is not supported by
anything measured here — and the very protocol that makes it attractive (binary memory) is the
one Steps 12–13 showed **forfeits ~50% of reachable accuracy and distorts mapping comparison**.
That is an uncomfortable but important finding for route B, and it should be stated rather than
elided.

## 7. Strategic assessment: is this worth continuing?

**Cautiously, yes — but not as the paper it was originally imagined to be.**

- **Yes**, as a *bounded exploratory line* on quantum-compatible **structural optimization** for
  WiSARD. The problem is real, cleanly posed, and the negative results are informative.
- **Not yet as a strong performance paper.** ~+0.013 mean gain, rarely beating the random best,
  with part of it reproduced by a class-blind control.
- **Not as a quantum-advantage paper.** Nothing supports that, and Step 6 actively points away.
- **The strongest contribution so far is methodological**, not the objective:
  1. the **assignment formulation** itself (a clean QUBO-shaped structure-learning problem for
     WiSARD); and
  2. the **inference-protocol analysis** — that a binary-response WiSARD is tie-dominated, that
     this *inflates and distorts* structural comparisons, and that an entire healthy/failing
     dataset taxonomy can be an artifact of the decision rule. That result is transferable to
     anyone benchmarking WiSARD variants, and it was not obvious in advance.
- **The practical accuracy gain is small**, and the honest write-up should lead with the
  methodology rather than the gain.

A note on how this line behaved, which is itself evidence about its value: several confident
intermediate conclusions did not survive (redundancy objective → dead; a-tuple mismatch →
refuted; healthy/failing taxonomy → artifact; guard → predicts an artifact; Step 12's mechanism →
wrong). Each was caught by a cheap diagnostic rather than after a large investment. That is the
line working as intended, but it also means **the surviving positive claim is deliberately
small**, and it should not be inflated back up in the write-up.

## 8. Recommended next actions

### Path A — write-up / collaborator update *(recommended now)*
A concise technical note for **Felix and Claudio** covering:
- the assignment idea is **valid and well-posed** as constrained binary optimization;
- **Candidate B gives small but consistent gains** under `count_log` (+0.013; 43/50 splits;
  9/10 cells; beats a class-blind control 37/50);
- **binary inference created misleading artifacts** — it inflated the effect ~3×, manufactured
  the Satimage "failure", and forfeits ~50% of reachable accuracy; this is the most transferable
  finding;
- **QUBO/SA is not yet competitive** with feasible-space local search on this objective;
- the next quantum step needs **better constrained optimization, not more SA tuning**;
- the open question for them: **which QC ambition** (§6A vs §6B) is the target.

### Path B — one targeted experiment, later *(do not run now)*
Test whether the Candidate B advantage **scales with class count**, since Letter (26 classes) is
where it clearly beats the class-blind control:
- controlled **class-subset** experiments on Letter: 5, 10, 15, 20, 26 classes, holding encoding
  and settings fixed;
- `count_log` primary;
- three arms: **CandidateB vs RedundancyOnly vs Random** — the control is essential, since Step 16
  showed random alone is too weak a bar.
This would either give the objective a **real domain** ("class-aware assignment pays when classes
are many") or bound it further. It is the only cheap experiment that could still change the
story's shape.

## 9. Recommended title / framing

Ordered by how well each matches what the evidence actually supports:

1. **"Inference-Aware Evaluation of QUBO-Compatible WiSARD Partitioning"** — *best fit.* Leads
   with the methodological contribution (the strongest result) and keeps the assignment
   formulation central.
2. **"Bit-to-RAM Assignment as Structural Optimization in WiSARD Networks"** — accurate and
   neutral; leads with the formulation. Good if the framing should be the problem, not the
   finding.
3. **"Class-Aware Structural Assignment in WiSARD Networks: A QUBO-Compatible Study"** — accurate,
   but leads with the *smallest* stable result (the class-aware gain), so it slightly oversells.
4. **"Toward Quantum-Compatible Structural Optimization of Weightless Neural Networks"** —
   acceptable; "toward" and "compatible" are appropriately hedged. Risk: a reader may expect
   quantum results that do not exist.
5. **"When the Decision Rule Dominates the Structure: Tie Artifacts in Binary-Response WiSARD"** —
   the most honest reflection of the strongest finding, if the paper is pitched as methodological.

All avoid any advantage claim. **Titles to avoid:** anything with "Quantum Advantage",
"Outperforms", or "Optimal".

## 10. Final recommendation

1. **Freeze experiments now.** The line has reached a stable, coherent position; further runs
   would not change the headline, and the two open questions are strategic rather than empirical.
2. **Write the bounded result** — lead with the methodological finding (inference protocol
   dominates structural comparison; binary-response WiSARD is tie-dominated), and report the
   Candidate B gain honestly as small, consistent, and regime-dependent, with the class-blind
   control included.
3. **Send a careful update to Felix and Claudio** (Path A), including the §6 question, since it is
   theirs to answer.
4. **Only return to QUBO/QC implementation after deciding the target:** quantum *optimization of
   the assignment* (§6A — inference-agnostic, blocked on constrained formulation) versus
   *reversible/qRAM representation* of the model (§6B — where binary memory matters and the
   tie-artifact finding is an obstacle to confront, not a detail). Deciding this first avoids
   another cycle of work aimed at the wrong target.

*Prepared Step 17. No experiments run; all figures read from existing `results/`. Classical only;
`src/qubo_wizard/` untouched; no quantum-advantage claim.*
