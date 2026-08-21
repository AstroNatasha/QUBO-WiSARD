# Research Plan — QUBO-Optimized Input-Bit-to-RAM Assignment in WiSARD

**Status:** planning only. No code, no experiments, and no changes to the current
QUBO-WiSARD manuscript or result files. This document scopes a *new* research branch
suggested by Felix: optimizing the assignment of encoded input bits to RAM nodes with a
QUBO cost function, as a structure-learning step that precedes training.

Date: 2026-07-14

---

## 1. Problem definition

**A. Current QUBO-WiSARD — post-training RAM-node *selection*.**
A WiSARD is trained normally with a *fixed, random* input-bit-to-RAM assignment (each RAM
reads a random tuple of $a$ bits). After training, a class-specific QUBO selects *which
RAM nodes to keep* at inference. The optimization variables are RAMs ($w_r\in\{0,1\}$),
the memories are frozen, and the mapping of bits to RAMs is never touched. This is a
**compression** problem on a trained model.

**B. New idea — pre-training *assignment* (structure learning).**
Instead of selecting RAMs after training, optimize *how encoded input bits are grouped
into RAMs* **before** training. The variables are bit-to-RAM assignments
($x_{i,r}\in\{0,1\}$); the objective encourages each RAM to read an informative, mutually
diverse tuple of bits. This changes the WiSARD *architecture* itself, so training must be
(re)done under the chosen assignment. This is a **structure-learning / design** problem,
not a post-training compression problem.

| | A. Current (RAM selection) | B. New (bit assignment) |
|---|---|---|
| When | after training | before training (structure learning) |
| Variables | $w_r$ (keep/remove RAM $r$) | $x_{i,r}$ (bit $i$ → RAM $r$) |
| # variables | $R$ per class | $\sim d_{\mathrm{eff}}\times R$ |
| Touches memories? | no (frozen) | yes — retrain under new mapping |
| Goal | compress a trained model | design a better feature grouping |
| Shared across classes? | per-class QUBO | likely one shared mapping (see §10) |

The two are complementary: A prunes a fixed structure; B tries to build a better
structure. They could eventually be combined (optimize assignment, then select RAMs).

---

## 2. Variables

Let $i \in \{1,\dots,d_{\mathrm{eff}}\}$ index the encoded input bits (after thermometer
encoding) and $r \in \{1,\dots,R\}$ index the RAM nodes. Define binary variables
$$
x_{i,r} =
\begin{cases}
1 & \text{if input bit } i \text{ is assigned to RAM } r,\\
0 & \text{otherwise.}
\end{cases}
$$
A full assignment is a $d_{\mathrm{eff}}\times R$ binary matrix. In the standard WiSARD,
each RAM reads $a$ bits and each bit feeds exactly one RAM, so a valid assignment is a
partition of the bits into $R$ groups of size $a$ (with $d_{\mathrm{eff}} = R\cdot a$ when
no bits are discarded).

---

## 3. Constraints

**Each bit assigned to exactly one RAM (one-hot per bit):**
$$
\sum_{r=1}^{R} x_{i,r} = 1 \qquad \forall i.
$$

**Each RAM receives exactly $a$ bits (capacity per RAM):**
$$
\sum_{i=1}^{d_{\mathrm{eff}}} x_{i,r} = a \qquad \forall r.
$$

These two families make the assignment a balanced partition (each RAM an $a$-tuple, each
bit used once). Consistency requires $d_{\mathrm{eff}} = R\cdot a$; with the current
$R=\lfloor d_{\mathrm{eff}}/a\rfloor$ a few leftover bits are normally discarded, which is
compatible with the constraints if we treat the discarded bits explicitly (see below).

**Full-use vs. subset-selection.** Two regimes are worth distinguishing:
- *Full use:* every bit is used exactly once (the constraints above). This is a pure
  *grouping* problem — accuracy depends only on which bits share a RAM.
- *Subset selection (compression):* relax the one-hot equality to
  $\sum_r x_{i,r}\le 1$, allowing some bits to be **dropped**. This yields a smaller,
  compressed encoding and makes a per-bit *relevance* reward meaningful (see §5), at the
  cost of a harder, larger search. A useful middle ground for later work; the first
  prototype should use **full use** to keep the objective simple.

---

## 4. Objective candidates

Possible QUBO terms (to be combined and weighted; not all needed at once):

- **Relevance term** — prefer assigning discriminative bits (high per-bit relevance
  $u_i$). *Note:* under full-use constraints this term is constant (each bit is used
  once), so it is only meaningful in the subset-selection regime.
- **Redundancy term** — discourage placing highly correlated bits in the *same* RAM, so
  each RAM's $a$-tuple spans diverse information and addresses more of the input space.
- **Diversity / balance term** — distribute discriminative bits across RAMs so no RAM is
  uniformly weak (avoid concentrating all informative bits in a few RAMs).
- **Class-aware term** — use per-class relevance/redundancy so the grouping captures
  class-discriminative structure (global aggregation or per-class mappings; see §10).
- **Hardware-aware term** — implicitly, keep $d_{\mathrm{eff}}$ and $R$ small so the QUBO
  is tractable for classical SA and, later, small enough for quantum-annealing / QAOA
  tests (this is a design constraint on the *instance size*, not an energy term).

The dominant, always-meaningful signal in the full-use regime is the **redundancy
(within-RAM diversity)** term; relevance and balance become important mainly in the
subset and class-aware variants.

---

## 5. Mathematical formulation (first candidate — not final)

Let $u_i \ge 0$ be the estimated *relevance* of bit $i$ and $c_{i,k}\in[0,1]$ the
*redundancy* (e.g. absolute correlation or mutual information) between bits $i$ and $k$,
both estimated on training/validation data only (see §10 on leakage). A first candidate
QUBO to **minimize** is:

$$
E(\mathbf{x}) \;=\;
\underbrace{\beta \sum_{r=1}^{R}\ \sum_{i<k} c_{i,k}\, x_{i,r}\,x_{k,r}}_{\text{redundancy: penalize correlated bits sharing a RAM}}
\;-\;
\underbrace{\alpha \sum_{i,r} u_i\, x_{i,r}}_{\text{relevance (subset variant only)}}
\;+\;
\underbrace{\lambda_1 \sum_{i}\Big(\sum_{r} x_{i,r}-1\Big)^{2}}_{\text{one-hot per bit}}
\;+\;
\underbrace{\lambda_2 \sum_{r}\Big(\sum_{i} x_{i,r}-a\Big)^{2}}_{\text{capacity per RAM}} .
$$

Expanding the penalty squares (using $x^2=x$) produces the diagonal and quadratic
coefficients of a standard QUBO. The redundancy term is the substantive objective: it is a
weighted, per-RAM "correlated pairs together" penalty, which pushes each RAM toward an
$a$-tuple of mutually diverse bits. **In the full-use regime the relevance term is
constant and can be dropped**; it is retained here only for the subset-selection variant
(replace the one-hot equality with $\sum_r x_{i,r}\le 1$).

**Connection to known problems.** This is essentially a *balanced graph-partitioning /
quadratic-assignment*-flavored objective (partition bits into equal-size groups minimizing
within-group correlation). Such problems are NP-hard and generate dense quadratic
couplings, which is exactly why the scale analysis below matters.

*This is a first formulation for prototyping; the exact relevance/redundancy definitions,
the balance term, and the class-aware variant are open (see §10) and expected to change.*

---

## 6. Scale analysis

Number of assignment variables $\approx d_{\mathrm{eff}}\times R$. Constraint penalties
add many quadratic couplers: the one-hot term couples the $R$ variables of each bit
($\sim d_{\mathrm{eff}}\cdot\binom{R}{2}$), and the capacity term couples all
$d_{\mathrm{eff}}$ variables of each RAM ($\sim R\cdot\binom{d_{\mathrm{eff}}}{2}$) — the
latter dominates and grows quadratically in $d_{\mathrm{eff}}$.

| Setting | $d_{\mathrm{eff}}$ | $R$ | $a$ | $x$-variables | constraint couplers (order) |
|---|--:|--:|--:|--:|--:|
| **Image** (MNIST/EMNIST, $T=3$) | 2352 | 84 | 28 | **197,568** | $\sim2.4\times10^{8}$ |
| Tabular ($T=5,a=5$) | 80 | 16 | 5 | 1,280 | $\sim6.0\times10^{4}$ |
| Tabular ($T=5,a=10$) | 80 | 8 | 10 | 640 | $\sim2.8\times10^{4}$ |
| Tabular ($T=10,a=5$) | 160 | 32 | 5 | 5,120 | $\sim4.9\times10^{5}$ |
| Tabular ($T=10,a=10$) | 160 | 16 | 10 | 2,560 | $\sim2.2\times10^{5}$ |
| Toy ($d_{\mathrm{eff}}=20,a=5$) | 20 | 4 | 5 | **80** | small |
| Toy ($d_{\mathrm{eff}}=40,a=5$) | 40 | 8 | 5 | **320** | small |
| Toy ($d_{\mathrm{eff}}=40,a=8$) | 40 | 5 | 8 | 200 | small |

**Conclusions.**
- The **image protocol is far too large** for a first proof of concept ($\sim2\times10^5$
  variables, $\sim10^8$ couplers) — exclude it initially.
- A **small tabular prototype** (PenDigits/Letter with $T=5$, $a=5$ or $a=10$) gives
  $\sim0.6$–$1.3$k variables — feasible for simulated annealing, useful for a
  random-vs-QUBO mapping comparison.
- A **toy subset** ($20$–$40$ bits, $R=4$–$8$, $a=5$; $80$–$320$ variables) is small
  enough for **exact / brute-force** verification and for a first D-Wave/QAOA-scale test.

---

## 7. Baselines

- **Random WiSARD mapping** (the standard WiSARD): random bit-to-RAM assignment; the
  natural null model, averaged over multiple random seeds to get a distribution.
- **QUBO-optimized mapping**: the assignment from solving the QUBO above.
- **Greedy heuristic mapping** (optional): e.g. iteratively fill RAMs with the most
  relevant remaining bit that is least correlated with the bits already in that RAM — a
  cheap, interpretable competitor to the QUBO.
- **Random-mapping distribution**: report mean ± spread over seeds, so a QUBO gain is
  judged against the *variance* of random assignments, not a single draw.

The decisive comparison mirrors the current paper's philosophy: **QUBO mapping vs. random
mapping at the same $R$ and $a$** (same architecture size, different bit grouping).

---

## 8. Evaluation protocol (initial)

1. Choose a small dataset (toy synthetic first, then reduced PenDigits/Letter).
2. Encode inputs with a thermometer at a small $T$; fix $a$ and hence $R$.
3. On the **training/validation** split only, estimate per-bit relevance $u_i$ and
   pairwise redundancy $c_{i,k}$.
4. Build and solve the assignment QUBO to obtain $\mathbf{x}^\ast$ (a partition of bits
   into RAM tuples).
5. **Train a WiSARD** using the optimized mapping.
6. Compare against **random mappings** (same $R$, same $a$, several seeds) and optionally
   the greedy mapping.
7. Evaluate: **test accuracy**, RAM count $R$, QUBO size (variables, couplers), and solve
   time. The headline question is whether the QUBO mapping beats random mappings at the
   same architecture size, and by how much relative to random-seed variance.

---

## 9. Solver strategy

**Stage 1 — correctness & feasibility (toy instances).**
- Exact brute force where tractable ($d_{\mathrm{eff}}\le \sim40$, small $R$) to validate
  that the QUBO's optimum matches the intended combinatorial solution.
- Simulated annealing via `dwave-neal` (and/or OpenJij) for the small tabular prototype;
  reuse the existing solver abstraction (`src/qubo_wizard/solver.py`).

**Stage 2 — heuristic comparison.**
- Compare the SA/exact solution and downstream accuracy against the greedy heuristic, to
  check whether the QUBO buys anything over a simple constructive method.

**Stage 3 — hardware-oriented (only if Stages 1–2 are promising).**
- Map the toy QUBO to Ising form and evaluate on a quantum annealer (D-Wave) or a QAOA
  simulator, purely as a feasibility/benchmark exercise. As in the current paper, **no
  quantum advantage would be claimed**; the point is instance compatibility and size.

---

## 10. Risks and open questions

- **Scale.** The QUBO grows as $d_{\mathrm{eff}}\times R$ variables with dense constraint
  couplers; it explodes for realistic encodings (see §6). Prototyping must stay tiny.
- **Objective–accuracy gap.** The objective optimizes *bit statistics* (relevance,
  within-RAM redundancy), which are only a proxy for final WiSARD accuracy. Better bit
  grouping by these proxies may not translate into better test accuracy — this is the
  central scientific risk and the first thing to test.
- **Constraint penalties.** The one-hot and capacity penalties introduce many quadratic
  terms and require tuning $\lambda_1,\lambda_2$ large enough to enforce feasibility
  without swamping the objective; infeasible solutions (bits assigned to 0 or $>1$ RAMs, or
  wrong RAM sizes) must be detected and repaired/rejected.
- **Relevance is constant under full use.** As noted, a per-bit relevance reward only
  matters in the subset-selection variant; decide early whether the prototype targets
  grouping (full use) or compression (subset).
- **Global vs. per-class mapping.** A single shared bit-to-RAM mapping keeps one QUBO but
  may not suit all classes; per-class mappings multiply the cost by $C$ and complicate
  training (WiSARD normally shares one input permutation across discriminators). Start with
  a **single shared mapping**.
- **Data leakage.** Relevance and redundancy must be estimated on **train/validation only**
  (never test), consistent with the current pipeline; the mapping is chosen before test-time
  evaluation.
- **Symmetry / degeneracy.** RAMs are interchangeable, so the assignment QUBO has large
  permutation symmetry (many equivalent optima), which can slow solvers; note it and
  consider symmetry-breaking for larger instances.

---

## 11. Minimal first implementation plan (no code yet)

Create a **new, separate** experiment folder (does not touch the current pipeline or the
manuscript):

```
experiments/bit_to_ram_assignment_qubo/
├── assignment_features.py   # estimate per-bit relevance u_i and pairwise redundancy c_{i,k}
│                            # (train/val only), given an encoded dataset
├── assignment_qubo.py       # build the QUBO dict from u, c, and (R, a, lambdas)
│                            # per the first formulation in §5
├── solve_assignment.py      # solve via exact brute force (tiny) or dwave-neal SA;
│                            # decode x* into a bit-to-RAM partition; check feasibility
├── run_toy_assignment.py    # end-to-end toy driver: encode -> features -> QUBO -> solve
│                            # -> train WiSARD with mapping -> compare vs random mappings
└── README.md                # scope, how to run, and the toy instance description
```

Start with a **tiny synthetic instance** (or a reduced PenDigits: few features, $T=5$,
$a=5$, $R\le 8$) so that exact verification is possible and the whole loop is cheap. Reuse
`src/qubo_wizard/` (WiSARD, solver) rather than reimplementing.

---

## 12. Deliverables (first milestone)

1. **This plan document** (`docs/bit_to_ram_qubo_assignment_plan.md`).
2. A **toy QUBO formulation** implemented and validated on a tiny instance (exact optimum
   reproduced).
3. An **exact-vs-SA comparison** on the toy instance (do the solvers agree; how does SA
   scale).
4. A **random-vs-QUBO mapping accuracy comparison** on the small tabular prototype (same
   $R$, $a$; QUBO mapping vs. a distribution of random mappings).
5. A **scale report** quantifying variables/couplers/solve time across settings, confirming
   which instance sizes are tractable.
6. A **short note to Felix** summarizing what was tested, whether the QUBO mapping beats
   random mappings at fixed architecture size, and whether the direction warrants scaling
   up (and if so, how to control instance size).

---

*Planning document only. No code was written, no experiments were run, and the current
QUBO-WiSARD manuscript and result files are untouched. This branch is independent of and
complementary to the post-training RAM-selection method in the main paper.*
