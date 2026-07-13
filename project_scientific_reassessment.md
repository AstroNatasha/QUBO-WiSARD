# QUBO-WiSARD — Global Scientific Re-assessment

**Read-only assessment.** No manuscript, result, or bibliography files were modified.
Citations are explicitly out of scope for this pass. This report evaluates the
scientific coherence of the project and the current full-paper draft in
`paper_fullpaper/`, and recommends the next non-citation steps.

Date: 2026-07-13

---

## 1. Current scientific story

**QUBO-WiSARD is a post-training structural-compression method for WiSARD weightless
neural networks.** A WiSARD classifier is one discriminator per class, each a bank of
independent RAM nodes that memorize binarized input patterns. After a discriminator is
trained, many of its RAMs are redundant. QUBO-WiSARD asks a purely structural question:
*which already-trained RAM nodes should remain active at inference?* Each RAM is a binary
decision variable (keep/remove), and selection is cast as a class-specific Quadratic
Unconstrained Binary Optimization problem combining (i) a per-RAM discriminative utility,
(ii) a pairwise redundancy penalty, and (iii) an explicit cardinality (compression-budget)
term. One QUBO is built and solved per class, independently.

Three framing commitments define the contribution and are now consistent across the
manuscript:

- **It is compression, not accuracy improvement.** The method never retrains the
  classifier and never modifies stored RAM contents; it only applies a RAM-selection mask.
  The full uncompressed WiSARD ("Full") is the **upper reference**, not a competitor to be
  beaten.
- **The decisive comparison is QUBO vs Random at a fixed RAM budget.** Because Random
  retains the same number of RAMs, any QUBO advantage isolates *selection quality* from the
  effect of reducing model size.
- **Representation quality and selection quality are distinct axes.** Full accuracy
  measures the representation; QUBO$-$Random measures selection; Full$-$QUBO measures
  compression damage; variables/couplers/time measure cost. A better encoding can raise
  Full, Random, and QUBO together and thereby *shrink* the QUBO$-$Random gap — which is not
  a regression of the optimizer but a consequence of leaving it less headroom.

A second, equally important result is that **the WiSARD representation must be designed per
input domain, while the QUBO formulation is domain-general.** The image configuration
(uniform thermometer $T=3$, address size $a=28$; $R=84$ RAMs/class) is well-sized for
784-pixel inputs but *collapses* on low-dimensional tabular data — a 16-feature dataset
yields $d_{\mathrm{eff}}=48$ and only $R=\lfloor48/28\rfloor=1$ RAM per class, a degenerate
QUBO. Tabular data instead need a higher resolution and a data-adaptive threshold
placement: the recommended tabular protocol is a **Gaussian thermometer $T=20$, $a=20$**
($R=16$ for PenDigits/Letter, $R=36$ for Satimage), with a **quantile** thermometer as a
near-equivalent, distribution-free alternative.

Empirically, under the image protocol QUBO-WiSARD preserves near-uncompressed accuracy
while removing about one fifth of the RAMs (EMNIST at $\kappa=0.8$: Full $0.9484$, QUBO
$0.9464$, Random $0.9447$) and exceeds Random at the same budget. Under the recommended
tabular protocol it beats Random in **8 of 9** dataset--$\kappa$ settings, with the
advantage concentrated where compression is aggressive or the task is hard (Letter
Recognition, 26 classes, is the clearest case; PenDigits is near-saturated; Satimage at
$\kappa=0.9$ has essentially no headroom). A cost-controlled encoding ablation at fixed
$T=20,a=20$ (identical QUBO size across encodings) shows Gaussian/quantile lifting mean
Full from $0.891$ to $\approx0.931$ and mean QUBO from $0.875$ to $\approx0.921$, while the
QUBO$-$Random gain *falls* from $+0.020$ to $+0.004$ — the representation-vs-selection
mechanism made concrete.

**All optimization uses classical simulated annealing** (via `dwave-neal`, $500$ reads
$\times 2000$ sweeps). The formulation is QUBO/Ising-compatible and the per-class instances
are compact ($R$ variables, $R(R-1)/2$ couplers, size controlled by the architecture), but
**no quantum advantage is claimed** and no physical quantum hardware is used. In one
sentence: *QUBO-WiSARD is a compact, encoding-aware, QUBO/Ising-compatible formulation of
post-training RAM selection in WiSARD, evaluated against random selection at fixed budgets
across two input domains with classical annealing.*

---

## 2. Dataset sufficiency

**Completed datasets.** Image: MNIST (784 feat, 10 cls), EMNIST Digits (784, 10) — both on
a $20{,}000/5{,}000$ subset. Tabular: PenDigits (10{,}992 samples, 16 feat, 10 cls), Letter
Recognition (20{,}000, 16, 26), Satimage (6{,}430, 36, 6).

**Is this enough for a coherent first full-paper version?** **Yes.** The five datasets are
sufficient to establish every claim the paper makes: (a) the two-protocol thesis (image
works at $T=3,a=28$; tabular collapses there and needs $T=20,a=20$); (b) QUBO $>$ Random at
fixed budget in the large majority of settings and across both domains; (c) the
representation-vs-selection distinction, demonstrated cleanly by the encoding ablation; and
(d) the "when is selection useful" story, for which the set already spans a hard case
(Letter), a saturated case (PenDigits), and a no-headroom case (Satimage).

**Strengths.** Two genuinely different input domains; a wide span of raw dimensionality
($16$–$784$) and class counts ($6$–$26$); all are standard, reproducible WNN/tabular
benchmarks; and the set was *chosen to exhibit different headroom regimes*, which is
exactly what the representation-vs-selection narrative needs.

**Weaknesses.** The two image datasets are both digit recognition (EMNIST Digits overlaps
MNIST in domain), so the image evidence is narrow. All five are relatively easy, mature
benchmarks; only Letter Recognition strongly stresses selection. There is no
higher-dimensional or higher-class tabular dataset, and no non-digit image dataset. Results
rest on $n=5$ seeds.

**Would more datasets materially strengthen the paper?** Only *marginally* at this stage.
The core theses are already demonstrated; additional datasets would broaden external
validity but would not change the conclusions. The clearest gaps (a second, non-digit image
task; a harder/higher-dimensional tabular task) are breadth, not correctness, issues.

**Would more datasets risk delaying/destabilizing the paper?** **Yes.** Adding datasets
means new loader validation, re-running the full 5-seed × 3-$\kappa$ pipeline (and the
encoding ablation to keep the tabular story symmetric), regenerating every migrated table
and figure, and re-checking the mechanism/representation-vs-selection numbers. The current
results are internally consistent and audited; expanding now reopens all of that.

**If additional datasets were added, at most two, justified:**
- **OptDigits (Optical Digits, 8×8 = 64 tabular features, 10 classes)** — already shown
  feasible in the earlier feasibility analysis; it is the natural bridge between the image
  and tabular protocols (an "image-as-tabular" case) and would test whether a
  moderate-dimension tabular input behaves as the theory predicts. Lowest-risk addition.
- **A higher-dimensional / harder tabular dataset** (e.g., a Statlog-class problem with
  more features or classes) to complement Letter Recognition as a second strong-headroom
  case and reduce reliance on a single "clearest" example.

If no datasets are added, the justification is simply that the five current datasets
already prove the paper's claims, are audited and internally consistent, and adding more
trades certainty for marginal breadth.

---

## 3. Priscila feedback checklist

| Theme | Suggestion | Addressed by | Supporting folder | Status |
|---|---|---|---|---|
| Alternative thermometer encodings | Test encodings beyond uniform (Gaussian, distributive/quantile) | Cost-controlled ablation of Uniform vs Quantile vs Gaussian at fixed $T=20,a=20$ | `tabular_encoding_ablation_T20_a20/` (plan in `encoding_extension_plan/`) | **Fully addressed (experimentally)** |
| Optimization cost | Characterize the computational cost of the QUBO optimization | Variables ($R$), couplers ($R(R-1)/2$), per-class solve times, and the architecture-to-QUBO scaling ($R=\lfloor d_{\mathrm{eff}}/a\rfloor$); QUBO solving identified as the dominant cost | `optimization_cost_summary/`, `tabular_encoding_ablation_T20_a20/`, `final_protocol_decision/` (cost figure) | **Addressed** (caveat: image per-$\kappa$ times are estimated) |
| Generalization beyond the current setting | Consider whether the method generalizes (other models / broader use) | Conceptual note only; no experiments | `generalization_note/` | **Partially addressed → future work** |

**What the manuscript should say.**
- *Encodings:* present the ablation as a first-class result — three encodings at identical
  QUBO size, Gaussian headline with quantile near-equivalent, and the key point that better
  encodings raise all methods and shrink the gap. (Already in §05/§06/§07.)
- *Cost:* state that QUBO size is architecture-controlled and that solving dominates cost;
  keep the explicit caveat that image per-$\kappa$ times are estimated. (Already in §06/§07;
  ensure the caveat also appears in the reproducibility appendix.)
- *Generalization:* keep as a clearly-labelled **future-work / conceptual** direction; do
  **not** present it as an experimental result (no non-WiSARD experiments were run).

---

## 4. Leandro Santiago feedback checklist

| Theme | Suggestion | Addressed by | Supporting folder | Status |
|---|---|---|---|---|
| $T=3$ works for image | Keep $T=3$ for MNIST/image | Retained as the image protocol; image results confirm near-Full accuracy under compression | `current_results_overview/`, `final_protocol_decision/` | **Fully addressed** |
| Tabular needs larger resolution | Low-dimensional tabular needs larger thermometer resolution | Showed $T=3,a=28$ collapses ($R=1$) on 16-feature data; raised resolution | `tabular_T15_a20/`, `tabular_T20_a20/` | **Fully addressed** |
| $T\approx10$–$20$, tuple $\approx20$ | Use $T$ around 10–20 and address/tuple size $\approx20$ | Adopted $T=15,a=20$ then $T=20,a=20$; feasibility ($R\geq10$) and $T15\!\to\!T20$ study | `tabular_T15_vs_T20/`, `tabular_mechanism_analysis/` | **Fully addressed** |
| Do not force image protocol on tabular | Use a domain-appropriate configuration | Two-protocol methodology; image $T=3,a=28$, tabular Gaussian $T=20,a=20$ | `final_protocol_decision/`, `consolidated_feedback_response/` | **Fully addressed** |

**What the manuscript should say.** The design study (§05) already tells this exactly:
$T=3,a=28$ is the *image* protocol; it collapses on tabular data ($R=1$); $T=15,a=20$
restores feasibility; $T=20,a=20$ improves representation; the final tabular protocol is
Gaussian $T=20,a=20$. Leandro's guidance is fully reflected and is arguably the backbone of
the paper's two-protocol thesis.

---

## 5. Remaining scientific risks (citations excluded)

| Risk | Classification | Note |
|---|---|---|
| $n=5$ seeds (weak statistics) | **Acceptable limitation** (optional strengthening: more seeds) | Already caveated; two-sided $p<0.05$ unreachable, so effect size + consistency are reported. Honest and defensible. |
| Limited datasets (5) | **Acceptable limitation / future work** | Sufficient for the claims (see §2); breadth, not correctness. |
| No non-QUBO pruning/selection baseline | **Optional strengthening (highest value)** | The most likely reviewer ask: how does QUBO compare to a greedy utility ranking or a standard importance heuristic? Currently only Random is the baseline. Acceptable for a first paper, but a single greedy baseline would materially harden the "selection quality" claim. |
| No physical quantum hardware | **Acceptable limitation / future work** | Explicitly not claimed; framed as compatibility only. |
| Fixed $\alpha,\beta,\lambda$ | **Acceptable limitation / optional strengthening** | A small sensitivity sweep would pre-empt "did you tune these?" but is not required; they are fixed across all datasets, which supports the robustness claim. |
| No joint multi-class QUBO | **Future work** | Clearly scoped; per-class independence is a deliberate, stated choice. |
| Gaussian vs quantile difference small | **Acceptable limitation** | Handled cautiously throughout; not overclaimed. |
| Image optimization times partly estimated | **Acceptable limitation (must remain clearly labelled)** | Estimated as per-seed total / 3; already flagged with $\dagger$. Ensure the caveat also lands in the reproducibility appendix. |
| Objective (redundancy-component) ablation not integrated | **Optional strengthening / decision needed** | Exists only for the image experiments (`paper/` exp06), not migrated. Either migrate and present it, or keep the redundancy claim as motivated rather than ablated. |

**No item is "must fix before continuing" on scientific grounds.** The only genuine
must-do items are *manuscript-completeness* (empty appendices, unreferenced TBD tables) —
addressed in §7 — not scientific defects.

---

## 6. Should we add more datasets now?

**Recommendation: Option A — do not add more datasets now; finish the manuscript with the
current five.** If a broader benchmark is later desired, pursue **Option C** (expand after
the current draft is stable), not Option B.

**Justification.** The five datasets already establish every claim (two protocols, QUBO $>$
Random at fixed budget in both domains, representation-vs-selection, and the when-useful
story). The results are internally consistent and have passed a consistency audit. Adding
datasets now would force a full re-run of the pipeline and encoding ablation, regeneration
of all migrated tables/figures, and re-verification of the mechanism numbers — reopening a
settled, audited result set for marginal gains in breadth rather than any change in
conclusions. The higher-leverage next work is completing the manuscript (appendices,
consistency, optionally a single greedy baseline), not widening the dataset set.

**If Option B/C is nonetheless chosen**, add at most **OptDigits** (image-as-tabular bridge;
already feasible, lowest risk) and optionally **one harder/higher-dimensional tabular
dataset** as a second strong-headroom case beside Letter Recognition — but do this *after*
freezing the current draft, so the current results remain the stable core.

---

## 7. Next non-citation tasks (recommended order)

1. **Fill the three appendices** from `experiments/` (currently ~20-word stubs):
   `a_dataset_details` (samples, features, classes, splits, $d_{\mathrm{eff}}$, $R$, QUBO
   size per dataset/protocol); `b_complete_results` (per-dataset/seed/$\kappa$ tables from
   the detailed CSVs; place the full 27-cell encoding ablation here); `c_reproducibility`
   (seeds, splits, preprocessing, $\alpha=3,\beta=0.2,\lambda=1.5$, SA $500\times2000$ via
   `dwave-neal`, output-file locations, and the image opt-time-estimate caveat).
2. **Reconcile / drop the TBD tables** `tables/dataset_plan.tex` and
   `tables/main_benchmark.tex` (both still "TBD" and unreferenced by any section): either
   replace with the real dataset table already in §04 / the `final_protocol_table`, or
   remove them.
3. **Decide on the objective (redundancy) ablation:** migrate the image
   redundancy-component result into `paper_fullpaper/` and present it, or leave the
   redundancy term as motivated. Record the decision.
4. **Freeze the result tables/figures** as canonical (they are audited); avoid further
   result edits once appendices reference them.
5. **Compile in Overleaf** (no local LaTeX toolchain here): verify floats, table widths
   (several migrated tables use `table*`), and figure rendering; fix overfull boxes / float
   placement.
6. **Global consistency audit of the full draft** (extend the existing audit to the prose):
   confirm no residual universal-config claims, no QUBO-beats-Full phrasing, only the five
   datasets, and consistent numbers between prose, tables, and figures.
7. **Style / flow revision pass** for register consistency across the eight rewritten
   sections.
8. *(Optional strengthening, if scope allows before submission)* add a single **greedy
   utility-ranking baseline** alongside Random, and/or a small **$\alpha,\beta,\lambda$
   sensitivity** check — the two highest-value optional experiments from §5.

*(Citations / bibliography are deliberately excluded and will be handled manually.)*

---

## 8. Final recommendation

- **Is the project scientifically coherent?** **Yes.** The contribution is clearly scoped
  (post-training structural compression; RAM selection as a class-wise QUBO), the framing is
  internally consistent (Full = reference; QUBO vs Random at fixed budget; representation vs
  selection), the two-protocol result directly answers Leandro's feedback, and Priscila's
  encoding and cost points are addressed experimentally (generalization appropriately left
  as future work). No claim is overstated; classical-SA-only and no-quantum-advantage are
  stated plainly.
- **Should the manuscript proceed without more datasets?** **Yes.** The five datasets are
  sufficient; adding more now would destabilize an audited result set for marginal breadth.
  Defer any expansion (Option C) until after the draft is stable.
- **Immediate next step.** **Fill the three appendices** from the completed experiment
  folders (§7, task 1), then reconcile/drop the two TBD tables and decide on the objective
  ablation. These are manuscript-completeness tasks with no scientific risk and unblock a
  first end-to-end Overleaf compile.

*Assessment only — no files were modified except this report.*
