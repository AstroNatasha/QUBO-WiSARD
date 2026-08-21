# `paper_fullpaper/` — Content-Writing Plan

**Planning document only. No manuscript files were modified; no content rewritten;
no experiments run.** Based on a read-only inspection of `paper_fullpaper/` and the
completed result folders under `experiments/`.

Date: 2026-07-13

---

## 1. Current manuscript structure

`\documentclass{article}`, `\bibliographystyle{IEEEtran}`, entry `main.tex`.
Active `\input` order:

| # | File | Words | Role |
|---|---|--:|---|
| — | `sections/00_abstract` | 131 | Abstract |
| 1 | `sections/01_introduction` | 882 | Introduction |
| 2 | `sections/related_works` | **5** | Related work (**stub**) |
| 3 | `sections/02_background` | 239 | Background |
| 4 | `sections/03_qubo_wisard` | 3738 | Proposed method (formulation) |
| 5 | `sections/04_experimental_methodology` | 2633 | Experimental methodology |
| 6 | `sections/05_design_study` | 537 | Design-space exploration |
| 7 | `sections/06_main_results` | 724 | Results |
| 8 | `sections/07_analysis` | 969 | Discussion |
| 9 | `sections/10_conclusion` | 427 | Conclusion |
| A | `appendices/a_dataset_details` | 21 | **stub** |
| B | `appendices/b_complete_results` | 17 | **stub** |
| C | `appendices/c_reproducibility` | 18 | **stub** |

Commented-out in `main.tex` (files absent): `08_quantum_discussion`,
`09_limitations_future_work` (their content currently lives inside `07_analysis`).

Assets already staged (from the sync step, not yet referenced):
- `tables/`: blueprint `dataset_plan`, `encoding_study`, `main_benchmark` (2 are TBD);
  migrated real `final_protocol_table`, `final_recommended_results`,
  `encoding_ablation_summary`, `tabular_summary`, `t15_vs_t20_comparison`.
- `figures/`: `final_decision/` (6), `encoding_ablation/` (3), `structural/` (3).
- `references.bib` (30 merged entries), `references_overleaf_original.bib` (provenance).

---

## 2. Sections already usable (keep, light edits)

- **`00_abstract`** — already reflects the revised narrative (binary response,
  thermometer, multi-dataset, random baseline, Ising compatibility). Polish only:
  add the two-protocol point and the representation-vs-selection framing.
- **`01_introduction`** — strong framing of QUBO-WiSARD as a **post-training**
  structural optimizer, RAM-as-binary-variable, classical SA + Ising compatibility,
  design-space motivation, honest "no quantum-advantage claim." Usable; extend the
  contributions/design-study list to include the **input-domain encoding** finding
  (image vs tabular) and the **representation-vs-selection** distinction.
- **`03_qubo_wisard`** (formulation) — utility, redundancy, cardinality QUBO, sparse
  memory, complexity/quantum scalability. **Encoding-agnostic and solid**; the QUBO
  math does not change. Only edit: its closing paragraph (≈ line 607) declares
  `T=3, a=28` the single favorable config — soften to "protocol-dependent" and defer
  the choice to the methodology/design sections (see §10 inconsistency 1).
- **`07_analysis`** (discussion) — "why it works," structural redundancy,
  accuracy-vs-complexity, quantum implications, limitations — mostly aligned and
  reusable. Needs **two additions** (see §6): a representation-vs-selection
  subsection (the headroom mechanism) and the fixed-cost encoding-quality result.
- **`10_conclusion`** — aligned (post-training, random baseline at fixed budget,
  redundancy, solver-independence, Ising). Light edits for the two protocols +
  encoding finding + representation/selection.

## 3. Sections that are outdated (contradict the target story — rewrite)

- **`02_background`** — states *"the main benchmark uses T=3, following … WiSARD/DWN
  literature."* That is the **image** protocol only. Generalize the thermometer
  subsection to introduce resolution **and threshold placement** (uniform / Gaussian
  / quantile) and note that the operating point is domain-dependent.
- **`04_experimental_methodology`** — the **Datasets** subsection is already correct
  (lists MNIST, EMNIST + Letter, Satimage, PenDigits), but **Input Representation**
  and **WiSARD Configuration** hard-code `T=3, a=28` for *all* datasets — the exact
  configuration the tabular study proved **collapses** on low-dimensional data.
  Rewrite to define **two protocols** (image `T=3, a=28`, uniform; tabular `T=20,
  a=20`, Gaussian/Quantile), the three thermometer encodings, per-feature train-fit
  scaling, the tabular split, and the `R ≥ 10` feasibility gate.
- **`05_design_study`** — currently: response function (binary vs count) →
  "Final Experimental Configuration = `T=3, a=28` throughout the paper." This is the
  linchpin contradiction. Rewrite into the **full design narrative**: (a) response
  function (binary wins, free) — keep; (b) image config `T=3, a=28`; (c) **tabular
  collapse** under the image config (R ≤ 3 → degenerate QUBO); (d) `T=15 → T=20`
  (representation effect); (e) **encoding ablation** (uniform vs quantile vs
  gaussian at fixed QUBO size) → Gaussian/Quantile recommended for tabular.
- **`06_main_results`** — a single skeleton table (`tab:main_results` filled with
  "…") and image-only framing; undefined floats `fig:kappa_accuracy`, `fig:ablation`.
  Rewrite around the **real migrated tables/figures**, the multi-dataset QUBO-vs-
  Random result, the accuracy/compression trade-off, and the encoding results.

## 4. Sections that are stubs (write from scratch)

- **`related_works`** — literally `Refs Refs Refs`. Needs a full section:
  WiSARD & WNNs; input encodings & bleaching; DWN/BTHOWeN; network pruning /
  lottery-ticket (as the weighted-NN analogue of structural compression); QUBO/Ising
  optimization & (quantum) annealing; QUBO for feature/subset selection.
- **`appendices/a_dataset_details`** — fill from `experiments/` (samples, features,
  classes, split, `d_eff`, R, QUBO size per dataset).
- **`appendices/b_complete_results`** — per-dataset/per-seed/per-κ tables (baseline,
  random, QUBO, opt time, RAM reduction) from the detailed CSVs.
- **`appendices/c_reproducibility`** — code version, seeds, splits, preprocessing,
  QUBO coefficients (α=3.0, β=0.2, λ=1.5), solver params (500×2000), output paths.

## 5. Scientific story the paper should tell

The spine (to be made explicit and consistent throughout):

1. **QUBO-WiSARD is a post-training *structural compression* method** — it selects a
   subset of already-trained RAM nodes; it does **not** modify learning.
2. **It does not aim to beat Full WiSARD.** Against the uncompressed model it shows a
   small *loss*; that is expected and fine.
3. **The key comparison is QUBO vs Random at the same RAM budget** (same κ, same k).
   That isolates *selection quality* from *capacity*. QUBO wins **8/9** tabular
   settings and on every image cell.
4. **Different input domains need different WiSARD encodings.** The 784-pixel image
   config collapses on 16–36-feature tabular data (R ≤ 3, degenerate QUBO).
   - **Image protocol:** uniform thermometer `T=3`, `address_size=28`.
   - **Tabular protocol:** Gaussian (or Quantile) thermometer `T=20`,
     `address_size=20`.
5. **Representation quality and selection quality are different axes.**
   Full accuracy measures representation; QUBO−Random measures selection; QUBO−Full
   measures compression damage; RAM reduction measures structural compression.
6. **Better encodings improve Full, Random, and QUBO *together*** — and therefore
   *shrink* the QUBO−Random gap, because a richer representation lifts Random toward
   Full (less "headroom" for selection to exploit). Absolute accuracy rises; the gap
   is not the axis on which to choose an encoding.
7. **QUBO is most useful under stronger compression (low κ) or harder tasks**
   (many classes — Letter Recognition is the clearest signal).
8. **The QUBO formulation is Ising/quantum-compatible, but all current experiments
   are classical simulated annealing** — no quantum-advantage claim.

Anchor numbers (from `experiments/final_protocol_decision/`,
`tabular_encoding_ablation_T20_a20/`, `tabular_mechanism_analysis/`):
- Image, EMNIST, `T=3,a=28`, κ=0.8: Full **0.9484**, QUBO **0.9464**, Random 0.9447,
  ~20 % RAM reduction.
- Tabular mean (Gaussian, `T=20,a=20`): Full **0.931**, QUBO **0.921**; QUBO beats
  Random **8/9**.
- Encoding effect (uniform → gaussian, fixed QUBO size): mean Full **0.891 → 0.931**,
  mean QUBO **0.875 → 0.921**; mean QUBO−Random gain **+0.020 → +0.004** (gap shrinks).
- Letter Recognition: Full 0.810 (uniform) → **0.914** (gaussian) at identical cost.

## 6. Section-by-section rewrite plan

**`00_abstract`** — keep; add: two protocols (image vs tabular), Gaussian/Quantile
encoding at fixed QUBO size, and the representation-vs-selection framing. One sentence
each. Keep the honest "classical SA, Ising-compatible" line.

**`01_introduction`** — keep structure; in the contributions list add: (i) a
**domain-aware encoding** finding (image vs tabular operating points); (ii) a
**cost-controlled encoding ablation** (uniform/Gaussian/quantile) separating
representation from selection. Soften "consistently outperforms random" to
"outperforms random RAM selection at matched budgets in the large majority of
settings" (there is one neutral cell).

**`02_background`** — expand the thermometer subsection: define resolution `T`
**and** threshold placement (uniform, Gaussian-quantile, empirical-quantile); note
the operating point is domain-dependent; remove the "main benchmark uses T=3" global
claim.

**`03_qubo_wisard`** — keep the formulation verbatim in substance; edit only the
closing "favorable compromise = T=3, a=28" to be protocol-agnostic and forward-
reference §methodology. Insert Figure `fig_qubo_interaction_graph` (QUBO graph) and,
in the quantum-scalability subsection, `fig_ising_graph`.

**`04_experimental_methodology`** — rewrite Input Representation + WiSARD
Configuration into **two protocols**; add an **Encodings** subsection (uniform /
Gaussian / quantile, all train-fit, all `T` bits/feature → identical QUBO size);
document tabular per-feature min-max scaling, stratified split, and the `R ≥ 10`
gate. Fill the dataset table (`tab:dataset_plan` → real values, **only the 5 run
datasets**). Keep QUBO hyperparameters, κ set, SA params, seed protocol, baselines,
metrics.

**`05_design_study`** — rewrite to the five-beat design narrative (§3 above): response
→ image config → tabular collapse → `T=15→T=20` → encoding ablation. Insert
`tab:encoding_study` (image T-sweep), `t15_vs_t20_comparison`,
`encoding_ablation_summary`, and figures `encoding_ablation/fig1_full_by_encoding`,
`fig6_encoding_heatmap`. End by stating the **two recommended protocols**.

**`06_main_results`** — replace the skeleton with three subsections: (1) **QUBO vs
Random at fixed budget** across datasets (insert `final_protocol_table`, figures
`final_decision/fig1_final_accuracy`, `fig3_gain_final`); (2) **accuracy/compression
trade-off** (`final_decision/fig2_loss_vs_reduction`, `tabular_summary`); (3)
**encoding comparison** (`final_recommended_results`,
`encoding_ablation/fig3_gain_by_encoding`). Decide whether to keep the image
redundancy-ablation subsection (see §10, open Q2).

**`07_analysis`** — keep existing subsections; **add** "Representation quality vs
selection quality" (the headroom mechanism; insert
`final_decision/fig6_representation_vs_selection`) and fold in the **fixed-cost
encoding-quality** result. Update "accuracy vs optimization complexity" to include
the tabular finding that a better *encoding* (not more resolution) buys accuracy at
**no** QUBO-size cost. Insert `final_decision/fig5_cost_final`.

**`10_conclusion`** — mirror the final story: two protocols; encoding matters at fixed
cost; representation ≠ selection; QUBO helps most under aggressive compression / hard
tasks; solver-independent, Ising-ready, classical-only for now.

**`related_works`**, **appendices a/b/c** — write from scratch / fill from
`experiments/` (see §4).

## 7. Tables that should be inserted

| Table file (in `tables/`) | Section | Purpose | State |
|---|---|---|---|
| `final_protocol_table.tex` | 06 Results | Recommended image + tabular protocols, all metrics | **real** |
| `final_recommended_results.tex` | 06 / 05 | Tabular encoding comparison (uniform/quantile/gaussian) | **real** |
| `encoding_ablation_summary.tex` | 05 Design | Full 27-cell encoding ablation | **real** |
| `tabular_summary.tex` | 06 Results | Tabular `T=20` per-dataset/κ | **real** |
| `t15_vs_t20_comparison.tex` | 05 Design | `T=15` vs `T=20` | **real** |
| `encoding_study.tex` | 05 Design | Image T-sweep (EMNIST/MNIST) | **real** (blueprint) |
| `dataset_plan.tex` | 04 Methodology / App. A | Dataset dimensions | **TBD → fill (5 run datasets only)** |
| `main_benchmark.tex` | 06 Results | Headline benchmark | **TBD → replace with `final_protocol_table`** |

Replace the inline `tab:main_results` skeleton in `06` with `final_protocol_table`.

## 8. Figures that should be inserted

| Figure (in `figures/`) | Section | Purpose |
|---|---|---|
| `structural/fig_qubo_interaction_graph.pdf` | 03 Method | QUBO/coupling graph |
| `structural/fig_ising_graph.pdf` | 03 Method (quantum) | Ising mapping |
| `final_decision/fig1_final_accuracy.png` | 06 Results | Full vs Random vs QUBO |
| `final_decision/fig3_gain_final.png` | 06 Results | QUBO gain over Random (binds `fig:kappa_accuracy`?) |
| `final_decision/fig2_loss_vs_reduction.png` | 06 Results | Compression vs accuracy loss |
| `encoding_ablation/fig1_full_by_encoding.png` | 05 Design | Encoding → Full accuracy |
| `encoding_ablation/fig3_gain_by_encoding.png` | 05/06 | Encoding → QUBO gain |
| `encoding_ablation/fig6_encoding_heatmap.png` | 05 Design | Δ vs uniform heatmap |
| `final_decision/fig6_representation_vs_selection.png` | 07 Analysis | **key conceptual figure** |
| `final_decision/fig5_cost_final.png` | 07 Analysis | QUBO cost by protocol |
| `structural/fig_tradeoff.pdf` | 06 Results | (image) accuracy/compression tradeoff |

Undefined floats to bind or remove: `fig:kappa_accuracy`, `fig:ablation` in `06`.
Note: `structural/*` PDFs derive from the **image** experiments — label as such.
The image redundancy-**ablation** figure (`paper/figures/fig_ablation_*`) is **not
yet migrated**; migrate it only if the ablation subsection is kept (open Q2).

## 9. References — missing / TODO citations

The manuscript currently issues **zero `\cite`** — every claim needs citations added.
Merged `references.bib` has 30 entries; **real** keys available include:
`aleksander1984wisard`, `aleksander1990neural`, `deGregorio2018experimental`,
`lima2019wisardpkg`, `susskind2021wispike`, `cohen2017emnist`, `lecun1998mnist`,
`glover2019tutorial`, `lucas2014ising`, `kirkpatrick1983sa`, `neal2019`,
`kadowaki1998quantum`, `martonak2002sqa`, `johnson2011quantum`, `mcgeoch2020dwave`,
`farhi2014qaoa`, `biamonte2017qml`, `cerezo2021vqa`, `benedetti2017quantum`,
`neven2008binary`, `adachi2015dnn`, `frankle2019lottery`, `han2015deep`,
`li2017pruning`, `openjij2022`, `zar2010biostatistical`.

**Placeholder keys to replace with real references (TODO):** `WISARD`,
`DASILVA201252`, `BTHOWeN`, `PRUNING` (kept from the blueprint; currently
placeholders in `references_overleaf_original.bib`).

**Missing references to add (TODO — not in any local bib):**
- Thermometer / unary encoding origin for WiSARD inputs.
- **Gaussian** and **distributive/quantile** thermometer encodings (methodological
  sources for the ablation).
- Bleaching (WiSARD readout).
- **Tabular dataset sources**: UCI Letter Recognition, Statlog Landsat (Satimage),
  Pen-Based Digits (PenDigits) — and OpenML if cited as the retrieval source.
- BTHOWeN / Differentiable WiSARD (DWN) real citation (replacing the placeholder).

## 10. Inconsistencies to fix before writing

1. **Single-config vs two-protocol (highest priority).** Sections `02`, `04`, `05`,
   `06`, and `03`'s closing present `T=3, a=28` as *the* configuration for *all*
   datasets. The completed tabular study shows this **collapses** on tabular data
   (R ≤ 3). Fix everywhere to the two-protocol framing before writing results.
2. **Un-run datasets.** Blueprint `tables/dataset_plan.tex` and `main_benchmark.tex`
   list Iris, Wine, Breast Cancer, OptDigits, Segment, Vehicle, Shuttle — **not
   benchmarked**. The paper must claim results **only** for the 5 completed datasets
   (MNIST, EMNIST, Letter, Satimage, PenDigits). Move the rest to "future work" or a
   clearly-labelled plan; do not present TBD rows as results.
3. **Over-strong "always beats Random."** Reconcile with the one neutral cell
   (Satimage κ=0.9, −0.007, within seed noise) and with the encoding finding that a
   better representation *shrinks* the gap. Phrase as "matched-budget advantage in
   the large majority of settings, largest under aggressive compression."
4. **Skeleton floats.** `tab:main_results` ("…"), the `04` dataset table ("…"), and
   undefined figures `fig:kappa_accuracy`, `fig:ablation` must be bound to the real
   migrated tables/figures or removed.
5. **Representation vs selection not yet separated.** The current `06/07` frame
   QUBO>Random as the whole story; the paper must explicitly distinguish
   representation (Full) from selection (gap) — this is now a headline finding.
6. **n=5 statistics.** State the caveat (two-sided p<0.05 unreachable at n=5; lead
   with effect size + seed consistency) wherever significance is discussed.
7. **Image opt-time estimate.** Per the consistency audit, image per-κ optimization
   times are estimates (per-seed total ÷ 3) — carry the caveat (†) into any results
   table/figure that reports them.
8. **Provenance of `structural/*` figures.** They come from the image experiments;
   label them as image-domain illustrations, not tabular results.

---

## Final report

### Recommended first section to rewrite
**`04_experimental_methodology`.** It is the foundation the entire two-protocol story
and every results reference depend on, and it currently contains the core error
(applying the image config `T=3, a=28` to tabular datasets). Fixing it — defining the
two protocols, the three encodings, the datasets actually run, the tabular split and
the `R ≥ 10` gate — unblocks and constrains every downstream section. Pair it with a
quick pass on the small **`02_background`** thermometer subsection.

### Recommended order of rewriting
1. **`04_experimental_methodology`** (+ `02_background` thermometer para) — define the
   two protocols, encodings, datasets, metrics. *Foundation.*
2. **`05_design_study`** — the response → image-config → tabular-collapse → `T20` →
   encoding-ablation narrative that justifies the protocols. *Depends on 04.*
3. **`06_main_results`** — real tables/figures; QUBO-vs-Random across datasets;
   compression trade-off; encoding results. *Depends on 04/05.*
4. **`07_analysis`** — add representation-vs-selection + fixed-cost encoding quality;
   keep quantum/limitations. *Depends on 06.*
5. **`03_qubo_wisard`** — light edit (de-lock the single config), insert method
   figures. *Mostly done.*
6. **`01_introduction`** + **`00_abstract`** — align contributions/framing to the
   settled results. *After results are fixed.*
7. **`10_conclusion`** — mirror the final story.
8. **`related_works`** — full write.
9. **`appendices a/b/c`** — fill from `experiments/`.

### Unresolved questions before writing
1. **Gaussian vs Quantile as the tabular default** — headline Gaussian (marginally
   best mean QUBO accuracy) with Quantile as a near-equivalent, distribution-free
   alternative? Please confirm which to lead with.
2. **Keep the image redundancy-ablation** (from `paper/` exp06, showing the
   redundancy term matters most)? If yes, migrate `paper/figures/fig_ablation_*` and
   keep the `06` ablation subsection; if no, drop it.
3. **Dataset scope** — confirm the paper claims results for exactly {MNIST, EMNIST}
   (image) + {Letter, Satimage, PenDigits} (tabular), and treats Iris/Wine/OptDigits/
   Segment/Vehicle/Shuttle as *future/planned* only.
4. **Solver-comparison & Ising analysis** — fold in the image `exp07` (SA vs SQA) and
   Ising-analysis results (from `paper/`) as evidence of solver-independence /
   quantum-inspired feasibility, or leave them out of this manuscript?
5. **Target venue / length / template** — stay on generic `article` (no page limit),
   or will a specific venue class (e.g. IEEE, CVPR, CBCTQ) be chosen — which would
   change table/figure sizing and the bib style?
6. **Authorship / anonymization** — currently "Author names omitted for review";
   confirm whether to keep anonymized.
7. **Bib completeness** — OK to add the missing citations (thermometer, Gaussian/
   quantile encodings, tabular dataset sources, DWN/BTHOWeN) as new `.bib` entries
   during writing, or should these be supplied by the authors?

*No manuscript files were edited. Ready to begin rewriting on your confirmation of
the order and the open questions above.*
