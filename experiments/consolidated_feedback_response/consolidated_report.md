# QUBO-WiSARD — Consolidated Response to Collaborator Feedback

*Prepared for Leandro Santiago and Priscila. Consolidates all completed QUBO-WiSARD results to date. No new experiments were run; no existing results were modified.*

Sources: `experiments/current_results_overview/`, `experiments/tabular_T15_a20/`, `experiments/tabular_T20_a20/`, `experiments/tabular_T15_vs_T20/`, `experiments/optimization_cost_summary/`, `experiments/encoding_extension_plan/`, `experiments/generalization_note/`.

---

## Part 1 — Current methodological status

QUBO-WiSARD now runs under **two separate, explicitly-labelled protocols**. They must not be mixed, and the image protocol must **not** be forced onto tabular data.

| | **Image protocol** | **Tabular protocol** |
|---|---|---|
| Datasets | MNIST, EMNIST | PenDigits, Letter Recognition, Satimage |
| Response | binary | binary |
| Thermometer | T=3 | **T=20** |
| address_size | 28 | **20** |
| Backend | sparse | sparse |
| RAMs/class | 84 | 16 (Pen/Letter), 36 (Satimage) |
| κ | {0.6, 0.8, 0.9} | {0.6, 0.8, 0.9} |
| Seeds | 5 | 5 |

The image configuration (T=3, a=28) is tuned for a 784-pixel input. On a 16–36-feature tabular input it collapses to R≤3 RAMs per class (a degenerate, near-empty QUBO). The tabular protocol raises thermometer resolution and lowers address size so that the QUBO is structurally non-trivial. **Same QUBO formulation, same utility and redundancy definitions, same solver — only the front-end encoding and address size differ.**

## Part 2 — Response to Leandro Santiago

**Your feedback was tested directly.** You noted that the image configuration should not be forced on low-dimensional tabular data, and suggested larger thermometer resolution (T≈10–20) with tuple size around 20. We ran the full study:

- **T=3, a=28 collapses on tabular data** — 5 of 6 candidate datasets fall to R≤3 RAMs/class (degenerate); the QUBO has nothing to select. (See `tabular_feasibility` / feasibility table.)
- **T=15, a=20 fixes the degeneracy** — every dataset reaches a usable R (12–27); QUBO beats Random at 7/9 (dataset,κ) settings.
- **T=20, a=20 improves accuracy further** — Full WiSARD accuracy rises 9/9 cells (mean +0.019) and QUBO accuracy rises 9/9 (mean +0.027) over T=15; QUBO beats Random at **8/9** settings.
- **T=20, a=20 is now the recommended default tabular protocol.**
- **T=15, a=20 remains a lighter fallback** for tight solve budgets or already-saturated datasets (e.g. PenDigits).

### Key tabular results (T=20, a=20; mean over 5 seeds)

**PenDigits** (R=16):
  - κ=0.6: Full 0.9822, Random 0.9667, QUBO 0.9723 (gain +0.0057, loss +0.0099, 42% RAM red.)
  - κ=0.8: Full 0.9822, Random 0.9758, QUBO 0.9804 (gain +0.0045, loss +0.0019, 25% RAM red.)
  - κ=0.9: Full 0.9822, Random 0.9798, QUBO 0.9815 (gain +0.0017, loss +0.0007, 12% RAM red.)

**Letter Recognition** (R=16):
  - κ=0.6: Full 0.8103, Random 0.6621, QUBO 0.7449 (gain +0.0828, loss +0.0654, 44% RAM red.)
  - κ=0.8: Full 0.8103, Random 0.7401, QUBO 0.7870 (gain +0.0469, loss +0.0233, 25% RAM red.)
  - κ=0.9: Full 0.8103, Random 0.7777, QUBO 0.8025 (gain +0.0248, loss +0.0078, 12% RAM red.)

**Satimage** (R=36):
  - κ=0.6: Full 0.8810, Random 0.8502, QUBO 0.8647 (gain +0.0144, loss +0.0163, 42% RAM red.)
  - κ=0.8: Full 0.8810, Random 0.8673, QUBO 0.8740 (gain +0.0067, loss +0.0070, 22% RAM red.)
  - κ=0.9: Full 0.8810, Random 0.8754, QUBO 0.8682 (gain -0.0072, loss +0.0128, 12% RAM red.)

**QUBO beats Random in 8/9 tabular settings.** The single exception (Satimage, κ=0.9) is −0.007, within seed noise — a benign null, not a regression. The advantage is largest under aggressive compression (κ=0.6) and on the hardest task (Letter Recognition).

## Part 3 — Priscila, point 1: other thermometer encodings

**Only the uniform thermometer has been tested so far.** We have a concrete plan (`encoding_extension_plan/`) for two alternatives — **not yet implemented, no results claimed**:

- **Gaussian thermometer** — thresholds placed at Gaussian quantiles of each feature (concentrated near the mean), fit on train.
- **Distributive / quantile thermometer** — thresholds at empirical data quantiles, so every bit fires ~equally often (distribution-free).

Both are **front-end preprocessing changes only**. For a fixed T they emit exactly T bits per feature, so they **preserve**:

- encoded dimensionality (n_features · T);
- RAM count R = ⌊d_eff / a⌋;
- QUBO variables per class (= R);
- QUBO couplers per class (= R(R−1)/2).

Because the QUBO size is identical across encodings, they enable a **clean, cost-controlled comparison of encoding quality** — any accuracy difference is attributable to threshold placement alone, not to a larger or smaller optimization problem.

## Part 4 — Priscila, point 2: optimization cost

Measured from existing results (`optimization_cost_summary/`):

| | Image (T=3, a=28) | Tabular (T=20, a=20) |
|---|---|---|
| QUBO variables / class | 84 | 16 (Pen/Letter), 36 (Satimage) |
| QUBO couplers / class | 3 486 | 120 (Pen/Letter), 630 (Satimage) |
| QUBOs solved / dataset | n_classes × 3 κ × 5 seeds | same rule |
| Opt. time / seed | ~110 s (all κ, all classes) | ~2–8 s per κ |

- **Cost grows super-linearly with T** (R ∝ T, couplers ∝ R²): image opt time went 19 s → 55 s → 110 s per seed for T=1 → 2 → 3.
- **Cost falls with larger address_size** (fewer RAMs at fixed d_eff).
- **QUBO solving is the bottleneck, ~99.6% of wall-clock (~400×** everything else). WiSARD training (<0.1 s) and QUBO construction (~ms) are negligible.
- **Tabular T=20 is still far cheaper than the image T=3 worst case**: 16–36 variables and 120–630 couplers per class vs 84 and 3 486. Even the largest tabular QUBO (Satimage, 630 couplers) is ~5× smaller than one image QUBO, and solves in single-digit seconds.

## Part 5 — Priscila, point 3: generalization to other ML methods

Conceptually (`generalization_note/`), the method transfers to **any model built from discrete structural components that can be selected, pruned, activated, or removed** — each component becomes one binary QUBO variable, with a per-component utility and a pairwise redundancy. Candidate analogues:

- **feature selection** (keep feature r; utility = relevance, redundancy = correlation);
- **sensor selection** (activate sensor r);
- **ensemble member selection** (keep model r; redundancy = error correlation);
- **prototype selection** (keep exemplar r in k-NN / RBF);
- **rule selection** (keep rule r in a rule-based classifier);
- **decision-tree node selection** (keep node/branch r);
- **lightweight model pruning** (keep neuron/channel r).

**WiSARD is the natural first case study** because its RAM nodes map *directly* to binary variables — the discreteness is native, no relaxation or thresholding heuristic is needed, and utility and redundancy are computed straight from the model's own activation tensor. **This generalization is conceptual only; it has not yet been experimentally validated on any non-WiSARD model.**

## Part 6 — Best current results

**Strongest image result** — EMNIST, binary, T=3, a=28, κ=0.8:
Full ≈ 0.9484, QUBO ≈ 0.9464 (Random 0.9447), at ~20% RAM reduction. QUBO preserves near-full accuracy while removing ~1 in 5 RAM nodes.

**Strongest tabular result** — Letter Recognition, T=20, a=20:
QUBO beats Random at every κ; strongest at κ=0.6 with gain ≈ +0.083 (0.662 → 0.745), a large paired effect on all 5 seeds. This is the clearest evidence that principled RAM selection outperforms random compression.

## Part 7 — Recommended next steps

See [`next_steps.md`](next_steps.md) for the ordered plan. In brief: (1) finalize consolidated tables/figures; (2) write the methodology section with image/tabular protocols separated; (3) add the statistical discussion for QUBO vs Random; (4) implement Gaussian and distributive thermometers as an ablation; (5) later consider hardware-oriented QUBO/Ising experiments. **We do not recommend running more datasets before consolidation.**

## Consolidated table & figures

- [`consolidated_summary_table.csv`](consolidated_summary_table.csv) / [`.tex`](consolidated_summary_table.tex) — paper-ready, IMAGE and TABULAR clearly labelled.
- `figures/fig1_image_vs_tabular_gain.png`, `fig2_loss_vs_reduction.png`, `fig3_qubo_cost_by_protocol.png`, `fig4_t15_vs_t20.png`, `fig5_strongest_results.png`.

*Generated 2026-07-10. No experiments rerun; no existing results modified.*
