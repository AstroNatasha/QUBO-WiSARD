# Pre-Compile Audit — `paper_fullpaper/`

**Read-only audit.** No files were modified. Purpose: determine whether
`paper_fullpaper/main.tex` is ready to upload and compile in Overleaf. Citations are
out of scope (deferred to a manual pass).

Date: 2026-07-13 · Verdict summary: **Ready for Overleaf compile — YES** (no blocking
issues; a few non-blocking formatting/optional items below).

---

## 1. Main structure — PASS

- `\documentclass[11pt]{article}`; single `\begin{document}` / `\end{document}`.
- Abstract correctly wrapped: `\begin{abstract}\input{sections/00_abstract}\end{abstract}`,
  and `00_abstract.tex` is plain prose (no nested `abstract` environment).
- All **active** `\input` targets exist: `00_abstract`, `01_introduction`,
  `related_works`, `02_background`, `03_qubo_wisard`, `04_experimental_methodology`,
  `05_design_study`, `06_main_results`, `07_analysis`, `10_conclusion`, and appendices
  `a_dataset_details`, `b_complete_results`, `c_reproducibility`.
- The two "missing" inputs `08_quantum_discussion` and `09_limitations_future_work` are
  **commented out** in `main.tex` (lines 44–45) and are not required — their content lives
  in §07. Not an issue.
- `\appendix` precedes the three appendix inputs. No section is missing.
- **No obsolete/archived table is included** (the archived files under
  `tables/archive_obsolete/` are not `\input` anywhere).
- Preamble loads everything the body needs: `amsmath/amssymb/amsfonts`, `graphicx`,
  `booktabs`, `multirow`, `hyperref`, `algorithm` **and** `algpseudocode` (required by the
  `algorithmic` environment in §03), `tikz`, `geometry`, `url`, `babel`.

## 2. Figures — PASS

All six `\includegraphics` targets exist, use Overleaf-compatible formats, and use
**relative** paths from `main.tex`:

| Figure | Format | Section |
|---|---|---|
| `figures/structural/fig_qubo_interaction_graph.pdf` | PDF | §03 |
| `figures/structural/fig_ising_graph.pdf` | PDF | §03 |
| `figures/encoding_ablation/fig1_full_by_encoding.png` | PNG | §05 |
| `figures/final_decision/fig1_final_accuracy.png` | PNG | §06 |
| `figures/final_decision/fig2_loss_vs_reduction.png` | PNG | §06 |
| `figures/final_decision/fig6_representation_vs_selection.png` | PNG | §07 |

PNG and PDF both compile under Overleaf's default `pdflatex`. No absolute paths. No
missing figures.

## 3. Tables — PASS (with a width flag)

- All `\input` table targets exist: `final_protocol_table`, `final_recommended_results`,
  `encoding_ablation_summary`, `encoding_study`, `t15_vs_t20_comparison`, `tabular_summary`
  (Appendix A defines two further tables inline). Each real result table is `\input` **once**.
- **No duplicate table labels** (verified after stripping comments; the second apparent
  `\input{tables/encoding_ablation_summary}` in §05 is inside a `% TODO` comment and is
  inert).
- **No obsolete/TBD table is included.** `tables/` no longer contains `dataset_plan.tex` or
  `main_benchmark.tex` (archived).
- **Width flag (non-blocking).** Three migrated tables use the two-column `table*` float in
  a single-column `article` (where `table*` renders like `table`) and are wide; at their
  current small font they may overflow `\linewidth` and produce overfull-`\hbox` warnings:
  - `final_protocol_table` — 14 columns (`\scriptsize`);
  - `t15_vs_t20_comparison` — 13 columns;
  - `encoding_ablation_summary` — 9 columns.
  These **compile** (no error); they should be **visually checked in Overleaf** and, if they
  run past the margin, shrunk further, split, or set in landscape (the `rotating` package is
  not currently loaded). The Appendix A tables (8 and 7 columns, `\small`) and the remaining
  tables are comfortably within width.

## 4. References and labels — PASS

- **Duplicate labels: none** (61 labels total).
- **Unresolved `\ref` / `\eqref`: none** — every cross-reference resolves (34 refs).
- **Unresolved `\cite`: none** — all 25 cited keys exist in `references.bib`. (BibTeX will
  therefore resolve cleanly on Overleaf, which bundles `IEEEtran.bst`.)
- Placeholder bib entries (`WISARD`, `DASILVA201252`, `BTHOWeN`, `PRUNING`) remain in
  `references.bib` but are **uncited** — harmless (they simply will not appear in the
  bibliography). Citation TODOs are deferred and intentionally not fixed here.

## 5. Content consistency — PASS

Searched the section and appendix bodies:

| Pattern | Result |
|---|---|
| "all datasets use T=3" / "single final configuration" / "T=3,a=28 for all" | **not found** |
| "28 RAMs per class" (wrong image context) | **not found** (image is correctly $R=84$) |
| "QUBO beats Full" / "outperforms Full" (as a claim) | **not found** (only the negated "not intended to outperform Full") |
| "quantum advantage" | present **8×, all negated** ("no quantum advantage is claimed" / "does not imply any quantum advantage") — correct |
| "bleaching" | present **1×**, as an explicit **disclaimer** in §05 ("…unrelated to bleaching…; no bleaching is used in this work") — a deliberate clarification, not a mislabel |
| unrun datasets (Iris, Wine, Breast Cancer, Vehicle, Segment, Shuttle, OptDigits) as results | **not found as results**; one mention in §04 lists "Optical Digits, Image Segmentation, Vehicle" **explicitly as future-work candidates**, not results |

No corrective action required. The two flagged occurrences (bleaching-disclaimer,
future-work dataset mention) are correctly framed; they are reported here only because the
audit patterns matched them.

## 6. Scientific consistency — PASS

The manuscript consistently states, across abstract, introduction, method, methodology,
design study, results, discussion, conclusion, and reproducibility appendix:

- **QUBO-WiSARD is post-training structural compression** (never retrains, never modifies
  RAM contents).
- **Full WiSARD is the uncompressed upper reference**, not a competitor to beat.
- **The key comparison is QUBO vs Random at a fixed RAM budget** (isolating selection
  quality from capacity).
- **Image and tabular protocols are separate** (image uniform $T=3,a=28$; tabular Gaussian
  $T=20,a=20$, quantile near-equivalent).
- **Experiments use classical simulated annealing** (via `dwave-neal`).
- **No physical quantum hardware is used** and no quantum advantage is claimed.
- Representation quality vs selection quality is kept as a distinct-axes framing throughout.

## 7. Remaining TODOs

Total 18 TODO markers. None blocks compilation.

**Blocking TODOs:** none.

**Non-blocking TODOs (non-citation, optional):**
- `appendices/a_dataset_details.tex:64` — `TODO(source)`: optional dataset provenance IDs
  (OpenML/UCI).
- `appendices/b_complete_results.tex:33` — `TODO(value)`: a per-seed `.tex` table is not
  migrated (generatable from the detailed CSVs if desired).
- `appendices/c_reproducibility.tex:74` — `TODO(source)`: optional code commit hash /
  dependency versions.
- `sections/06_main_results.tex:189` — `TODO(value-check)`: optional per-$\kappa$ cost
  table/figure (image times are estimates).

**Citation TODOs (deferred — do not fix now):** 13 markers across `related_works` (5),
`04_experimental_methodology` (5), `02_background` (1), `05_design_study` (2). These are
`% TODO(cite)` comments requesting *additional/better* references (thermometer origin,
DWN/BTHOWeN, Gaussian/quantile encodings, tabular dataset sources, ML-QUBO
feature-selection, quantum-WNN paper, and replacing the placeholder bib keys). All existing
`\cite` commands already resolve, so these do not affect compilation.

## 8. Git safety — PASS

- **No tracked files modified, staged, or deleted.**
- `experiments/` and `results/` are clean (no changes).
- The manuscript work lives in the untracked `paper_fullpaper/` tree; the archived obsolete
  tables sit under `paper_fullpaper/tables/archive_obsolete/` and are not referenced.

---

## Verdict

- **Ready for Overleaf compile: YES.**
- **Blocking issues: none.** All `\input`/`\includegraphics`/table targets exist, the
  preamble loads every required package (notably `algpseudocode` for the §03 algorithm),
  there are no duplicate labels and no unresolved refs or cites, and no forbidden content
  claims are present.
- **Non-blocking items to check after the first compile:**
  1. Visually verify the three wide `table*` tables (`final_protocol_table`,
     `t15_vs_t20_comparison`, `encoding_ablation_summary`) for margin overflow; shrink,
     split, or rotate if needed.
  2. Confirm the Appendix figures/tables place acceptably.
  3. (Later, manual) address the deferred `TODO(cite)` markers and replace the placeholder
     bib entries.

**Recommended next action:** upload the `paper_fullpaper/` folder to Overleaf, set the main
document to `main.tex`, and run the first `pdflatex → bibtex → pdflatex → pdflatex` build
(Overleaf bundles `IEEEtran.bst`). Then do a visual pass focused on the three wide tables
and figure placement, followed by a prose consistency read-through. Citations remain a
separate manual task.

*Audit only — no files were modified.*
