# `paper_fullpaper/` Sync Log

Non-destructive migration of the latest Overleaf blueprint into a new
`paper_fullpaper/` folder. **Nothing was overwritten, deleted, or moved.** The
existing manuscript folders (`paper/`, `QUBO_WiSARD__An_Ising_Formulation_…`) and
all result folders are untouched. **Manuscript content was NOT rewritten** — this
is synchronization + safe asset migration only.

Date: 2026-07-13 · Source: `tmp/overleaf_latest_extracted/` (from
`QUBO_WiSARD__An_Ising_Formulation_..._Neural_Networks__1_latest.zip`).

---

## 1. Files copied from Overleaf (verbatim)

The entire blueprint was copied unchanged into `paper_fullpaper/`:

- `main.tex` (`\documentclass{article}`, `\bibliographystyle{IEEEtran}`)
- `README.md`, `references.bib` (later merged — see §2; original preserved)
- `sections/`: `00_abstract`, `01_introduction`, `02_background`, `03_qubo_wisard`,
  `04_experimental_methodology`, `05_design_study`, `06_main_results`, `07_analysis`,
  `10_conclusion`, `related_works`
- `appendices/`: `a_dataset_details`, `b_complete_results`, `c_reproducibility`
- `tables/`: `dataset_plan`, `encoding_study`, `main_benchmark`

Structure preserved as-is (no reorganization).

## 2. Files migrated from existing repo folders

**Bibliography (merged, union — real entries preferred):**
- `references.bib` → **30 entries** = 25 from
  `QUBO_WiSARD…/main.bib` (most complete real bib) + 1 unique from
  `paper/references.bib` (`openjij2022`) + 4 Overleaf placeholder keys kept
  (`WISARD`, `DASILVA201252`, `BTHOWeN`, `PRUNING`).
- The **original Overleaf bib is preserved** as
  `references_overleaf_original.bib` (provenance; nothing lost).
- Safe because the manuscript currently issues **no `\cite`** — no citation could
  break. Real entries are now available for when citations are added.

**Real result tables** (copied into `tables/`, additive — the 3 blueprint tables
were left intact; these are new files, not yet `\input`):
- `final_protocol_table.tex` ← `experiments/final_protocol_decision/`
- `final_recommended_results.tex` ← `experiments/final_protocol_decision/`
- `encoding_ablation_summary.tex` ← `experiments/tabular_encoding_ablation_T20_a20/`
- `tabular_summary.tex` ← `experiments/tabular_T20_a20/`
- `t15_vs_t20_comparison.tex` ← `experiments/tabular_T15_vs_T20/`

**Figures** (curated, into provenance subfolders under `figures/`; Overleaf shipped
none, so no name collisions; not yet referenced):
- `figures/final_decision/` ← the 6 `experiments/final_protocol_decision/figures/*.png`
- `figures/encoding_ablation/` ← `fig1_full_by_encoding`, `fig3_gain_by_encoding`,
  `fig6_encoding_heatmap` (`.png`) from `experiments/tabular_encoding_ablation_T20_a20/`
- `figures/structural/` ← `fig_qubo_interaction_graph.pdf`, `fig_ising_graph.pdf`,
  `fig_tradeoff.pdf` from `paper/figures/`

**Build help:**
- Added `paper_fullpaper/BUILD.md` (local + Overleaf compile instructions).

## 3. Files intentionally NOT copied

- **Nothing from `paper/` or the CVPR folder was overwritten** — both remain the
  CBCTQ version and the archival predecessor respectively.
- **CBCTQ class/template**: `cbctq.cls`, `cbctq2026-logo.png`, `paper/template/**` —
  not relevant to the `article`-class blueprint.
- **CVPR toolchain**: `cvpr.sty`, `ieeenat_fullname.bst`, `preamble.tex`,
  `rebuttal.tex`, `main.bib` (its entries were merged, the file itself not copied),
  and the CVPR `sec/*` template stubs (`2_formatting`, `3_finalcopy`, `X_suppl`).
- **Build artifacts**: `main.aux/.bbl/.blg/.log/.out` (never migrated).
- **Full figure sets**: only a curated relevant subset was staged; the remaining
  `paper/figures/*` and experiment figures were left in place (not copied) to
  avoid bloat — they can be pulled later as sections are written.
- **Section prose / TBD tables were NOT edited or filled** (that is manuscript
  rewriting, explicitly out of scope for this step).

## 4. Unresolved stubs / TODOs (carried over from the blueprint)

These are blueprint placeholders, left as-is for the later writing step:

- `sections/related_works.tex` — stub: literally `Refs Refs Refs`.
- `appendices/a_dataset_details.tex`, `b_complete_results.tex`,
  `c_reproducibility.tex` — one-line descriptions only.
- `tables/main_benchmark.tex`, `tables/dataset_plan.tex` — **all values `TBD`**
  (real data is now available in the migrated `tables/*.tex` and under
  `experiments/`, but was intentionally not filled here).
- `tables/encoding_study.tex` — already filled with real image results (blueprint).
- `references_overleaf_original.bib` — the 4 placeholder entries (kept for provenance).
- `main.tex` lines 44–45: `08_quantum_discussion`, `09_limitations_future_work`
  are **commented out**; those section files do not exist yet.
- Migrated tables/figures are **not yet `\input`/`\includegraphics`** — wiring them
  into sections is part of the later writing step.

## 5. Compile instructions

`article` class, `IEEEtran` bib style, entry point `main.tex`:

```bash
cd paper_fullpaper
pdflatex main && bibtex main && pdflatex main && pdflatex main
# or:  latexmk -pdf main.tex
```

Overleaf: upload `paper_fullpaper/`, set main document to `main.tex` (IEEEtran.bst
bundled). See `paper_fullpaper/BUILD.md`.

## 6. Does `paper_fullpaper/main.tex` compile?

**Not verified by compilation** — **no LaTeX toolchain is installed in this
environment** (`pdflatex`, `latexmk`, `bibtex` all absent; `IEEEtran.bst` not in
any local TeX tree). Instead, a **structural sanity check** was run and **passed**:

| Check | Result |
|---|---|
| All active `\input{…}` targets exist | **PASS** (13/13; the 2 "missing" are commented out) |
| `\bibliography{references}` resolves | **PASS** (`references.bib` present) |
| `\bibliographystyle` | `IEEEtran` (bundled on Overleaf; needs `texlive-publishers` locally) |
| `\begin`/`\end` balance across all `.tex` | **PASS** (all balanced) |
| Single `\begin{document}` / `\end{document}` | **PASS** |
| `\cite` commands | none yet → bibliography not required to compile |
| `\includegraphics` | none yet → figures not required to compile |

**Expected outcome:** on Overleaf (or any TeX Live with `IEEEtran.bst`) `main.tex`
should compile to a PDF of the current draft (real prose sections + inline tables;
placeholder related-work/appendices). This could not be executed here.

## 7. Missing references / figures / tables / LaTeX errors

- **LaTeX errors:** none detectable without a compiler; structural checks are clean.
- **Missing references:** none blocking — no `\cite` yet; a complete real bib (30
  entries) is staged for when citations are added.
- **Missing figures:** none blocking — no `\includegraphics` yet; a curated set is
  staged under `figures/`.
- **Missing tables:** the blueprint's `main_benchmark`/`dataset_plan` are `TBD`
  templates; real data-filled tables are staged alongside them but not yet wired in.
- **Toolchain gap:** `IEEEtran.bst` must be present to run BibTeX locally (fine on
  Overleaf). Minor: 3 migrated tables use the two-column `table*` float — harmless
  in single-column `article`, but you may switch them to `table`.

---

*Synchronization only. No manuscript content was rewritten; no existing files were
modified. Awaiting the later content-writing step to fill stubs, wire in the
migrated tables/figures, and add citations.*
