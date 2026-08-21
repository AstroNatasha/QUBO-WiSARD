# Overleaf ↔ Local Manuscript Sync Report

**Read-only inspection.** Nothing was copied, deleted, moved, or overwritten. Only
a fresh temporary extraction was created under `tmp/overleaf_latest_extracted/`.

Working directory: `/home/natasha/Documents/QUBO-WiZARD`
Date: 2026-07-13

---

## 1. Exact ZIP file used

```
QUBO_WiSARD__An_Ising_Formulation_for_Structural_Optimization_in_Weightless_Neural_Networks__1_latest.zip
```
- Confirmed present at repo root (36,855 bytes, dated 2026-07-13 13:06).
- **Only this ZIP was extracted.** The other two ZIPs were inspected for identity
  only (see §3) and were **not** used:
  - `QUBO_WiSARD__An_Ising_Formulation_..._Neural_Networks.zip` (no `__1_latest`, 2026-06-30) — **not used**
  - `paper_cbctq2026.zip` (2026-05-11) — **not used**

Extracted into: `tmp/overleaf_latest_extracted/` (did not previously exist; created fresh).

---

## 2. Extracted Overleaf directory structure

```
tmp/overleaf_latest_extracted/
├── main.tex                     % \documentclass[11pt]{article}, \bibliographystyle{IEEEtran}
├── README.md                    % "Overleaf Blueprint" — declares 2-page abstract obsolete
├── references.bib               % ~ placeholder-heavy bib (WISARD real; others "Placeholder")
├── sections/
│   ├── 00_abstract.tex          % REAL prose (revised narrative)
│   ├── 01_introduction.tex      % ~7 KB, real
│   ├── 02_background.tex        % ~1.7 KB
│   ├── 03_qubo_wisard.tex       % ~29 KB, real (largest)
│   ├── 04_experimental_methodology.tex % ~20 KB, real
│   ├── 05_design_study.tex      % ~4 KB
│   ├── 06_main_results.tex      % ~5.8 KB, real (inline results tables)
│   ├── 07_analysis.tex          % ~7.8 KB, real
│   ├── 10_conclusion.tex        % ~3.5 KB
│   └── related_works.tex        % STUB — literally "Refs Refs Refs"
├── appendices/
│   ├── a_dataset_details.tex    % STUB (one-line description)
│   ├── b_complete_results.tex   % STUB (one-line description)
│   └── c_reproducibility.tex    % STUB (one-line description)
└── tables/
    ├── dataset_plan.tex         % TEMPLATE — all values "TBD"
    ├── encoding_study.tex       % REAL image numbers (EMNIST/MNIST T=1..3)
    └── main_benchmark.tex       % TEMPLATE — all values "TBD"
```

**Nature of the Overleaf ZIP:** a **new full-paper blueprint**, not a finished
manuscript. `main.tex` uses a generic `\documentclass{article}` with
`\bibliographystyle{IEEEtran}`. Its README states: *"The previous 2-page abstract
is treated as obsolete. The new structure is designed for a full article with no
page limit."* The large sections (03, 04, 06, 07, 01) contain genuine draft prose;
`related_works`, the three appendices, and two of three tables are **stubs/TBD
templates**. It references **no figures** (`\includegraphics` count = 0) and does
**not** `\input` its `tables/` files (they are standalone, ready-to-include
assets). `tables/encoding_study.tex` is the one table already filled with real
data — the image encoding results (EMNIST T=3: 0.9484 / 0.9464).

---

## 3. Current repository manuscript structures

There are **two** local manuscript folders (plus their source ZIPs):

### A. `paper/` — CBCTQ 2026 branch  (from `paper_cbctq2026.zip`, 2026-05-11)
```
paper/
├── main.tex                 % \documentclass[english]{cbctq}   (CBCTQ 2026 template)
├── cbctq.cls, cbctq2026-logo.png
├── references.bib           % real bibliography
├── sections/                % SEMANTIC names (no numbers):
│   introduction, related_work, methodology, experimental_setup,
│   results_main, results_ablation, results_solver, results_statistical,
│   ising_analysis, limitations, conclusion, bibliography
├── tables/                  % FILLED real tables:
│   table_main, table_ablation, table_solver_comparison, table_statistical_tests,
│   table_ising, table_poster_main, table_poster_main_simple
├── figures/                 % 16 real PDF/PNG figures (ablation, ising, solver, tradeoff…)
└── template/cbctq2026/      % pristine template copy
```
44 git-tracked files. Contains real content ("QUBO-WiSARD" appears 19×), real
figures and filled result tables. **The file open in the IDE is
`paper/sections/results_statistical.tex`.**

### B. `QUBO_WiSARD__An_Ising_Formulation_..._Neural_Networks/` — CVPR branch  (from the 2026-06-30 ZIP)
```
QUBO_WiSARD__An_Ising_Formulation_.../
├── main.tex                 % \documentclass{article} + \usepackage[review]{cvpr}
│                            % title: "A Combinatorial Perspective on Weightless Neural Networks…"
├── cvpr.sty, ieeenat_fullname.bst, preamble.tex
├── main.bib                 % bibliography (note: main.bib, not references.bib)
├── rebuttal.tex
├── sec/                     % 0_abstract, 1_intro (~44 KB, real), 2_formatting,
│                            % 3_finalcopy, X_suppl  ← 2/3/X are CVPR TEMPLATE boilerplate
├── figures/                 % 5 real PNGs (accuracy_vs_address, factorial, pareto,
│                            %   optimization_time, quantum_feasibility)
└── main.aux/.bbl/.blg/.log/.out   % stale BUILD ARTIFACTS (should never be synced)
```
22 git-tracked files. A full-paper draft in CVPR format; `sec/1_intro.tex` is
substantial, but `sec/2_formatting`, `sec/3_finalcopy` ("…include your signed IEEE
copyright release form…") and `sec/X_suppl` are leftover template stubs. Carries
build artifacts.

---

## 4. Which manuscript folder appears to be the active local paper?

**Best assessment: `paper/` (the CBCTQ 2026 branch) is the actively-edited local
manuscript** — with a caveat, because the task rightly says not to assume.

Evidence for `paper/` being active:
- The IDE currently has `paper/sections/results_statistical.tex` open.
- Most substantive QUBO-WiSARD content locally ("QUBO-WiSARD" ×19 vs ×2 in the CVPR
  folder); real filled tables and 16 real figures.
- Larger tracked footprint (44 files) and a clean template separation.

Caveats / ambiguity:
- All `.tex` mtimes are `2026-07-09 17:11` (the repo checkout time), so **file
  timestamps do not distinguish activity** — the IDE signal and content depth are
  the deciding evidence, not mtimes.
- The CVPR folder (B) is a *full-paper* draft and shares the manuscript's title; it
  is the closest predecessor to the Overleaf ZIP (see §5). It is best read as an
  earlier full-paper branch, now largely inactive (template stubs + build
  artifacts remain).

---

## 5. Which folder corresponds most closely to the Overleaf ZIP?

**By lineage, scope and title: folder B (`QUBO_WiSARD__An_Ising_Formulation_…`).**
Both are *full-paper* versions of the same titled manuscript ("…An Ising
Formulation for Structural Optimization…"); the ZIP filename is derived from that
same title, and the Overleaf blueprint is the **revised successor** of the CVPR
full-paper draft (reorganized from `cvpr` + `sec/N_*` into `article` +
`sections/NN_*`, with a new thermometer / binary-response / multi-dataset
narrative).

**However, no local folder is a close *structural* match.** Key differences from
both:

| Aspect | Overleaf `__1_latest` | `paper/` (A) | CVPR folder (B) |
|---|---|---|---|
| Document class | `article` | `cbctq` | `cvpr` (`article`+sty) |
| Bib file / style | `references.bib` / `IEEEtran` | `references.bib` / cbctq | `main.bib` / `ieeenat` |
| Section layout | `sections/NN_name.tex` | `sections/name.tex` | `sec/N_name.tex` |
| Appendices | `appendices/a,b,c` | (in-body) | `sec/X_suppl` |
| Figures | **none referenced** | 16 real PDFs | 5 real PNGs |
| Tables | 2 TBD templates + 1 real | 7 filled | inline |
| Narrative | thermometer + binary + multi-dataset (NEW) | image-only | image-only |

Content probe: the Overleaf's distinctive phrases — *"thermometer"*, *"binary
WiSARD response"*, *"cardinality budget"*, *"structurally superior RAM subsets"* —
appear in **neither** local folder. The revised narrative is genuinely new.

**Conclusion:** the Overleaf ZIP is effectively a **third, newer structure** that
supersedes both local folders. It is closest to folder B by identity, but shares
real result *content* (image numbers) with the experiments that feed `paper/`.

---

## 6. Files that differ between Overleaf and local repo

No file shares an identical path with the Overleaf tree, so there is no in-place
"diff." By **basename**, these exist on both sides but differ completely (class,
content, or role):

| Basename | Overleaf | Local | Verdict |
|---|---|---|---|
| `main.tex` | `article`, IEEEtran, `\input{sections/NN_*}` | `paper/main.tex` (cbctq); `…/main.tex` (cvpr) | **entirely different** documents |
| `references.bib` | placeholder-heavy | `paper/references.bib` (real) | **different** (Overleaf less complete) |
| `README.md` | Overleaf blueprint readme | `…/README.md` (CVPR folder) | **different** |
| section files | `sections/NN_name.tex` | `paper/sections/name.tex`; `…/sec/N_*.tex` | **no name overlap** → not directly comparable |

---

## 7. Files that exist only in Overleaf (`__1_latest`)

- `main.tex` (article-class blueprint)
- `sections/00_abstract.tex`, `01_introduction.tex`, `02_background.tex`,
  `03_qubo_wisard.tex`, `04_experimental_methodology.tex`, `05_design_study.tex`,
  `06_main_results.tex`, `07_analysis.tex`, `10_conclusion.tex`, `related_works.tex`
- `appendices/a_dataset_details.tex`, `b_complete_results.tex`, `c_reproducibility.tex`
- `tables/dataset_plan.tex`, `encoding_study.tex`, `main_benchmark.tex`
- `references.bib` (its placeholder version), `README.md`

(The revised thermometer / binary-response / multi-dataset text and the
appendix/table scaffolding are unique to Overleaf.)

---

## 8. Files that exist only in the local repo

**In `paper/` (A):** `cbctq.cls`, `cbctq2026-logo.png`, `template/cbctq2026/*`
(`cbctq.cls/.docx/.pdf/.tex`, logo); `sections/` (introduction, related_work,
methodology, experimental_setup, results_main, results_ablation, results_solver,
results_statistical, ising_analysis, limitations, conclusion, bibliography);
`tables/` (table_main, table_ablation, table_solver_comparison,
table_statistical_tests, table_ising, table_poster_main, table_poster_main_simple);
`figures/` (16 PDF/PNG); `references.bib` (real).

**In CVPR folder (B):** `cvpr.sty`, `ieeenat_fullname.bst`, `preamble.tex`,
`main.bib`, `rebuttal.tex`; `sec/` (0_abstract, 1_intro, 2_formatting, 3_finalcopy,
X_suppl); `figures/` (5 PNG); **build artifacts** `main.aux/.bbl/.blg/.log/.out`.

---

## 9. Likely risks if we replace the local manuscript with the Overleaf version

1. **Loss of filled result tables.** Overleaf `tables/main_benchmark.tex` and
   `dataset_plan.tex` are **all "TBD"**; `paper/tables/*` are filled with real
   numbers. A blind replace would discard finished tables.
2. **Loss of the real bibliography.** Overleaf `references.bib` contains
   `Placeholder` entries; `paper/references.bib` and CVPR `main.bib` are real.
3. **Loss of all figures.** Overleaf references no figures and ships none;
   `paper/figures/` (16) and CVPR `figures/` (5) would be orphaned/lost if the
   local manuscript folder were overwritten.
4. **Build-toolchain mismatch.** Overleaf needs `IEEEtran.bst` (bundled on
   Overleaf, may be absent locally) and standard `article`; it does **not** use
   `cbctq.cls` or `cvpr.sty`. Overwriting `paper/` would strip the CBCTQ class it
   compiles against.
5. **Different venue/scope.** `paper/` targets CBCTQ 2026 (short); Overleaf is a
   full, no-page-limit article. They are different deliverables — replacing one
   with the other is a re-architecture, not an update.
6. **Stubbed sections.** `related_works` ("Refs Refs Refs") and the three
   appendices are placeholders; adopting them wholesale would regress any real
   related-work/appendix text held elsewhere.
7. **Accidental inclusion of build artifacts** if syncing via the CVPR folder
   (`.aux/.bbl/.log` should never be tracked/synced).

---

## 10. Recommended sync strategy

**Do not overwrite either local manuscript folder.** Treat the Overleaf
`__1_latest` blueprint as the **new canonical full-paper structure** and land it as
a *new* local folder, then migrate real assets into it:

1. **Create a new folder** (e.g. `paper_fullpaper/` or `manuscript_full/`) and copy
   the Overleaf extract there verbatim. Leave `paper/` and the CVPR folder
   untouched as historical branches.
2. **Migrate real content into the new structure** (content edits, not blind
   overwrites):
   - Replace the placeholder `references.bib` with real entries from
     `paper/references.bib` (and/or CVPR `main.bib`).
   - Fill the `TBD` tables (`main_benchmark.tex`, `dataset_plan.tex`) from our
     completed experiment results (`experiments/final_protocol_decision/`,
     `tabular_*`, `encoding/results_summary.csv`).
   - Bring in figures from `paper/figures/` as needed and add `\includegraphics`
     where sections call for them.
   - Provide `IEEEtran.bst` locally (or confirm it exists in the TeX install) for
     offline compiles.
3. **Keep the temporary extract** (`tmp/overleaf_latest_extracted/`) until the new
   folder is populated and verified, then it can be removed.
4. **Version the new folder in git** as the full-paper manuscript; keep `paper/`
   (CBCTQ) as a separate tracked branch/deliverable.

This preserves every real asset, avoids venue/class breakage, and adopts the
revised narrative safely.

---

## 11. Exact files that SHOULD be copied in a later step (pending approval)

Into a **new** manuscript folder (not over `paper/` or the CVPR folder):

- **From Overleaf extract** → new folder, verbatim: `main.tex`, `README.md`,
  `references.bib`, all `sections/*.tex`, all `appendices/*.tex`, all `tables/*.tex`.

Then, to make it complete/compilable (content migration, done deliberately):

- **From `paper/references.bib`** (and/or CVPR `main.bib`) → real entries into the
  new `references.bib` (replacing placeholders).
- **From `paper/figures/`** → figures the sections will reference, into a new
  `figures/`.
- **From completed experiments** → numbers to replace `TBD` in
  `tables/main_benchmark.tex` and `tables/dataset_plan.tex`.
- **`IEEEtran.bst`** → provide locally if not installed.

---

## 12. Exact files that should NOT be touched

- **Everything under `paper/`** — active CBCTQ branch (class, figures, filled
  tables, sections). Do not overwrite or delete.
- **Everything under `QUBO_WiSARD__An_Ising_Formulation_..._Neural_Networks/`** —
  historical CVPR full-paper branch. In particular **never** copy/track its build
  artifacts (`main.aux/.bbl/.blg/.log/.out`).
- **All three `.zip` files** at repo root (including the two non-target ZIPs).
- **`tmp/overleaf_latest_extracted/`** other than as the read source (leave in
  place for now; it is the extracted reference).
- Template/class assets: `paper/cbctq.cls`, `paper/template/**`, CVPR `cvpr.sty`,
  `ieeenat_fullname.bst`.

---

## Approval requested

No manuscript files have been copied, deleted, moved, or overwritten. Only
`tmp/overleaf_latest_extracted/` (temporary) and this report were created.

**Before I make any changes, please confirm:**
1. Should I proceed with the strategy in §10 — land the Overleaf blueprint into a
   **new** folder (please confirm the name, e.g. `paper_fullpaper/`) and migrate
   real bib/figures/tables into it — **without** modifying `paper/` or the CVPR
   folder?
2. Or do you want a different target (e.g., overwrite the CVPR folder, or start the
   new structure elsewhere)?

I will not copy, fill, or overwrite anything until you approve.
