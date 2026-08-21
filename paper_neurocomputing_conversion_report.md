# Neurocomputing / Elsevier Conversion Report

Adaptation of the stable full-paper draft (`paper_fullpaper/`) into an Elsevier CAS
single-column manuscript (`paper_neurocomputing/`). **Scientific content unchanged**;
only the document class, frontmatter, and bibliography style were adapted.
`paper_fullpaper/` and all result files were **not** modified.

Date: 2026-07-14

---

## 1. Exact ZIP used

```
neurocomputing_elsevier_template_latest.zip
```
(3.3 MB; the only ZIP used). Extracted into `tmp/neurocomputing_template_extracted/`
(freshly created; did not previously exist). The other repo ZIPs were **not** touched.

## 2. Template structure found

The archive is the **Elsevier CAS bundle** (`els-cas-templates/`, version 2.4):

- **Class files:** `cas-sc.cls` (single column) and `cas-dc.cls` (double column).
- **Support:** `cas-common.sty` (required macros/formatting).
- **Bibliography:** `cas-model2-names.bst` (author--year, `natbib`), sample `cas-refs.bib`.
- **Templates/samples:** `cas-sc-template.tex`, `cas-dc-template.tex`,
  `cas-sc-sample.tex`, `cas-dc-sample.tex` (+ compiled PDFs), `README`, `manifest.txt`,
  `figs/`, `thumbnails/`, `doc/`.

Frontmatter conventions (from `cas-sc-template.tex`): `\shorttitle`, `\shortauthors`,
`\title[mode=title]{}`, `\author[..]{}` with `\affiliation`/`\cormark`/`\ead`/`\credit`,
`\cortext`, `\begin{abstract}`, optional `\begin{graphicalabstract}`, **`\begin{highlights}`**,
`\begin{keywords}` (`\sep`-separated), `\maketitle`, `\printcredits` (CRediT), and
`\bibliographystyle{cas-model2-names}` + `\bibliography{...}`.

## 3. Does the template use elsarticle?

**No — it uses the newer Elsevier CAS classes (`cas-sc` / `cas-dc`), not `elsarticle`.**
CAS is the current Elsevier "Complex Article Standard" workflow and is accepted for
Neurocomputing submissions. The **single-column** class `cas-sc.cls` was chosen (matches
the single-column article layout of `paper_fullpaper/` and is standard for review copies).

## 4. Files created in `paper_neurocomputing/`

- `main.tex` — new CAS-based master file (frontmatter + `\input` of the content).
- `highlights.tex` — five research highlights (Elsevier `highlights` environment).
- `README.md` — build instructions and placeholder checklist.

## 5. Files copied from `paper_fullpaper/`

- `sections/*.tex` — all section files (content byte-identical; verified via `diff`).
- `appendices/*.tex` — `a_dataset_details`, `b_complete_results`, `c_reproducibility`.
- `tables/*.tex` — the six real result tables only (`final_protocol_table`,
  `final_recommended_results`, `encoding_ablation_summary`, `encoding_study`,
  `t15_vs_t20_comparison`, `tabular_summary`). **The archived/obsolete tables were not
  copied.**
- `figures/` — all 12 figures (PNG + PDF), preserved.
- `references.bib` — copied unchanged (citation content not modified).

## 6. Files adapted from the Neurocomputing (CAS) template

- `cas-sc.cls`, `cas-common.sty`, `cas-model2-names.bst` — copied verbatim from the
  template into `paper_neurocomputing/` (so the folder is self-contained for Overleaf).

## 7. Formatting changes made (LaTeX only; no scientific content changed)

- **Document class:** `\documentclass[11pt]{article}` → `\documentclass[a4paper,fleqn]{cas-sc}`.
- **Preamble:** dropped `babel`, `inputenc`, `fontenc`, `url`, `hyperref`, `tikz`,
  `geometry` (provided/handled by the CAS class, or unused — no `tikzpicture` in the body);
  kept the packages the body needs: `amsmath,amssymb,amsfonts`, `booktabs`, `multirow`,
  `algorithm`, `algpseudocode`. Added `natbib` (author--year) as required by CAS.
- **Frontmatter:** converted the `article` title/abstract into the CAS frontmatter
  (`\title[mode=title]`, `\shorttitle`, `\shortauthors`, author/affiliation block,
  `\begin{abstract}\input{sections/00_abstract}\end{abstract}`, `highlights`, `keywords`).
- **Bibliography style:** `\bibliographystyle{IEEEtran}` → `\bibliographystyle{cas-model2-names}`
  (required for the CAS/natbib workflow). `\bibliography{references}` unchanged; **no
  citation content edited**. All existing `\cite` keys still resolve.
- **Section content, tables, figures, and all result values are unchanged.**

Note: three wide tables (`final_protocol_table`, `t15_vs_t20_comparison`,
`encoding_ablation_summary`) use the `table*` float (defined by `cas-common.sty`); they
compile but should be checked visually for CAS text-width overflow after the first build.

## 8. Placeholders added (no author metadata invented)

| Placeholder | Location | Purpose |
|---|---|---|
| `TODO(author)` (×7) | `main.tex` frontmatter | author name(s), short authors, email, affiliation |
| `TODO(credit)` (×2) | author block + declarations | CRediT authorship contribution statement |
| `TODO(declarations)` | declarations section | declaration of competing interest |
| `TODO(data-availability)` | declarations section | data and code availability statement |
| `TODO(graphical-abstract)` | commented block | optional graphical abstract (not enabled) |

`\printcredits` is intentionally omitted while author/`\credit` info is `TODO`. Existing
`TODO(cite)` markers in the section files are **preserved** (deferred manual pass).

## 9. Compilation / structural-check result

**No local LaTeX toolchain is available** (`pdflatex` not installed), so the manuscript
was **not compiled**; a structural check was run instead and **passed**:

- All 14 active `\input` targets exist (abstract, highlights, 9 sections, 3 appendices).
- Template files present: `cas-sc.cls`, `cas-common.sty`, `cas-model2-names.bst`,
  `references.bib`, `highlights.tex`.
- All 6 `\includegraphics` figures exist (PNG/PDF, relative paths).
- All 6 `\input{tables/...}` targets exist; **no archived/obsolete table referenced**.
- **No duplicate labels, no dangling `\ref`, no unresolved `\cite`** (all cited keys are in
  `references.bib`).
- Content checks: only the five completed datasets appear as results; **no QUBO-beats-Full
  claim**; "quantum advantage" appears only in the negated disclaimer.

Expected to compile on Overleaf (which ships the CAS bundle) with
`pdflatex → bibtex → pdflatex → pdflatex`.

## 10. Remaining TODOs

**Author/legal (blocking for submission, not for compile):** `TODO(author)`,
`TODO(credit)`, `TODO(declarations)`, `TODO(data-availability)`, and the optional
`TODO(graphical-abstract)`.

**Citations (deferred, out of scope this pass):** `TODO(cite)` markers remain in four
section files (thermometer/DWN/Gaussian/quantile references, tabular dataset sources, and
the placeholder bib keys). All current `\cite` commands already resolve, so these do not
block compilation.

## 11. Instructions for uploading to Overleaf

1. In Overleaf, create a new project → **Upload Project**, and upload the entire
   `paper_neurocomputing/` folder (or zip it first and upload the zip).
2. Set the **main document** to `main.tex` (Menu → Main document).
3. Set the compiler to **pdfLaTeX** (Menu → Compiler). The CAS class files
   (`cas-sc.cls`, `cas-common.sty`, `cas-model2-names.bst`) are bundled in the folder, so
   no extra installation is needed.
4. Compile. On the first pass, resolve citations with the standard
   `pdflatex → bibtex → pdflatex → pdflatex` cycle (Overleaf does this automatically).
5. Fill in the `TODO(author)/credit/declarations/data-availability` placeholders in
   `main.tex` before submission, and visually check the three wide `table*` tables.

---

## Quality checks

1. `paper_fullpaper/` not modified — **confirmed** (byte-identical section diff; git clean).
2. Result files not modified — **confirmed** (`experiments/`, `results/` clean).
3. All section inputs in `paper_neurocomputing/main.tex` exist — **confirmed**.
4. All included tables exist — **confirmed** (6/6).
5. All included figures exist — **confirmed** (6/6 referenced; 12 present).
6. No obsolete archived tables included — **confirmed**.
7. Only completed datasets presented as results (MNIST, EMNIST Digits, PenDigits, Letter
   Recognition, Satimage) — **confirmed**.
8. No QUBO-beats-Full claim — **confirmed**.
9. No quantum-advantage claim (only negated disclaimers) — **confirmed**.
10. No citations invented — **confirmed** (references.bib copied unchanged; all `\cite`
    keys resolve).
11. Git status — **clean**: no tracked files modified/staged/deleted; new untracked paths
    are `paper_neurocomputing/` and `tmp/` only.

*Conversion complete. `paper_neurocomputing/` is ready to upload to Overleaf; compilation
could not be run locally (no LaTeX toolchain) but all structural checks pass.*
