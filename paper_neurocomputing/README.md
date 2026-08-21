# QUBO-WiSARD — Neurocomputing / Elsevier (CAS) manuscript

Elsevier CAS single-column version of the manuscript, adapted from `paper_fullpaper/`
(the scientifically stable source of truth). Scientific content is unchanged; only the
document class, frontmatter, and bibliography style were adapted for Elsevier.

- **Class:** `cas-sc.cls` (Elsevier Complex Article Standard, single column) + `cas-common.sty`.
- **Bibliography:** `natbib` (author--year) with `cas-model2-names.bst` and `references.bib`.
- **Entry point:** `main.tex`.

## Build

On Overleaf: upload the whole `paper_neurocomputing/` folder and set the main document to
`main.tex`. Locally (requires a TeX distribution with the Elsevier CAS bundle, or use the
bundled `cas-sc.cls`/`cas-common.sty`/`cas-model2-names.bst` in this folder):

```bash
cd paper_neurocomputing
pdflatex main
bibtex   main
pdflatex main
pdflatex main
```

## Placeholders to complete before submission

Author, legal, and CRediT information is not yet decided and is marked with `TODO(...)`
in `main.tex`:
- `TODO(author)` — author name(s), affiliation, email, short authors.
- `TODO(credit)` — CRediT authorship contribution statement.
- `TODO(declarations)` — declaration of competing interest.
- `TODO(data-availability)` — data and code availability statement.
- `TODO(graphical-abstract)` — optional graphical abstract (block is commented out).

Citation `TODO(cite)` markers remain in the section files (deferred to a separate manual
citation pass); all existing `\cite` keys already resolve in `references.bib`.

## Notes

- Content files (`sections/`, `appendices/`, `tables/`, `figures/`, `references.bib`) are
  copied from `paper_fullpaper/`; result values, figures, and tables are preserved exactly.
- The obsolete/archived tables from `paper_fullpaper/tables/archive_obsolete/` are **not**
  included.
- Wide tables (`final_protocol_table`, `t15_vs_t20_comparison`, `encoding_ablation_summary`)
  use the `table*` float; check them visually after the first compile and shrink/rotate if
  they overflow the CAS text width.
