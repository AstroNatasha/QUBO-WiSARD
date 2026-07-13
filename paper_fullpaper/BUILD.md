# Building `paper_fullpaper`

Full-paper manuscript (revised QUBO-WiSARD), `\documentclass{article}` with
`\bibliographystyle{IEEEtran}`. Entry point: `main.tex`.

## Overleaf
Upload the whole `paper_fullpaper/` folder and set the main document to
`main.tex`. `IEEEtran.bst` is bundled on Overleaf — no extra setup.

## Local compile
Requires a TeX distribution (TeX Live / MiKTeX) with `IEEEtran.bst`
(package `texlive-publishers` on Debian/Ubuntu). Then:

```bash
cd paper_fullpaper
pdflatex main
bibtex   main
pdflatex main
pdflatex main
```

or, equivalently:

```bash
latexmk -pdf main.tex
```

## Notes
- **No LaTeX toolchain is installed in the current environment**, so this
  manuscript has **not** been compiled here — only a structural sanity check was
  run (all `\input` targets resolve, bibliography present, all `\begin`/`\end`
  environments balanced, single `document` environment).
- `main.tex` currently issues **no `\cite` commands** and **no `\includegraphics`**,
  so it compiles without needing the bibliography or figures resolved yet.
- Two optional sections are intentionally commented out in `main.tex`
  (`08_quantum_discussion`, `09_limitations_future_work`) — those files do not
  exist yet and are not required.
- Migrated real result tables live in `tables/` (e.g. `final_protocol_table.tex`);
  they are **not yet `\input`** by any section — include them when writing the
  results. Some use the two-column `table*` float; in a single-column `article`
  that is harmless but you may prefer `table`.
- Migrated figures live under `figures/{final_decision,encoding_ablation,structural}/`;
  they are **not yet referenced**. Add `\graphicspath` or full paths when you
  `\includegraphics` them.
