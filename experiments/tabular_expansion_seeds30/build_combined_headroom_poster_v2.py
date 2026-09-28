#!/usr/bin/env python3
"""
Poster-revision copy of build_combined_headroom.py's headroom-vs-gain figure.

Editorial/visual revision only: same data, same statistics, same axes, same
threshold, same significance test, same markers. Only the title wording
changes. This script does NOT touch the original
paper_neurocomputing/figures/characterization/fig_headroom_predicts.pdf, nor
the original combined_headroom.csv or the two LaTeX tables that
build_combined_headroom.py also writes -- it calls only the data-loading and
statistics functions (copied verbatim) and a revised write_figure, writing to
a new file.

Data loading (load_ablation, load_expansion, summarise) is copied VERBATIM
from build_combined_headroom.py: no numerical value, threshold, or
significance computation is altered.

Source of the original figure:
    experiments/tabular_expansion_seeds30/build_combined_headroom.py
    (function write_figure, called from main())

Usage
-----
    .venv/bin/python experiments/tabular_expansion_seeds30/build_combined_headroom_poster_v2.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parents[2]
ABL = _ROOT / "experiments" / "tabular_encoding_ablation_T20_a20_seeds30"
EXP = _ROOT / "experiments" / "tabular_expansion_seeds30"
PAPER = _ROOT / "paper_neurocomputing"

THRESH_RUN = 0.01  # unchanged from the original script


# --------------------------------------------------------------------------
# Copied verbatim from build_combined_headroom.py -- no data or statistics
# are altered by this revision.
# --------------------------------------------------------------------------
def load_ablation() -> pd.DataFrame:
    frames = []
    for f in ABL.glob("*/*/results_detailed.csv"):
        frames.append(pd.read_csv(f))
    d = pd.concat(frames, ignore_index=True)
    base = (d[d.method == "baseline"]
            .groupby(["encoding", "dataset", "seed"]).accuracy.mean()
            .rename("acc_full"))
    piv = (d[d.method != "baseline"]
           .pivot_table(index=["encoding", "dataset", "seed", "k_ratio"],
                        columns="method", values="accuracy")
           .reset_index()
           .rename(columns={"k_ratio": "kappa", "qubo": "acc_qubo",
                            "random": "acc_random"}))
    piv = piv.merge(base, on=["encoding", "dataset", "seed"])
    piv["R"] = piv.dataset.map({"PenDigits": 16, "LetterRecognition": 16,
                                "Satimage": 36}).fillna(0).astype(int)
    return piv[["encoding", "dataset", "seed", "kappa",
                "acc_full", "acc_qubo", "acc_random", "R"]]


def load_expansion() -> pd.DataFrame:
    d = pd.read_csv(EXP / "expansion_detailed.csv")
    d["encoding"] = "gaussian"
    return d[["encoding", "dataset", "seed", "kappa",
              "acc_full", "acc_qubo", "acc_random", "R"]]


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (enc, ds, k), g in per_seed.groupby(["encoding", "dataset", "kappa"]):
        diff = (g.acc_qubo - g.acc_random).values
        try:
            p = float(wilcoxon(diff, alternative="two-sided").pvalue)
        except ValueError:  # all differences zero
            p = 1.0
        h = float((g.acc_full - g.acc_random).mean())
        gain = float(diff.mean())
        out.append(dict(encoding=enc, dataset=ds, kappa=k, n=len(g),
                        headroom=h, gain=gain,
                        captured=(gain / h if h > 0 else np.nan),
                        wins=int((diff > 0).sum()), p=p,
                        significant=bool(p < 0.05 and gain > 0)))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Revised figure: same data, axes, threshold, markers, legend semantics.
# Only the title string changed (editorial, per poster-revision request).
#
# Renders ONCE into a single in-memory figure, then saves that same figure
# object to every requested destination stem (pdf + png always, svg where
# requested) -- so every export is a direct save from the plotting source,
# never a conversion of one exported format into another.
# --------------------------------------------------------------------------
def write_figure_v2(s: pd.DataFrame, targets: list[tuple[Path, bool]]) -> list[Path]:
    """targets: list of (output_stem_without_suffix, want_svg)."""
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.axhline(0, color="0.75", lw=0.8, zorder=1)
    ax.axvspan(0, THRESH_RUN, color="0.92", zorder=0)
    ax.axvline(THRESH_RUN, color="0.55", lw=0.9, ls="--", zorder=2)

    orig = {"LetterRecognition", "PenDigits", "Satimage"}
    for is_new, mark, lab in ((False, "o", "original three datasets"),
                              (True, "s", "five added datasets")):
        sub = s[s.dataset.isin(orig) ^ is_new] if not is_new else s[~s.dataset.isin(orig)]
        if not is_new:
            sub = s[s.dataset.isin(orig)]
        for sig, fc in ((True, "#1f4e79"), (False, "none")):
            q = sub[sub.significant == sig]
            ax.scatter(q.headroom, q.gain, marker=mark, s=34,
                       facecolors=fc, edgecolors="#1f4e79", linewidths=1.0,
                       zorder=3,
                       label=f"{lab}, {'significant' if sig else 'not significant'}")

    ax.set_xscale("log")
    ax.set_xlim(6e-4, 3e-1)
    ax.set_xlabel(r"headroom  $h(\kappa) = \mathrm{Full} - \mathrm{Random}$")
    ax.set_ylabel(r"gain  $\mathrm{QUBO} - \mathrm{Random}$")
    ax.set_title("QUBO gain versus headroom", fontsize=10.5)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()

    written = []
    for stem, want_svg in targets:
        stem.parent.mkdir(parents=True, exist_ok=True)
        pdf_path, png_path = stem.with_suffix(".pdf"), stem.with_suffix(".png")
        fig.savefig(pdf_path, bbox_inches="tight")
        fig.savefig(png_path, bbox_inches="tight", dpi=300)
        written += [pdf_path, png_path]
        if want_svg:
            svg_path = stem.with_suffix(".svg")
            fig.savefig(svg_path, bbox_inches="tight")  # true vector export, not a PNG conversion
            written.append(svg_path)
    plt.close(fig)
    return written


def main():
    per_seed = pd.concat([load_ablation(), load_expansion()], ignore_index=True)
    s = summarise(per_seed)

    # Only the QAOA-poster-figures copy is (re)written by this run. The
    # existing paper_neurocomputing/figures/characterization/
    # fig_headroom_predicts_poster_v2.{pdf,png} from the previous run are
    # intentionally NOT in this target list, so this script never opens
    # that path for writing.
    qaoa_stem = _ROOT / "experiments" / "qaoa_poc" / "figures" / "fig_headroom_predicts_poster_v2"
    written = write_figure_v2(s, [(qaoa_stem, True)])

    print(f"cells: {len(s)}")
    for p in written:
        print(f"wrote: {p.relative_to(_ROOT)}")
    print("No CSV or LaTeX table was written by this script "
         "(only build_combined_headroom.py, unmodified, writes those).")
    print("paper_neurocomputing/figures/characterization/fig_headroom_predicts_poster_v2.*"
         " was not touched by this run.")


if __name__ == "__main__":
    main()
