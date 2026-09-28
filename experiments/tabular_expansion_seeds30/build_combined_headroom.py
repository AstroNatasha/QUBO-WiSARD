#!/usr/bin/env python3
"""
Combine the encoding ablation and the dataset expansion into the headroom
artifacts the manuscript uses.

The paper's screening claim is about headroom, not about any one study, so the
table and the figure that carry it should show every cell measured under the
tabular protocol. This reads per-seed results from both sources and writes:

    paper_neurocomputing/tables/headroom_captured.tex
    paper_neurocomputing/tables/expansion_results.tex
    paper_neurocomputing/figures/characterization/fig_headroom_predicts.pdf

Sources, both 30 seeds and both under the identical protocol:
    tabular_encoding_ablation_T20_a20_seeds30   3 encodings x 3 datasets x 3 kappa
    tabular_expansion_seeds30                   gaussian x 5 datasets x 3 kappa

Significance is recomputed here from the paired per-seed differences rather than
read from either study's summary, so the two halves are tested identically.
"""

from __future__ import annotations

import sys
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

THRESH_RUN, THRESH_SKIP = 0.01, 0.005


def load_ablation() -> pd.DataFrame:
    """Per-seed rows from the encoding ablation, one row per cell and seed."""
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
        except ValueError:                       # all differences zero
            p = 1.0
        h = float((g.acc_full - g.acc_random).mean())
        gain = float(diff.mean())
        out.append(dict(encoding=enc, dataset=ds, kappa=k, n=len(g),
                        headroom=h, gain=gain,
                        captured=(gain / h if h > 0 else np.nan),
                        wins=int((diff > 0).sum()), p=p,
                        significant=bool(p < 0.05 and gain > 0)))
    return pd.DataFrame(out)


def write_table(s: pd.DataFrame, path: Path) -> None:
    """LaTeX table, grouped by encoding then dataset, matching the previous format."""
    # Sort so the three datasets the protocol was fixed on come first inside each
    # encoding block and the five added afterwards follow, which is what the caption
    # promises; plain alphabetical order interleaves them.
    orig = {"LetterRecognition", "PenDigits", "Satimage"}
    enc_order = {"uniform": 0, "quantile": 1, "gaussian": 2}
    s = s.assign(_e=s.encoding.map(enc_order),
                 _n=(~s.dataset.isin(orig)).astype(int))
    s = s.sort_values(["_e", "_n", "dataset", "kappa"]).drop(columns=["_e", "_n"])
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        (r"\caption{Headroom and the share of it recovered, $n=30$ per cell, over all "
         r"$42$ cells measured under the tabular protocol. \emph{Headroom} is "
         r"Full$-$Random: the accuracy a perfect selector could recover at that budget. "
         r"\emph{Captured} is (QUBO$-$Random)/headroom. The raw gain spans two orders of "
         r"magnitude across cells while the captured share is far more stable, which "
         r"locates the variability in the task rather than in the method. The five "
         r"datasets below the second rule were added after the protocol was fixed and "
         r"were run under it unchanged.}"),
        r"\label{tab:headroom}",
        r"\begin{tabular}{ll r rrr}", r"\toprule",
        r"Enc. & Dataset & $\kappa$ & Headroom & Gain & Captured \\",
    ]
    prev_enc = prev_ds = None
    prev_new = None
    for _, r in s.iterrows():
        is_new = r.dataset not in orig
        if r.encoding != prev_enc:
            if prev_enc is not None:
                lines.append(r"\midrule")
            prev_ds = None
        elif is_new and prev_new is False:
            lines.append(r"\midrule\midrule")
            prev_ds = None
        enc = _tex(r.encoding) if r.encoding != prev_enc else ""
        ds = _tex(r.dataset) if r.dataset != prev_ds else ""
        cap = "--" if not np.isfinite(r.captured) else f"{100*r.captured:.0f}\\%"
        lines.append(f"{enc} & {ds} & {r.kappa:.1f} & {r.headroom:.4f} & "
                     f"{r.gain:+.4f} & {cap} \\\\")
        prev_enc, prev_ds, prev_new = r.encoding, r.dataset, is_new
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines))


def _tex(s: str) -> str:
    return str(s).replace("_", r"\_")


def write_figure(s: pd.DataFrame, path: Path) -> None:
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

    # Plain log, not symlog: every headroom measured is strictly positive (the
    # smallest is 0.0024), so the linear region symlog inserts around zero only
    # produced a stray "0" tick at the left edge.
    ax.set_xscale("log")
    ax.set_xlim(6e-4, 3e-1)
    ax.set_xlabel(r"headroom  $h(\kappa) = \mathrm{Full} - \mathrm{Random}$")
    ax.set_ylabel(r"gain  $\mathrm{QUBO} - \mathrm{Random}$")
    ax.set_title("Headroom predicts whether structural selection is worth running",
                 fontsize=9.5)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


NICE = {"OpticalDigits": "Optical Digits", "Texture": "Texture",
        "Waveform": "Waveform", "ImageSegmentation": "Image Segmentation",
        "Vehicle": "Vehicle"}


def write_expansion_table(per_seed: pd.DataFrame, path: Path) -> None:
    """Per-cell results for the five datasets added after the protocol was fixed."""
    d = per_seed[per_seed.dataset.isin(NICE)]
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        (r"\caption{The five tabular datasets added after the protocol was fixed, run "
         r"under it unchanged with the Gaussian thermometer at $T=20$, $a=20$ and $30$ "
         r"seeds per cell. Gain is QUBO$-$Random, and it carries a two-sided Wilcoxon "
         r"signed-rank test on the paired per-seed differences ($^{*}p<0.05$, "
         r"$^{**}p<0.01$, $^{***}p<0.001$). Ordered by headroom rather than by dataset "
         r"these fall into the same pattern as the original three, which "
         r"Section~\ref{sec:when} tests against all $42$ cells together.}"),
        r"\label{tab:expansion}", r"\begin{tabular}{lr r rrr r r r}", r"\toprule",
        r"Dataset & $R$ & $\kappa$ & Full & Rand & QUBO & Gain & Wins & $p$\\",
        r"\midrule",
    ]
    prev = None
    for ds in ["OpticalDigits", "Texture", "Waveform", "ImageSegmentation", "Vehicle"]:
        for k in sorted(d[d.dataset == ds].kappa.unique()):
            g = d[(d.dataset == ds) & (d.kappa == k)]
            diff = (g.acc_qubo - g.acc_random).values
            p_val = float(wilcoxon(diff, alternative="two-sided").pvalue)
            m = diff.mean()
            st = ("" if (m <= 0 or p_val >= .05) else
                  r"$^{***}$" if p_val < .001 else
                  r"$^{**}$" if p_val < .01 else r"$^{*}$")
            if prev is not None and ds != prev:
                lines.append(r"\addlinespace")
            name = NICE[ds] if ds != prev else ""
            rr = f"{int(g.R.max())}" if ds != prev else ""
            lines.append(
                f"{name} & {rr} & {k:.1f} & {g.acc_full.mean():.4f} & "
                f"{g.acc_random.mean():.4f} & {g.acc_qubo.mean():.4f} & "
                f"${m:+.4f}${st} & {int((diff > 0).sum())}/30 & "
                f"{'<0.0001' if p_val < 1e-4 else f'{p_val:.4f}'}\\\\")
            prev = ds
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines))


def main():
    per_seed = pd.concat([load_ablation(), load_expansion()], ignore_index=True)
    s = summarise(per_seed)
    s.to_csv(EXP / "combined_headroom.csv", index=False)

    write_table(s, PAPER / "tables" / "headroom_captured.tex")
    write_expansion_table(per_seed, PAPER / "tables" / "expansion_results.tex")
    write_figure(s, PAPER / "figures" / "characterization" / "fig_headroom_predicts.pdf")

    run = s[s.headroom > THRESH_RUN]
    skip = s[s.headroom <= THRESH_SKIP]
    marg = s[(s.headroom > THRESH_SKIP) & (s.headroom <= THRESH_RUN)]
    print(f"cells: {len(s)}  (ablation 27 + expansion 15)")
    print(f"  h > {THRESH_RUN}:   {len(run)} cells, "
          f"{int(run.significant.sum())} significant")
    print(f"  h <= {THRESH_SKIP}: {len(skip)} cells, "
          f"{int((~skip.significant).sum())} correctly not significant")
    print(f"  marginal:      {len(marg)} cells, "
          f"{int(marg.significant.sum())} significant")
    bad_run = run[~run.significant]
    bad_skip = skip[skip.significant]
    if len(bad_run):
        print("\n  RUN-side misses (rule said run, no significant gain):")
        print(bad_run[["encoding", "dataset", "kappa", "headroom", "gain", "p"]]
              .round(4).to_string(index=False))
    if len(bad_skip):
        print("\n  SKIP-side misses (rule said skip, gain was significant):")
        print(bad_skip[["encoding", "dataset", "kappa", "headroom", "gain", "p"]]
              .round(4).to_string(index=False))
    print(f"\n  captured share, h > {THRESH_RUN}: "
          f"{100*run.captured.mean():.0f}% +/- {100*run.captured.std():.0f}%")


if __name__ == "__main__":
    main()
