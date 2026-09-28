#!/usr/bin/env python3
"""Regenerate the manuscript figures that had no generator of their own.

Three of the six figures used by paper_neurocomputing/ were produced ad hoc and
left no script behind, so the reproducibility appendix could not account for
them. This module rebuilds them from data already on disk. Nothing here trains a
model or runs a solver; every input is a CSV or an .npz written by an earlier
experiment.

    fig_gain_by_kappa.pdf        <- experiments/tabular_encoding_ablation_T20_a20_seeds30/
    fig_redundancy_paired.pdf    <- experiments/redundancy_check/redundancy_summary.csv
    fig_qubo_interaction_graph.pdf <- results/ising/ising_analysis.npz

Each figure carries no embedded title: the caption in the manuscript is the
title, and duplicating it inside the image is redundant in an Elsevier layout.

Usage
-----
    python analysis/generate_manuscript_figures.py
    python analysis/generate_manuscript_figures.py --only gain
"""

from __future__ import annotations

import argparse
import csv
import collections
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

_ROOT = Path(__file__).resolve().parent.parent
_FIGS = _ROOT / "paper_neurocomputing" / "figures"

_ABLATION = _ROOT / "experiments" / "tabular_encoding_ablation_T20_a20_seeds30"
_REDUNDANCY = _ROOT / "experiments" / "redundancy_check" / "redundancy_summary.csv"
_ISING = _ROOT / "results" / "ising" / "ising_analysis.npz"

ALPHA_LEVEL = 0.05

_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
}

# Colour-blind-safe: blue for wins, orange for the loss, grey for ties.
C_WIN = "#1f5fa9"
C_LOSS = "#c8531b"
C_TIE = "#8a8a8a"


# ---------------------------------------------------------------------------
# shared loading
# ---------------------------------------------------------------------------

def load_ablation_cells():
    """Per-cell paired accuracies from the 30-seed encoding ablation.

    Returns {(encoding, dataset, kappa): (qubo[30], random[30])}, seeds aligned.
    """
    rows = []
    for path in sorted(glob.glob(str(_ABLATION / "*" / "*" / "results_detailed.csv"))):
        rows += list(csv.DictReader(open(path)))
    if not rows:
        raise SystemExit(f"no ablation CSVs under {_ABLATION}")

    acc = collections.defaultdict(dict)
    for r in rows:
        if r["method"] not in ("qubo", "random"):
            continue
        key = (r["encoding"], r["dataset"], float(r["k_ratio"]))
        acc[key].setdefault(r["method"], {})[int(r["seed"])] = float(r["accuracy"])

    cells = {}
    for key, d in acc.items():
        seeds = sorted(d["qubo"])
        cells[key] = (
            np.array([d["qubo"][s] for s in seeds]),
            np.array([d["random"][s] for s in seeds]),
        )
    return cells


def classify(q, r):
    """Paired Wilcoxon verdict for one cell: +1 win, -1 loss, 0 tie."""
    diff = q - r
    if not np.any(diff):
        return 0.0, 1.0, 0
    p = float(wilcoxon(q, r).pvalue)
    mean = float(diff.mean())
    if p >= ALPHA_LEVEL:
        return mean, p, 0
    return mean, p, (1 if mean > 0 else -1)


# ---------------------------------------------------------------------------
# figure 1: gain by kappa
# ---------------------------------------------------------------------------

def fig_gain_by_kappa(out: Path):
    """Advantage over random selection, one point per (encoding, dataset) cell.

    The previous version of this figure drew the significantly NEGATIVE cell
    with the same hollow marker it used for cells that were not significant,
    while its caption defined hollow as "not significant". A significant loss
    is not a tie, so it is drawn here as a distinct marker and counted
    separately.
    """
    cells = load_ablation_cells()
    kappas = sorted({k[2] for k in cells})

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    rng = np.random.default_rng(0)

    tally, extent = {}, {}
    for i, kap in enumerate(kappas):
        group = [(k, v) for k, v in cells.items() if k[2] == kap]
        gains, wins, losses = [], 0, 0
        for j, (key, (q, r)) in enumerate(sorted(group)):
            mean, _p, verdict = classify(q, r)
            gains.append(mean)
            x = i + float(rng.uniform(-0.16, 0.16))
            if verdict == 1:
                ax.plot(x, mean, "o", ms=5.5, color=C_WIN, mec=C_WIN, zorder=3)
                wins += 1
            elif verdict == -1:
                ax.plot(x, mean, "v", ms=7.0, color=C_LOSS, mec=C_LOSS, zorder=4)
                losses += 1
            else:
                ax.plot(x, mean, "o", ms=5.5, mfc="none", mec=C_TIE, mew=1.2, zorder=3)
        ax.plot([i - 0.30, i + 0.30], [np.mean(gains)] * 2, "-",
                color="#222222", lw=2.0, zorder=5)
        tally[kap] = (wins, losses, len(group), float(np.mean(gains)))
        extent[kap] = (min(gains), max(gains))

    ax.axhline(0.0, color="#999999", lw=0.8, zorder=1)

    top = max(hi for _lo, hi in extent.values())
    bot = min(lo for lo, _hi in extent.values())
    span = top - bot
    for i, kap in enumerate(kappas):
        wins, losses, n, _ = tally[kap]
        label = f"{wins}/{n} better"
        if losses:
            label += f", {losses}/{n} worse"
        ax.text(i, extent[kap][1] + 0.06 * span, label,
                ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(range(len(kappas)))
    ax.set_xticklabels([f"$\\kappa = {k:g}$\n({round((1-k)*100)}% removed)"
                        for k in kappas])
    ax.set_ylabel("gain  (QUBO $-$ Random)")
    ax.set_xlim(-0.55, len(kappas) - 0.45)
    ax.set_ylim(bot - 0.10 * span, top + 0.20 * span)

    handles = [
        Line2D([], [], marker="o", ls="", color=C_WIN, ms=5.5,
               label=f"significantly better ($p<{ALPHA_LEVEL}$)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=C_TIE, mew=1.2, ms=5.5,
               label="not significant"),
        Line2D([], [], marker="v", ls="", color=C_LOSS, ms=7.0,
               label=f"significantly worse ($p<{ALPHA_LEVEL}$)"),
        Line2D([], [], ls="-", color="#222222", lw=2.0, label="group mean"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24),
              ncol=2, handletextpad=0.5, columnspacing=1.4)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    for kap in kappas:
        wins, losses, n, mean = tally[kap]
        print(f"    kappa={kap:g}: mean={mean:+.4f}  better={wins}/{n}  "
              f"worse={losses}/{n}  ties={n - wins - losses}/{n}")
    return tally


# ---------------------------------------------------------------------------
# figure 2: redundancy, QUBO vs greedy top-k
# ---------------------------------------------------------------------------

def fig_redundancy_paired(out: Path):
    """Mean redundancy of the selected set, QUBO against greedy top-k."""
    rows = list(csv.DictReader(open(_REDUNDANCY)))
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["dataset"], float(r["kappa"]))][r["method"]] = (
            float(r["rho"]), float(r["u"])
        )

    keys = sorted(by)
    rho_q = np.array([by[k]["qubo"][0] for k in keys])
    rho_t = np.array([by[k]["topk"][0] for k in keys])
    u_q = np.array([by[k]["qubo"][1] for k in keys])
    u_t = np.array([by[k]["topk"][1] for k in keys])

    below = int((rho_q < rho_t).sum())
    cost = float(np.mean((u_t - u_q) / u_t))

    datasets = sorted({k[0] for k in keys})
    marks = dict(zip(datasets, ["o", "s", "^", "D", "v", "P", "X", "*"]))

    fig, ax = plt.subplots(figsize=(4.0, 3.9))

    lo = min(rho_q.min(), rho_t.min())
    hi = max(rho_q.max(), rho_t.max())
    pad = 0.05 * (hi - lo)
    lim = (lo - pad, hi + pad)
    ax.plot(lim, lim, "--", color="#666666", lw=1.0, zorder=1)
    ax.text(lim[0] + 0.42 * (lim[1] - lim[0]), lim[0] + 0.46 * (lim[1] - lim[0]),
            "equal redundancy", rotation=45, fontsize=8, color="#666666",
            ha="center", va="center", rotation_mode="anchor")

    for ds in datasets:
        idx = [i for i, k in enumerate(keys) if k[0] == ds]
        ax.plot(rho_t[idx], rho_q[idx], marks[ds], ms=6, color=C_WIN,
                mec="white", mew=0.6, ls="", label=ds, zorder=3)

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\bar{\rho}$ of the top-$k$ selection")
    ax.set_ylabel(r"$\bar{\rho}$ of the QUBO selection")
    ax.legend(loc="upper left", handletextpad=0.4)
    ax.text(0.97, 0.05,
            f"below the diagonal in {below}/{len(keys)} configurations",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    print(f"    below diagonal {below}/{len(keys)};  "
          f"mean relative utility cost {100*cost:.3f}%")
    return below, len(keys), cost


# ---------------------------------------------------------------------------
# figure 3: QUBO interaction graph
# ---------------------------------------------------------------------------

def fig_qubo_interaction_graph(out: Path, top_pct: float = 4.0):
    """Structure of one class-specific QUBO.

    The earlier version drew a cross-class majority vote while its caption
    described a single class-specific problem, and it drew only the strongest
    couplers without saying so, which made a complete interaction graph look
    sparse. This version fixes both: one class, and the full coupler set drawn
    faintly underneath the strongest ones.
    """
    import networkx as nx

    d = np.load(_ISING, allow_pickle=True)
    U, R = d["U"], d["R"]
    n = int(d["n_rams"])
    a = int(d["address_size"])
    c_idx = 0
    u = U[c_idx]

    iu = np.triu_indices(n, 1)
    rho = R[iu]
    n_pairs = len(rho)
    thr = float(np.percentile(rho, 100.0 - top_pct))

    g_layout = nx.Graph()
    g_layout.add_nodes_from(range(n))
    for i, j, w in zip(iu[0].tolist(), iu[1].tolist(), rho.tolist()):
        if w > 0.01:
            g_layout.add_edge(i, j, weight=w)
    pos = nx.spring_layout(g_layout, k=2.2 / np.sqrt(n), weight="weight",
                           iterations=500, seed=42)
    P = np.array([pos[i] for i in range(n)])

    fig, ax = plt.subplots(figsize=(5.6, 5.0))

    # every pair carries a coupler; draw them all so the graph reads as complete
    for i, j, w in zip(iu[0].tolist(), iu[1].tolist(), rho.tolist()):
        ax.plot(*zip(P[i], P[j]), "-", color="#3b6fa8",
                lw=0.25, alpha=0.035, zorder=1)
    strong = [(i, j, w) for i, j, w in
              zip(iu[0].tolist(), iu[1].tolist(), rho.tolist()) if w >= thr]
    for i, j, w in strong:
        ax.plot(*zip(P[i], P[j]), "-", color="#123c66",
                lw=0.4 + 2.0 * (w - thr) / max(rho.max() - thr, 1e-9),
                alpha=0.55, zorder=2)

    sc = ax.scatter(P[:, 0], P[:, 1], c=u, cmap="viridis", vmin=0.0, vmax=1.0,
                    s=95, edgecolors="#1a1a1a", linewidths=0.8, zorder=3)
    cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label(f"normalised utility $\\tilde{{U}}_{{c,r}}$  (class {c_idx})")

    ax.set_axis_off()
    handles = [
        Line2D([], [], marker="o", ls="", color="#4c72a8", mec="#1a1a1a",
               ms=8, label=f"RAM-selection variable $w_r$  ($R={n}$)"),
        Line2D([], [], ls="-", color="#123c66", lw=1.6,
               label=f"strongest {top_pct:g}% of couplers "
                     f"($\\rho_{{r,s}} \\geq {thr:.2f}$)"),
        Line2D([], [], ls="-", color="#3b6fa8", lw=1.0, alpha=0.35,
               label=f"remaining couplers (all {n_pairs} pairs are coupled)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=1, handletextpad=0.6)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    print(f"    R={n} (a={a}), class {c_idx}; {n_pairs} couplers, "
          f"{len(strong)} emphasised at rho >= {thr:.4f}")
    return n, a, n_pairs, len(strong), thr


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["gain", "redundancy", "graph"],
                    help="regenerate a single figure")
    args = ap.parse_args()

    plt.rcParams.update(_STYLE)
    (_FIGS / "characterization").mkdir(parents=True, exist_ok=True)
    (_FIGS / "structural").mkdir(parents=True, exist_ok=True)

    if args.only in (None, "gain"):
        out = _FIGS / "characterization" / "fig_gain_by_kappa.pdf"
        print(f"  {out.relative_to(_ROOT)}")
        fig_gain_by_kappa(out)

    if args.only in (None, "redundancy"):
        out = _FIGS / "characterization" / "fig_redundancy_paired.pdf"
        print(f"  {out.relative_to(_ROOT)}")
        fig_redundancy_paired(out)

    if args.only in (None, "graph"):
        out = _FIGS / "structural" / "fig_qubo_interaction_graph.pdf"
        print(f"  {out.relative_to(_ROOT)}")
        fig_qubo_interaction_graph(out)


if __name__ == "__main__":
    sys.exit(main())
