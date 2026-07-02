#!/usr/bin/env python3
"""
Improved fig_tradeoff: compression-accuracy trade-off figure.

Changes vs original generate_figures.py:
  - Annotation positions hand-tuned per-point to guarantee no overlap
  - QUBO labels placed consistently above the QUBO curve
  - Random labels placed consistently below the Random curve
  - Curved connectors (arc3) avoid crossing line segments
  - Bbox padding increased; arrows are fully rendered
  - Baseline dotted reference span added for visual clarity
  - Figure width increased (8.5 in) for annotation breathing room
  - Cleaner spines, grid alpha, and font hierarchy

Usage
-----
    python analysis/generate_tradeoff_improved.py
    python analysis/generate_tradeoff_improved.py --no-pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "analysis"))

from utils import (
    COLORS, FIGURES_DIR, LABELS, LINESTYLES, MARKERS,
    compute_summary, load_exp05_detail,
)

# ── Publication-quality rcParams ─────────────────────────────────────────────
_STYLE = {
    "font.family":       "sans-serif",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.titleweight":  "bold",
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.grid":         True,
    "grid.alpha":        0.18,
    "grid.linestyle":    "--",
    "grid.linewidth":    0.6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
}

# ── Per-point annotation specs ────────────────────────────────────────────────
# Each entry: (κ, method) → dict(xytext, ha, va, rad)
#   xytext: absolute (x%, acc) of the text box centre
#   rad:    arrowprops connectionstyle arc radius (+ curves up, - curves down)
#
# Layout principle:
#   QUBO labels  → always placed ABOVE the point
#   Random labels → always placed BELOW the point
#   κ=0.6 pair  → spread left(Random)/right(QUBO) because x values are identical
_ANNOT: dict[tuple, dict] = {
    # ── QUBO ──────────────────────────────────────────────────────────
    (0.9, "qubo"): dict(
        xytext=(15.0, 0.689),
        ha="left", va="center", rad=-0.25,
    ),
    (0.8, "qubo"): dict(
        xytext=(25.5, 0.674),
        ha="left", va="center", rad=-0.20,
    ),
    (0.6, "qubo"): dict(
        xytext=(46.0, 0.663),
        ha="left", va="center", rad=-0.20,
    ),
    # ── Random ────────────────────────────────────────────────────────
    (0.9, "random"): dict(
        xytext=(5.5, 0.648),
        ha="right", va="center", rad=0.25,
    ),
    (0.8, "random"): dict(
        xytext=(14.0, 0.639),
        ha="center", va="top", rad=0.20,
    ),
    (0.6, "random"): dict(
        xytext=(33.5, 0.622),
        ha="right", va="center", rad=0.20,
    ),
}


def _annotate_point(
    ax: plt.Axes,
    x: float,
    y: float,
    label: str,
    spec: dict,
    color: str,
) -> None:
    """Draw a bbox annotation with a curved arrow connector."""
    ax.annotate(
        label,
        xy=(x, y),
        xytext=spec["xytext"],
        ha=spec["ha"],
        va=spec["va"],
        fontsize=9,
        fontweight="semibold",
        color=color,
        bbox=dict(
            boxstyle="round,pad=0.35",
            fc="white",
            ec=color,
            alpha=0.92,
            linewidth=0.9,
        ),
        arrowprops=dict(
            arrowstyle="-",
            color=color,
            lw=0.9,
            alpha=0.75,
            connectionstyle=f"arc3,rad={spec['rad']}",
        ),
        zorder=12,
    )


def fig_tradeoff_improved(summary: pd.DataFrame, save_pdf: bool) -> None:
    plt.rcParams.update(_STYLE)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))

    baseline = summary[summary["method"] == "baseline"].iloc[0]
    b_mean = float(baseline["acc_mean"])
    b_std  = float(baseline["acc_std"])

    all_acc = summary["acc_mean"].values
    all_std = summary["acc_std"].values
    x_max   = float(summary["reduction_pct"].max()) + 7.5
    y_lo    = float((all_acc - all_std).min()) - 0.022
    y_hi    = float((all_acc + all_std).max()) + 0.026

    # ── Baseline dotted reference span ──────────────────────────────
    ax.axhline(
        b_mean,
        color=COLORS["baseline"],
        linestyle=":",
        linewidth=1.0,
        alpha=0.50,
        zorder=1,
        xmin=0.0, xmax=1.0,
    )
    ax.axhspan(
        b_mean - b_std, b_mean + b_std,
        color=COLORS["baseline"], alpha=0.055, zorder=0,
    )

    # ── Baseline point ───────────────────────────────────────────────
    ax.errorbar(
        [0.0], [b_mean], yerr=[b_std],
        color=COLORS["baseline"],
        marker=MARKERS["baseline"],
        markersize=9,
        linestyle="",
        capsize=4,
        capthick=1.0,
        elinewidth=1.2,
        label=LABELS["baseline"],
        zorder=6,
    )
    ax.annotate(
        "Baseline",
        xy=(0.0, b_mean),
        xytext=(4.5, b_mean + 0.016),
        ha="left", va="center",
        fontsize=9, fontweight="semibold",
        color=COLORS["baseline"],
        bbox=dict(
            boxstyle="round,pad=0.35",
            fc="white",
            ec=COLORS["baseline"],
            alpha=0.92,
            linewidth=0.9,
        ),
        arrowprops=dict(
            arrowstyle="-",
            color=COLORS["baseline"],
            lw=0.9,
            alpha=0.75,
            connectionstyle="arc3,rad=-0.2",
        ),
        zorder=12,
    )

    # ── QUBO and Random curves + per-point annotations ───────────────
    for method in ("qubo", "random"):
        sub = summary[summary["method"] == method].sort_values("reduction_pct")
        if sub.empty:
            continue

        xs = sub["reduction_pct"].values
        ys = sub["acc_mean"].values
        es = sub["acc_std"].values

        ax.errorbar(
            xs, ys, yerr=es,
            color=COLORS[method],
            marker=MARKERS[method],
            linestyle=LINESTYLES[method],
            linewidth=1.6,
            markersize=7,
            capsize=4,
            capthick=1.0,
            elinewidth=1.2,
            label=LABELS[method],
            zorder=4,
        )

        for _, row in sub.iterrows():
            k_ratio = float(row["k_ratio"])
            spec = _ANNOT.get((k_ratio, method))
            if spec is None:
                continue
            _annotate_point(
                ax,
                x=float(row["reduction_pct"]),
                y=float(row["acc_mean"]),
                label=rf"$\kappa={k_ratio}$",
                spec=spec,
                color=COLORS[method],
            )

    # ── Axes ─────────────────────────────────────────────────────────
    ax.set_xlabel("RAM Reduction (%)", labelpad=6)
    ax.set_ylabel("Accuracy", labelpad=6)
    ax.set_xlim(-3.5, x_max)
    ax.set_ylim(y_lo, y_hi)

    # Format y-axis ticks to 3 decimal places
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3f}"))

    ax.set_title("Compression–Accuracy Trade-off", pad=10)

    ax.legend(
        loc="lower left",
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=9,
        fancybox=False,
        borderpad=0.7,
    )

    # Tick style
    ax.tick_params(axis="both", which="major", length=3, width=0.7)

    plt.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path_png = FIGURES_DIR / "fig_tradeoff.png"
    fig.savefig(path_png, dpi=300)
    print(f"  saved: {path_png.relative_to(_ROOT)}")
    if save_pdf:
        path_pdf = FIGURES_DIR / "fig_tradeoff.pdf"
        fig.savefig(path_pdf)
        print(f"  saved: {path_pdf.relative_to(_ROOT)}")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--no-pdf", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    detail_df = load_exp05_detail()
    summary   = compute_summary(detail_df)
    fig_tradeoff_improved(summary, save_pdf=not args.no_pdf)
    print("Done.")
