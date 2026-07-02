#!/usr/bin/env python3
"""
Generate publication-ready figures for the QUBO-WiSARD paper.

Figures produced
----------------
fig_accuracy_vs_k.{pdf,png}
    Accuracy vs kappa for Baseline, QUBO-WiSARD, and Random.
    Baseline as horizontal dashed line + shaded ±std band.
    QUBO and Random as line plots with ±std error bars.

fig_tradeoff.{pdf,png}
    RAM reduction (%) vs accuracy for all methods.
    Illustrates the compression-accuracy trade-off.

fig_delta_qubo_random.{pdf,png}
    QUBO − Random accuracy delta per kappa.
    Computed per seed before aggregation.
    Dashed zero reference line.

Usage
-----
python analysis/generate_figures.py
python analysis/generate_figures.py --no-pdf   # PNG only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "analysis"))
from utils import (
    COLORS, FIGSIZE_SINGLE, FIGSIZE_WIDE, FIGURES_DIR,
    LABELS, LINESTYLES, MARKERS, MPL_STYLE,
    compute_qubo_minus_random, compute_summary, load_exp05_detail,
)


# ------------------------------------------------------------------
# Shared save helper
# ------------------------------------------------------------------

def _save(fig: plt.Figure, stem: str, save_pdf: bool) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path_png = FIGURES_DIR / f"{stem}.png"
    fig.savefig(path_png)
    print(f"  saved: {path_png.relative_to(_ROOT)}")
    if save_pdf:
        path_pdf = FIGURES_DIR / f"{stem}.pdf"
        fig.savefig(path_pdf)
        print(f"  saved: {path_pdf.relative_to(_ROOT)}")


# ------------------------------------------------------------------
# Figure 1 — Accuracy vs kappa
# ------------------------------------------------------------------

def fig_accuracy_vs_k(summary: pd.DataFrame, save_pdf: bool) -> None:
    """
    Line plot: accuracy vs kappa for QUBO and Random.
    Baseline shown as a horizontal dashed line with ±std shaded band.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)

    # Baseline: horizontal band
    baseline = summary[summary["method"] == "baseline"].iloc[0]
    b_mean, b_std = baseline["acc_mean"], baseline["acc_std"]
    ax.axhline(b_mean, color=COLORS["baseline"], linestyle="--", linewidth=1.4,
               label=LABELS["baseline"], zorder=2)
    ax.axhspan(b_mean - b_std, b_mean + b_std,
               color=COLORS["baseline"], alpha=0.08, zorder=1)

    # QUBO and Random lines
    k_ratios = sorted(summary["k_ratio"].dropna().unique())
    for method in ("qubo", "random"):
        sub = summary[summary["method"] == method].sort_values("k_ratio")
        if sub.empty:
            continue
        acc_m = sub["acc_mean"].values
        acc_s = sub["acc_std"].values
        ax.errorbar(
            k_ratios, acc_m, yerr=acc_s,
            color=COLORS[method],
            marker=MARKERS[method],
            linestyle=LINESTYLES[method],
            linewidth=1.4,
            markersize=6,
            capsize=4,
            elinewidth=1.2,
            label=LABELS[method],
            zorder=3,
        )

    ax.set_xlabel(r"Compression ratio $\kappa$")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(k_ratios)
    ax.set_xticklabels([str(k) for k in k_ratios])

    # Y range: leave 2× std of headroom above/below data extremes
    all_acc = summary["acc_mean"].values
    all_std = summary["acc_std"].values
    y_lo = (all_acc - all_std).min() - 0.01
    y_hi = (all_acc + all_std).max() + 0.012
    ax.set_ylim(y_lo, y_hi)

    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_title("Accuracy vs compression ratio")

    plt.tight_layout()
    _save(fig, "fig_accuracy_vs_k", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 2 — Trade-off: RAM reduction vs accuracy
# ------------------------------------------------------------------

def fig_tradeoff(summary: pd.DataFrame, save_pdf: bool) -> None:
    """
    Scatter/line plot: RAM reduction (%) vs accuracy.
    Baseline at (0%, baseline_acc).
    QUBO and Random connected across kappa values.
    Points labelled with their kappa value.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    baseline = summary[summary["method"] == "baseline"].iloc[0]
    b_mean = baseline["acc_mean"]
    b_std  = baseline["acc_std"]

    # Baseline marker
    ax.errorbar(
        [0.0], [b_mean], yerr=[b_std],
        color=COLORS["baseline"],
        marker=MARKERS["baseline"],
        markersize=8,
        linestyle="",
        capsize=4,
        elinewidth=1.2,
        label=LABELS["baseline"],
        zorder=5,
    )

    # Baseline annotation
    ax.annotate(
        "Baseline",
        xy=(0.0, b_mean),
        xytext=(2.0, b_mean + 0.012),
        fontsize=8,
        color=COLORS["baseline"],
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.25",
            fc="white",
            ec=COLORS["baseline"],
            alpha=0.85,
            linewidth=0.8,
        ),
        arrowprops=dict(
            arrowstyle="-",
            color=COLORS["baseline"],
            lw=0.8,
            alpha=0.7,
        ),
        zorder=10,
    )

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
            linewidth=1.4,
            markersize=6,
            capsize=4,
            elinewidth=1.2,
            label=LABELS[method],
            zorder=3,
        )

        # Annotate with kappa values using alternating offsets
        offsets = [
            (-1.4,  0.012),
            ( 1.4,  0.012),
            (-1.4, -0.012),
            ( 1.4, -0.012),
            ( 0.0,  0.016),
            ( 0.0, -0.016),
        ]

        for i, (_, row) in enumerate(sub.iterrows()):
            dx, dy = offsets[i % len(offsets)]

            ax.annotate(
                rf"$\kappa={row['k_ratio']}$",
                xy=(row["reduction_pct"], row["acc_mean"]),
                xytext=(
                    row["reduction_pct"] + dx,
                    row["acc_mean"] + dy,
                ),
                fontsize=7,
                color=COLORS[method],
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    fc="white",
                    ec=COLORS[method],
                    alpha=0.85,
                    linewidth=0.8,
                ),
                arrowprops=dict(
                    arrowstyle="-",
                    color=COLORS[method],
                    lw=0.8,
                    alpha=0.7,
                ),
                zorder=10,
            )

    ax.set_xlabel("RAM Reduction (%)")
    ax.set_ylabel("Accuracy")

    all_acc = summary["acc_mean"].values
    all_std = summary["acc_std"].values

    ax.set_ylim(
        (all_acc - all_std).min() - 0.02,
        (all_acc + all_std).max() + 0.025,
    )

    ax.set_xlim(
        -3,
        summary["reduction_pct"].max() + 6,
    )

    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="lower right",
        framealpha=0.9,
        fontsize=8,
    )

    ax.set_title("Compression–accuracy trade-off")

    plt.tight_layout()
    _save(fig, "fig_tradeoff", save_pdf)
    plt.close(fig)

# ------------------------------------------------------------------
# Figure 3 — QUBO − Random delta per kappa
# ------------------------------------------------------------------

def fig_delta_qubo_random(detail_df: pd.DataFrame, save_pdf: bool) -> None:
    """
    Bar chart: mean per-seed (acc_qubo − acc_random) with ±std error bars.

    The delta is computed per seed before aggregation so the std reflects
    the variance of the advantage, not of the individual accuracies.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE)

    delta_stats = compute_qubo_minus_random(detail_df)
    k_ratios = delta_stats["k_ratio"].values
    means    = delta_stats["delta_mean"].values
    stds     = delta_stats["delta_std"].values

    bar_colors = [
        COLORS["qubo"] if m >= 0 else COLORS["random"]
        for m in means
    ]

    bars = ax.bar(
        [str(k) for k in k_ratios],
        means,
        yerr=stds,
        color=bar_colors,
        alpha=0.75,
        capsize=5,
        error_kw={"elinewidth": 1.5, "ecolor": "#333333"},
        width=0.45,
        zorder=3,
    )

    # Zero reference line
    ax.axhline(0, color="black", linewidth=0.9, linestyle="--", zorder=2)

    # Value labels above/below each bar
    for bar, m, s in zip(bars, means, stds):
        sign = "+" if m >= 0 else ""
        y_pos = m + s + 0.001 if m >= 0 else m - s - 0.003
        va    = "bottom" if m >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{sign}{m:.4f}",
            ha="center", va=va,
            fontsize=8.5,
        )

    ax.set_xlabel(r"Compression ratio $\kappa$")
    ax.set_ylabel(r"$\Delta$ Accuracy  (QUBO $-$ Random)")
    ax.set_title("QUBO advantage over random selection")

    y_margin = max(stds) + 0.008
    ax.set_ylim(min(means) - y_margin, max(means) + y_margin + 0.005)

    plt.tight_layout()
    _save(fig, "fig_delta_qubo_random", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    print("Loading results...")
    detail_df = load_exp05_detail()
    summary   = compute_summary(detail_df)

    n_seeds = detail_df[detail_df["method"] == "baseline"]["seed"].nunique()
    k_ratios = sorted(detail_df["k_ratio"].dropna().unique().tolist())
    print(f"  n_seeds={n_seeds}  k_ratios={k_ratios}\n")

    save_pdf = not args.no_pdf

    print("Figure 1: accuracy vs kappa")
    fig_accuracy_vs_k(summary, save_pdf)

    print("Figure 2: trade-off reduction vs accuracy")
    fig_tradeoff(summary, save_pdf)

    print("Figure 3: QUBO − Random delta per kappa")
    fig_delta_qubo_random(detail_df, save_pdf)

    print("\nDone.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate QUBO-WiSARD paper figures")
    p.add_argument("--no-pdf", action="store_true",
                   help="Skip PDF output (PNG only).")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
