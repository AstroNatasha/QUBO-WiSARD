#!/usr/bin/env python3
"""
Generate publication-ready figures for the QUBO-WiSARD ablation study (exp06).

Figures produced
----------------
fig_ablation_accuracy_bar.{pdf,png}
    Bar chart at the canonical κ=0.8.
    Accuracy (mean ± std over seeds) for all 5 methods.
    Answers Q2: does the full formulation outperform simplified variants?

fig_ablation_accuracy_all_k.{pdf,png}
    Line plot across all κ values for all 5 methods.
    Only generated when the dataset contains more than one κ value.

fig_ablation_marginal_gains.{pdf,png}
    Incremental accuracy gain from each objective term (at κ=0.8).
    Shows the marginal contribution of:
      sparsity cost, utility selection, cardinality constraint, redundancy penalization.
    Answers Q1 (redundancy term) and Q3 (sparsity vs interactions).

Usage
-----
python analysis/generate_ablation_figures.py
python analysis/generate_ablation_figures.py --no-pdf
python analysis/generate_ablation_figures.py --canonical-k 0.8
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
    ABLATION_COLORS,
    ABLATION_LABELS,
    ABLATION_LINESTYLES,
    ABLATION_MARKERS,
    ABLATION_METHODS,
    FIGURES_DIR,
    MPL_STYLE,
    FIGSIZE_SINGLE,
    FIGSIZE_WIDE,
    compute_ablation_marginal_gains,
    compute_ablation_summary,
    load_exp06_detail,
)

FIGSIZE_ABLATION = (6.5, 3.5)   # wider panel for 5 methods


# ------------------------------------------------------------------
# Save helper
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
# Figure 1 — Bar chart at canonical κ
# ------------------------------------------------------------------

def fig_ablation_accuracy_bar(
    summary: pd.DataFrame,
    detail_df: pd.DataFrame,
    canonical_k: float,
    save_pdf: bool,
) -> None:
    """
    Vertical bar chart comparing all 5 methods at a single κ.

    Methods are ordered along the ablation chain. The baseline accuracy
    is shown as a horizontal dashed reference line.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=FIGSIZE_ABLATION)

    baseline = summary[summary["method"] == "baseline"]
    if baseline.empty:
        print("  [skip fig_ablation_accuracy_bar] — no baseline in summary")
        return

    b_mean = float(baseline["acc_mean"].iloc[0])
    b_std  = float(baseline["acc_std"].iloc[0])

    # Baseline band
    ax.axhline(b_mean, color=ABLATION_COLORS["baseline"],
               linestyle="--", linewidth=1.3, zorder=2, label=ABLATION_LABELS["baseline"])
    ax.axhspan(b_mean - b_std, b_mean + b_std,
               color=ABLATION_COLORS["baseline"], alpha=0.08, zorder=1)

    # Bars for the 4 non-baseline methods at canonical_k
    non_base = [m for m in ABLATION_METHODS if m != "baseline"]
    xs = np.arange(len(non_base))
    width = 0.60

    for i, method in enumerate(non_base):
        row = summary[(summary["method"] == method) & (summary["k_ratio"] == canonical_k)]
        if row.empty:
            # Try nearest available k_ratio
            available = summary[summary["method"] == method]["k_ratio"].dropna()
            if available.empty:
                continue
            nearest = available.values[np.argmin(np.abs(available.values - canonical_k))]
            row = summary[(summary["method"] == method) & (summary["k_ratio"] == nearest)]

        acc_m = float(row["acc_mean"].iloc[0])
        acc_s = float(row["acc_std"].iloc[0])

        bar = ax.bar(
            xs[i], acc_m,
            width=width,
            color=ABLATION_COLORS[method],
            alpha=0.78,
            zorder=3,
            label=ABLATION_LABELS[method],
        )
        ax.errorbar(
            xs[i], acc_m, yerr=acc_s,
            fmt="none", color="#222222", capsize=5, elinewidth=1.5, zorder=4,
        )
        # Value label above bar
        offset = acc_s + 0.002
        ax.text(xs[i], acc_m + offset, f"{acc_m:.4f}",
                ha="center", va="bottom", fontsize=8, color="#111111")

    ax.set_xticks(xs)
    ax.set_xticklabels(
        [ABLATION_LABELS[m] for m in non_base],
        rotation=18, ha="right", fontsize=8.5,
    )
    ax.set_ylabel("Accuracy")
    ax.set_title(rf"Ablation study — objective components  ($\kappa={canonical_k}$)")

    # Y range
    all_m = summary[summary["k_ratio"] == canonical_k]["acc_mean"].dropna()
    all_s = summary[summary["k_ratio"] == canonical_k]["acc_std"].dropna()
    if not all_m.empty:
        y_lo = (all_m.values - all_s.values).min() - 0.012
        y_hi = (all_m.values + all_s.values).max() + 0.025
        ax.set_ylim(y_lo, y_hi)

    ax.legend(loc="lower right", framealpha=0.9, fontsize=8)
    plt.tight_layout()
    _save(fig, "fig_ablation_accuracy_bar", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 2 — Line plot across all κ values
# ------------------------------------------------------------------

def fig_ablation_accuracy_all_k(
    summary: pd.DataFrame,
    save_pdf: bool,
) -> None:
    """
    Line plot: accuracy vs κ for all 5 methods.
    Baseline shown as horizontal dashed band.
    Only generated when ≥ 2 κ values are present.
    """
    k_ratios = sorted(summary["k_ratio"].dropna().unique())
    if len(k_ratios) < 2:
        print("  [skip fig_ablation_accuracy_all_k] — need ≥ 2 k_ratios")
        return

    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)

    baseline = summary[summary["method"] == "baseline"]
    if not baseline.empty:
        b_mean = float(baseline["acc_mean"].iloc[0])
        b_std  = float(baseline["acc_std"].iloc[0])
        ax.axhline(b_mean, color=ABLATION_COLORS["baseline"],
                   linestyle="--", linewidth=1.3, zorder=2,
                   label=ABLATION_LABELS["baseline"])
        ax.axhspan(b_mean - b_std, b_mean + b_std,
                   color=ABLATION_COLORS["baseline"], alpha=0.07, zorder=1)

    for method in [m for m in ABLATION_METHODS if m != "baseline"]:
        sub = summary[summary["method"] == method].sort_values("k_ratio")
        if sub.empty:
            continue
        ax.errorbar(
            sub["k_ratio"].values,
            sub["acc_mean"].values,
            yerr=sub["acc_std"].values,
            color=ABLATION_COLORS[method],
            marker=ABLATION_MARKERS[method],
            linestyle=ABLATION_LINESTYLES[method],
            linewidth=1.4,
            markersize=6,
            capsize=4,
            elinewidth=1.2,
            label=ABLATION_LABELS[method],
            zorder=3,
        )

    ax.set_xlabel(r"Compression ratio $\kappa$")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(k_ratios)
    ax.set_xticklabels([str(k) for k in k_ratios])

    all_acc = summary["acc_mean"].values
    all_std = summary["acc_std"].fillna(0).values
    ax.set_ylim((all_acc - all_std).min() - 0.012,
                (all_acc + all_std).max() + 0.015)

    ax.legend(loc="lower right", framealpha=0.9, fontsize=8)
    ax.set_title("Accuracy vs compression ratio — ablation")

    plt.tight_layout()
    _save(fig, "fig_ablation_accuracy_all_k", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 3 — Marginal gains (waterfall)
# ------------------------------------------------------------------

def fig_ablation_marginal_gains(
    detail_df: pd.DataFrame,
    canonical_k: float,
    save_pdf: bool,
) -> None:
    """
    Bar chart showing the marginal accuracy gain of each objective component.

    The four incremental steps in the ablation chain (at κ = canonical_k):
      1. Sparsity cost       : baseline → random
      2. Utility selection   : random → utility_only
      3. Cardinality constraint: utility_only → utility_cardinality
      4. Redundancy penalization: utility_cardinality → full_qubo

    Positive bars (blue) = accuracy gain; negative bars (red) = accuracy loss.
    """
    gains = compute_ablation_marginal_gains(detail_df, k_ratio=canonical_k)
    if gains.empty:
        print("  [skip fig_ablation_marginal_gains] — insufficient data")
        return

    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE)

    labels = gains["transition"].tolist()
    means  = gains["delta_mean"].values
    stds   = gains["delta_std"].values
    xs     = np.arange(len(labels))

    bar_colors = [
        ABLATION_COLORS["full_qubo"] if m >= 0 else ABLATION_COLORS["random"]
        for m in means
    ]

    bars = ax.bar(
        xs, means,
        yerr=stds,
        color=bar_colors,
        alpha=0.75,
        capsize=5,
        error_kw={"elinewidth": 1.5, "ecolor": "#333333"},
        width=0.55,
        zorder=3,
    )

    ax.axhline(0, color="black", linewidth=0.9, linestyle="--", zorder=2)

    # Value labels
    for bar, m, s in zip(bars, means, stds):
        sign   = "+" if m >= 0 else ""
        y_pos  = m + s + 0.001 if m >= 0 else m - s - 0.003
        va     = "bottom" if m >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"{sign}{m:.4f}",
                ha="center", va=va, fontsize=8)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5, ha="center")
    ax.set_ylabel(r"$\Delta$ Accuracy")
    ax.set_title(
        rf"Marginal gain of each objective term  ($\kappa={canonical_k}$)"
    )

    y_margin = (np.abs(means) + stds).max() * 0.25 + 0.005
    ax.set_ylim(means.min() - stds[means.argmin()] - y_margin,
                means.max() + stds[means.argmax()] + y_margin + 0.005)

    plt.tight_layout()
    _save(fig, "fig_ablation_marginal_gains", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    print("Loading exp06 results...")
    detail_df = load_exp06_detail()
    summary   = compute_ablation_summary(detail_df)

    n_seeds  = detail_df[detail_df["method"] == "baseline"]["seed"].nunique()
    k_ratios = sorted(detail_df["k_ratio"].dropna().unique().tolist())
    methods  = sorted(detail_df["method"].unique().tolist())
    print(f"  n_seeds={n_seeds}  k_ratios={k_ratios}  methods={methods}\n")

    save_pdf    = not args.no_pdf
    canonical_k = args.canonical_k

    print("Figure 1: accuracy bar chart at canonical κ")
    fig_ablation_accuracy_bar(summary, detail_df, canonical_k, save_pdf)

    print("Figure 2: accuracy line plot across all κ")
    fig_ablation_accuracy_all_k(summary, save_pdf)

    print("Figure 3: marginal gains of each objective component")
    fig_ablation_marginal_gains(detail_df, canonical_k, save_pdf)

    print("\nDone.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate ablation study figures for QUBO-WiSARD (exp06)"
    )
    p.add_argument("--no-pdf", action="store_true",
                   help="Skip PDF output (PNG only).")
    p.add_argument("--canonical-k", type=float, default=0.8,
                   help="Canonical κ used for bar chart and marginal gains (default: 0.8).")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
