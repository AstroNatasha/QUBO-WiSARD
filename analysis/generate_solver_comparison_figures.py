#!/usr/bin/env python3
"""
Generate publication-ready figures for the solver comparison study (exp07).

Figures produced
----------------
fig_solver_accuracy.{pdf,png}
    Bar chart: accuracy (mean ± std) for all 3 solvers vs baseline.
    Directly shows whether different backends produce equivalent results.

fig_solver_energy_time.{pdf,png}
    Two-panel figure.
    Left  — solver energy per class (mean ± std over seeds × classes).
            Lower energy = better QUBO solution found.
    Right — solve time (seconds, log scale).
            Directly shows the computational cost difference between backends.

fig_solver_energy_vs_accuracy.{pdf,png}
    Scatter plot: solver energy (x) vs accuracy (y), one point per seed.
    Three colours (one per solver).
    Shows whether lower energy consistently predicts better accuracy.

Usage
-----
python analysis/generate_solver_comparison_figures.py
python analysis/generate_solver_comparison_figures.py --no-pdf
python analysis/generate_solver_comparison_figures.py --canonical-k 0.8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "analysis"))

from utils import (
    FIGURES_DIR,
    FIGSIZE_SINGLE,
    FIGSIZE_WIDE,
    MPL_STYLE,
    SOLVER_COLORS,
    SOLVER_LABELS,
    SOLVER_MARKERS,
    SOLVER_NAMES,
    compute_solver_summary,
    load_exp07_detail,
)

FIGSIZE_TWOROW = (7.0, 3.0)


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
# Figure 1 — Accuracy bar chart
# ------------------------------------------------------------------

def fig_solver_accuracy(
    summary: pd.DataFrame,
    canonical_k: float,
    save_pdf: bool,
) -> None:
    """
    Bar chart: accuracy (mean ± std) for the three solvers at canonical κ.
    Baseline shown as a horizontal dashed reference line.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))

    baseline = summary[summary["method"] == "baseline"]
    b_mean = float(baseline["acc_mean"].iloc[0]) if not baseline.empty else float("nan")
    b_std  = float(baseline["acc_std"].iloc[0])  if not baseline.empty else 0.0

    ax.axhline(b_mean, color=SOLVER_COLORS["baseline"],
               linestyle="--", linewidth=1.3, zorder=2,
               label=SOLVER_LABELS["baseline"])
    ax.axhspan(b_mean - b_std, b_mean + b_std,
               color=SOLVER_COLORS["baseline"], alpha=0.08, zorder=1)

    xs = np.arange(len(SOLVER_NAMES))
    for i, method in enumerate(SOLVER_NAMES):
        row = summary[(summary["method"] == method) & (summary["k_ratio"] == canonical_k)]
        if row.empty:
            continue
        acc_m = float(row["acc_mean"].iloc[0])
        acc_s = float(row["acc_std"].iloc[0])

        ax.bar(xs[i], acc_m, width=0.55,
               color=SOLVER_COLORS[method], alpha=0.78, zorder=3,
               label=SOLVER_LABELS[method])
        ax.errorbar(xs[i], acc_m, yerr=acc_s,
                    fmt="none", color="#222222", capsize=5, elinewidth=1.5, zorder=4)
        ax.text(xs[i], acc_m + acc_s + 0.002, f"{acc_m:.4f}",
                ha="center", va="bottom", fontsize=8)

    ax.set_xticks(xs)
    ax.set_xticklabels([SOLVER_LABELS[m] for m in SOLVER_NAMES], fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_title(rf"Solver comparison — accuracy  ($\kappa={canonical_k}$)")

    all_m = summary[summary["k_ratio"] == canonical_k]["acc_mean"].dropna().values
    all_s = summary[summary["k_ratio"] == canonical_k]["acc_std"].fillna(0).values
    if len(all_m):
        ax.set_ylim((all_m - all_s).min() - 0.012,
                    (all_m + all_s).max() + 0.025)

    ax.legend(loc="lower right", framealpha=0.9, fontsize=8)
    plt.tight_layout()
    _save(fig, "fig_solver_accuracy", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 2 — Energy and solve time (two-panel)
# ------------------------------------------------------------------

def fig_solver_energy_time(
    summary: pd.DataFrame,
    canonical_k: float,
    save_pdf: bool,
) -> None:
    """
    Two-panel bar chart: solver energy (left) and solve time in seconds (right).
    Log scale on the time axis highlights the order-of-magnitude differences.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, (ax_e, ax_t) = plt.subplots(1, 2, figsize=FIGSIZE_TWOROW)

    xs     = np.arange(len(SOLVER_NAMES))
    labels = [SOLVER_LABELS[m] for m in SOLVER_NAMES]
    width  = 0.55

    # ── Left: energy ─────────────────────────────────────────────────────────
    energies = []
    energy_errs = []
    for method in SOLVER_NAMES:
        row = summary[(summary["method"] == method) & (summary["k_ratio"] == canonical_k)]
        if row.empty:
            energies.append(float("nan"))
            energy_errs.append(0.0)
        else:
            energies.append(float(row["energy_mean"].iloc[0]))
            energy_errs.append(float(row["energy_std"].iloc[0]))

    bar_colors = [SOLVER_COLORS[m] for m in SOLVER_NAMES]
    ax_e.bar(xs, energies, yerr=energy_errs, width=width,
             color=bar_colors, alpha=0.78,
             capsize=5, error_kw={"elinewidth": 1.5, "ecolor": "#333333"},
             zorder=3)
    ax_e.set_xticks(xs)
    ax_e.set_xticklabels(labels, fontsize=8, rotation=12, ha="right")
    ax_e.set_ylabel("Mean QUBO energy per class")
    ax_e.set_title("Solver energy\n(lower = better solution)")

    for xi, (e, err) in enumerate(zip(energies, energy_errs)):
        if not np.isnan(e):
            offset = -err - abs(e) * 0.04
            ax_e.text(xi, e + offset, f"{e:.0f}",
                      ha="center", va="top", fontsize=8)

    # ── Right: solve time (log scale) ─────────────────────────────────────────
    times = []
    time_errs = []
    for method in SOLVER_NAMES:
        row = summary[(summary["method"] == method) & (summary["k_ratio"] == canonical_k)]
        if row.empty or np.isnan(row["solve_time_mean"].iloc[0]):
            times.append(float("nan"))
            time_errs.append(0.0)
        else:
            times.append(float(row["solve_time_mean"].iloc[0]))
            time_errs.append(0.0)

    ax_t.bar(xs, times, width=width,
             color=bar_colors, alpha=0.78, zorder=3)
    ax_t.set_yscale("log")
    ax_t.set_xticks(xs)
    ax_t.set_xticklabels(labels, fontsize=8, rotation=12, ha="right")
    ax_t.set_ylabel("Solve time — all classes (s, log scale)")
    ax_t.set_title("Solve time\n(10 classes, mean over seeds)")

    for xi, t in enumerate(times):
        if not np.isnan(t):
            ax_t.text(xi, t * 1.3, f"{t:.1f}s",
                      ha="center", va="bottom", fontsize=8)

    ax_t.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax_t.yaxis.set_minor_formatter(mticker.NullFormatter())

    plt.tight_layout()
    _save(fig, "fig_solver_energy_time", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 3 — Energy vs accuracy scatter (per seed)
# ------------------------------------------------------------------

def fig_solver_energy_vs_accuracy(
    detail_df: pd.DataFrame,
    canonical_k: float,
    save_pdf: bool,
) -> None:
    """
    Scatter plot: mean QUBO energy (x) vs accuracy (y), one point per seed.
    Each solver gets a distinct color and marker.
    A negative correlation would suggest that lower energy → better accuracy.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)

    for method in SOLVER_NAMES:
        sub = detail_df[
            (detail_df["method"] == method) & (detail_df["k_ratio"] == canonical_k)
        ]
        if sub.empty:
            continue
        ax.scatter(
            sub["solver_energy_mean"],
            sub["accuracy"],
            color=SOLVER_COLORS[method],
            marker=SOLVER_MARKERS[method],
            s=60,
            zorder=3,
            label=SOLVER_LABELS[method],
            alpha=0.85,
        )
        # Annotate with seed number
        for _, row in sub.iterrows():
            ax.annotate(
                str(int(row["seed"])),
                xy=(row["solver_energy_mean"], row["accuracy"]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
                color=SOLVER_COLORS[method],
                alpha=0.7,
            )

    ax.set_xlabel("Mean QUBO energy per class (lower = better solution)")
    ax.set_ylabel("Accuracy")
    ax.set_title(
        rf"Solver energy vs accuracy  ($\kappa={canonical_k}$, annotated by seed)"
    )
    ax.legend(framealpha=0.9, fontsize=8)
    plt.tight_layout()
    _save(fig, "fig_solver_energy_vs_accuracy", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    print("Loading exp07 results...")
    detail_df   = load_exp07_detail()
    summary     = compute_solver_summary(detail_df)

    n_seeds  = detail_df[detail_df["method"] == "baseline"]["seed"].nunique()
    k_ratios = sorted(detail_df["k_ratio"].dropna().unique().tolist())
    solvers  = sorted(s for s in detail_df["method"].unique() if s != "baseline")
    print(f"  n_seeds={n_seeds}  k_ratios={k_ratios}  solvers={solvers}\n")

    save_pdf    = not args.no_pdf
    canonical_k = args.canonical_k

    print("Figure 1: accuracy bar chart")
    fig_solver_accuracy(summary, canonical_k, save_pdf)

    print("Figure 2: energy and solve time (two-panel)")
    fig_solver_energy_time(summary, canonical_k, save_pdf)

    print("Figure 3: energy vs accuracy scatter")
    fig_solver_energy_vs_accuracy(detail_df, canonical_k, save_pdf)

    print("\nDone.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate solver comparison figures (exp07)"
    )
    p.add_argument("--no-pdf", action="store_true")
    p.add_argument("--canonical-k", type=float, default=0.8)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
