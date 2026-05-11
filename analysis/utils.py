"""
Shared utilities for analysis scripts.

Provides: CSV discovery, summary computation from detailed results, and
the visual style constants used across all figures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent.parent

# ------------------------------------------------------------------
# File discovery
# ------------------------------------------------------------------

def find_latest_csv(glob_pattern: str, search_dir: Path = _ROOT / "results" / "csv") -> Path:
    """
    Return the most-recently-modified CSV matching glob_pattern.

    Raises FileNotFoundError if no match is found.
    """
    matches = sorted(search_dir.glob(glob_pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(
            f"No CSV matching '{glob_pattern}' found in {search_dir}.\n"
            "Run experiments/exp05_emnist_k_sweep.py first."
        )
    return matches[0]


def load_exp05_detail() -> pd.DataFrame:
    """Load the most recent exp05 detailed CSV (one row per seed × k_ratio × method)."""
    # Prefer checkpoint (always current); fall back to timestamped detailed file
    ckpt = _ROOT / "results" / "csv" / "exp05_checkpoint.csv"
    if ckpt.exists():
        return pd.read_csv(ckpt)
    return pd.read_csv(find_latest_csv("exp05_emnist_k_sweep_detailed_*.csv"))


def load_exp05_summary() -> pd.DataFrame:
    """
    Compute the summary table from the detailed data.

    delta = accuracy - baseline_accuracy for the same seed.
    QUBO-minus-Random delta is also computed here for Figure 3.
    """
    df = load_exp05_detail()
    return compute_summary(df)


# ------------------------------------------------------------------
# Summary computation
# ------------------------------------------------------------------

def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate detailed results into per-(k_ratio, method) statistics."""
    baselines = df[df["method"] == "baseline"].set_index("seed")["accuracy"]

    rows = []

    # Baseline
    b = df[df["method"] == "baseline"]
    if not b.empty:
        rows.append({
            "k_ratio":          float("nan"),
            "method":           "baseline",
            "acc_mean":         b["accuracy"].mean(),
            "acc_std":          b["accuracy"].std(),
            "delta_mean":       0.0,
            "delta_std":        0.0,
            "n_rams_mean":      b["n_rams_active"].mean(),
            "reduction_pct":    0.0,
            "solve_time_mean":  float("nan"),
            "inf_time_mean":    b["inference_time_s"].mean(),
        })

    for k_ratio in sorted(df["k_ratio"].dropna().unique()):
        for method in ("qubo", "random"):
            sub = df[(df["k_ratio"] == k_ratio) & (df["method"] == method)]
            if sub.empty:
                continue
            deltas = sub["accuracy"].values - sub["seed"].map(baselines).values
            rows.append({
                "k_ratio":          k_ratio,
                "method":           method,
                "acc_mean":         sub["accuracy"].mean(),
                "acc_std":          sub["accuracy"].std(),
                "delta_mean":       deltas.mean(),
                "delta_std":        deltas.std(),
                "n_rams_mean":      sub["n_rams_active"].mean(),
                "reduction_pct":    sub["reduction_pct"].mean(),
                "solve_time_mean":  sub["solve_time_s"].mean() if "solve_time_s" in sub else float("nan"),
                "inf_time_mean":    sub["inference_time_s"].mean(),
            })

    return pd.DataFrame(rows)


def compute_qubo_minus_random(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-seed (acc_qubo - acc_random) for each k_ratio.

    Returns a DataFrame with columns: k_ratio, delta_mean, delta_std.
    This captures the variance of the advantage, not of individual accuracies.
    """
    qubo = (
        df[df["method"] == "qubo"]
        .set_index(["seed", "k_ratio"])["accuracy"]
        .rename("acc_qubo")
    )
    rand = (
        df[df["method"] == "random"]
        .set_index(["seed", "k_ratio"])["accuracy"]
        .rename("acc_rand")
    )
    merged = pd.concat([qubo, rand], axis=1).reset_index()
    merged["delta"] = merged["acc_qubo"] - merged["acc_rand"]
    return (
        merged.groupby("k_ratio")["delta"]
        .agg(delta_mean="mean", delta_std="std")
        .reset_index()
        .sort_values("k_ratio")
    )


# ------------------------------------------------------------------
# Visual style
# ------------------------------------------------------------------

COLORS = {
    "baseline": "#444444",
    "qubo":     "#1f77b4",   # blue
    "random":   "#d62728",   # red
}

MARKERS = {
    "baseline": "D",
    "qubo":     "o",
    "random":   "s",
}

LABELS = {
    "baseline": "WiSARD Baseline",
    "qubo":     "QUBO-WiSARD",
    "random":   "Random",
}

LINESTYLES = {
    "baseline": "--",
    "qubo":     "-",
    "random":   "-",
}

# Publication-quality rcParams (single-column, IEEE / Springer style)
MPL_STYLE: dict = {
    "font.size":        10,
    "axes.titlesize":   10,
    "axes.labelsize":   10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.linestyle":   "--",
    "axes.spines.top":  False,
    "axes.spines.right": False,
}

FIGSIZE_SINGLE = (4.0, 3.0)    # single-column
FIGSIZE_WIDE   = (5.5, 3.0)    # slightly wider for legend

# Output paths
FIGURES_DIR = _ROOT / "figures"
TABLES_DIR  = _ROOT / "results" / "tables"
