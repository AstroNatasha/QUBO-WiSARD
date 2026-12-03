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


# ------------------------------------------------------------------
# Ablation study (exp06) — visual style
# ------------------------------------------------------------------

ABLATION_METHODS = [
    "baseline",
    "random",
    "utility_only",
    "utility_cardinality",
    "full_qubo",
]

# Ablation chain: each tuple (from, to, short_label)
ABLATION_CHAIN_TRANSITIONS = [
    ("baseline",            "random",               "Sparsity cost"),
    ("random",              "utility_only",         "Utility\nselection"),
    ("utility_only",        "utility_cardinality",  "Cardinality\nconstraint"),
    ("utility_cardinality", "full_qubo",            "Redundancy\npenalization"),
]

ABLATION_COLORS: dict = {
    "baseline":            "#444444",   # dark grey
    "random":              "#d62728",   # red
    "utility_only":        "#ff7f0e",   # orange
    "utility_cardinality": "#2ca02c",   # green
    "full_qubo":           "#1f77b4",   # blue
}

ABLATION_MARKERS: dict = {
    "baseline":            "D",
    "random":              "s",
    "utility_only":        "^",
    "utility_cardinality": "v",
    "full_qubo":           "o",
}

ABLATION_LABELS: dict = {
    "baseline":            "WiSARD Baseline",
    "random":              "Random",
    "utility_only":        "Utility Only",
    "utility_cardinality": "Utility + Cardinality",
    "full_qubo":           "Full QUBO",
}

ABLATION_LINESTYLES: dict = {
    "baseline":            "--",
    "random":              "-",
    "utility_only":        "-",
    "utility_cardinality": "-",
    "full_qubo":           "-",
}


# ------------------------------------------------------------------
# Ablation study (exp06) — data loading
# ------------------------------------------------------------------

def load_exp06_detail() -> pd.DataFrame:
    """Load the most recent exp06 ablation results (checkpoint or timestamped)."""
    ckpt = _ROOT / "results" / "csv" / "exp06_checkpoint.csv"
    if ckpt.exists():
        return pd.read_csv(ckpt)
    return pd.read_csv(
        find_latest_csv("exp06_ablation_objective_detailed_*.csv"),
        dtype={"k_ratio": float},
    )


# ------------------------------------------------------------------
# Ablation study (exp06) — summary computation
# ------------------------------------------------------------------

_ABLATION_METHOD_ORDER = [
    "random",
    "utility_only",
    "utility_cardinality",
    "full_qubo",
]


def compute_ablation_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate exp06 detail into per-(k_ratio, method) statistics.

    Mirrors compute_summary() from exp05 but covers all 5 methods.
    """
    if df.empty:
        return pd.DataFrame()

    baselines = df[df["method"] == "baseline"].set_index("seed")["accuracy"]
    rows = []

    b = df[df["method"] == "baseline"]
    if not b.empty:
        rows.append({
            "k_ratio":         float("nan"),
            "method":          "baseline",
            "acc_mean":        b["accuracy"].mean(),
            "acc_std":         b["accuracy"].std(),
            "delta_mean":      0.0,
            "delta_std":       0.0,
            "n_rams_mean":     b["n_rams_active"].mean(),
            "reduction_pct":   0.0,
            "energy_mean":     float("nan"),
            "energy_std":      float("nan"),
            "solve_time_mean": float("nan"),
            "inf_time_mean":   b["inference_time_s"].mean(),
        })

    for k_ratio in sorted(df["k_ratio"].dropna().unique()):
        for method in _ABLATION_METHOD_ORDER:
            sub = df[(df["k_ratio"] == k_ratio) & (df["method"] == method)]
            if sub.empty:
                continue
            deltas = sub["accuracy"].values - sub["seed"].map(baselines).values
            rows.append({
                "k_ratio":         k_ratio,
                "method":          method,
                "acc_mean":        sub["accuracy"].mean(),
                "acc_std":         sub["accuracy"].std(),
                "delta_mean":      deltas.mean(),
                "delta_std":       deltas.std(),
                "n_rams_mean":     sub["n_rams_active"].mean(),
                "reduction_pct":   sub["reduction_pct"].mean(),
                "energy_mean":     sub["solver_energy_mean"].mean(),
                "energy_std":      sub["solver_energy_mean"].std(),
                "solve_time_mean": sub["solve_time_s"].mean(),
                "inf_time_mean":   sub["inference_time_s"].mean(),
            })

    return pd.DataFrame(rows)


def compute_ablation_marginal_gains(
    df: pd.DataFrame,
    k_ratio: float = 0.8,
) -> pd.DataFrame:
    """
    Compute per-seed marginal accuracy gains along the ablation chain at a given κ.

    Chain:
      baseline → random                   (sparsity cost)
      random → utility_only               (utility selection)
      utility_only → utility_cardinality  (cardinality constraint)
      utility_cardinality → full_qubo     (redundancy penalization)

    Returns DataFrame with columns:
      transition, from_method, to_method, delta_mean, delta_std, n_seeds
    """
    transitions = ABLATION_CHAIN_TRANSITIONS

    acc_lookup: dict[str, pd.Series] = {}
    for method in ["baseline"]:
        sub = df[df["method"] == method]
        if not sub.empty:
            acc_lookup[method] = sub.set_index("seed")["accuracy"]
    for method in ["random", "utility_only", "utility_cardinality", "full_qubo"]:
        sub = df[(df["method"] == method) & (df["k_ratio"] == k_ratio)]
        if not sub.empty:
            acc_lookup[method] = sub.set_index("seed")["accuracy"]

    rows = []
    for prev_m, next_m, label in transitions:
        if prev_m not in acc_lookup or next_m not in acc_lookup:
            continue
        prev_acc = acc_lookup[prev_m]
        next_acc = acc_lookup[next_m]
        shared   = prev_acc.index.intersection(next_acc.index)
        deltas   = next_acc[shared].values - prev_acc[shared].values
        rows.append({
            "transition":   label,
            "from_method":  prev_m,
            "to_method":    next_m,
            "delta_mean":   float(deltas.mean()),
            "delta_std":    float(deltas.std()),
            "n_seeds":      len(deltas),
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Solver comparison (exp07) — visual style
# ------------------------------------------------------------------

SOLVER_NAMES = ["neal_sa", "openjij_sa", "openjij_sqa"]

SOLVER_COLORS: dict = {
    "baseline":    "#444444",
    "neal_sa":     "#1f77b4",   # blue  — dwave-neal (reference)
    "openjij_sa":  "#2ca02c",   # green — OpenJij SA
    "openjij_sqa": "#9467bd",   # purple — OpenJij SQA (quantum-inspired)
}

SOLVER_MARKERS: dict = {
    "baseline":    "D",
    "neal_sa":     "o",
    "openjij_sa":  "s",
    "openjij_sqa": "^",
}

SOLVER_LABELS: dict = {
    "baseline":    "WiSARD Baseline",
    "neal_sa":     "dwave-neal SA",
    "openjij_sa":  "OpenJij SA",
    "openjij_sqa": "OpenJij SQA",
}

SOLVER_DESCRIPTIONS: dict = {
    "neal_sa":     "dwave-neal SimulatedAnnealingSampler (reference backend)",
    "openjij_sa":  "OpenJij SASampler — classical SA, C++ implementation",
    "openjij_sqa": "OpenJij SQASampler — Simulated Quantum Annealing "
                   "(path-integral MC, transverse-field Ising model, Suzuki-Trotter)",
}


# ------------------------------------------------------------------
# Solver comparison (exp07) — data loading
# ------------------------------------------------------------------

def load_exp07_detail() -> pd.DataFrame:
    """Load the most recent exp07 solver comparison results."""
    ckpt = _ROOT / "results" / "csv" / "exp07_checkpoint.csv"
    if ckpt.exists():
        return pd.read_csv(ckpt)
    return pd.read_csv(
        find_latest_csv("exp07_solver_comparison_detailed_*.csv"),
        dtype={"k_ratio": float},
    )


# ------------------------------------------------------------------
# Solver comparison (exp07) — summary computation
# ------------------------------------------------------------------

def compute_solver_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate exp07 detail into per-(k_ratio, solver) statistics."""
    if df.empty:
        return pd.DataFrame()

    baselines = df[df["method"] == "baseline"].set_index("seed")["accuracy"]
    rows = []

    b = df[df["method"] == "baseline"]
    if not b.empty:
        rows.append({
            "k_ratio":         float("nan"),
            "method":          "baseline",
            "acc_mean":        b["accuracy"].mean(),
            "acc_std":         b["accuracy"].std(),
            "delta_mean":      0.0,
            "delta_std":       0.0,
            "n_rams_mean":     b["n_rams_active"].mean(),
            "reduction_pct":   0.0,
            "energy_mean":     float("nan"),
            "energy_std":      float("nan"),
            "solve_time_mean": float("nan"),
            "inf_time_mean":   b["inference_time_s"].mean(),
        })

    for k_ratio in sorted(df["k_ratio"].dropna().unique()):
        for method in SOLVER_NAMES:
            sub = df[(df["k_ratio"] == k_ratio) & (df["method"] == method)]
            if sub.empty:
                continue
            deltas = sub["accuracy"].values - sub["seed"].map(baselines).values
            rows.append({
                "k_ratio":         k_ratio,
                "method":          method,
                "acc_mean":        sub["accuracy"].mean(),
                "acc_std":         sub["accuracy"].std(),
                "delta_mean":      deltas.mean(),
                "delta_std":       deltas.std(),
                "n_rams_mean":     sub["n_rams_active"].mean(),
                "reduction_pct":   sub["reduction_pct"].mean(),
                "energy_mean":     sub["solver_energy_mean"].mean(),
                "energy_std":      sub["solver_energy_mean"].std(),
                "solve_time_mean": sub["solve_time_s"].mean(),
                "inf_time_mean":   sub["inference_time_s"].mean(),
            })

    return pd.DataFrame(rows)
