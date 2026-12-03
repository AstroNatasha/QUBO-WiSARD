#!/usr/bin/env python3
"""
Generate publication-quality QUBO interaction graph for WiSARD RAM selection.

Produces:
    paper/figures/fig_qubo_interaction_graph.{png,pdf}

The figure shows:
  - Nodes: WiSARD RAM units, coloured by average discriminative utility
  - Edges: top-N% redundancy couplings (R_ij), thickness ∝ coupling strength
  - Highlighted: QUBO-selected RAMs (larger, black border)
  - Layout: force-directed (Fruchterman-Reingold) with R as spring strength,
            so redundant RAM clusters emerge naturally

Usage
-----
    python analysis/generate_qubo_graph.py
    python analysis/generate_qubo_graph.py --threshold 4.0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import networkx as nx

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from qubo_wizard.qubo import build_qubo_matrix
from qubo_wizard.solver import SimulatedAnnealingSolver

_ISING_NPZ  = _ROOT / "results" / "ising" / "ising_analysis.npz"
_FIGURES    = _ROOT / "paper" / "figures"
_OUT_STEM   = "fig_qubo_interaction_graph"


# ------------------------------------------------------------------
# Style
# ------------------------------------------------------------------

_STYLE = {
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size":        10,
    "axes.titlesize":   13,
    "axes.labelsize":   10,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  9,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "text.color":       "#1a1a1a",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.spines.left": False,
    "axes.spines.bottom":False,
}


# ------------------------------------------------------------------
# Solve QUBO for all classes → majority-vote selected RAMs
# ------------------------------------------------------------------

def get_selected_nodes(
    U: np.ndarray,
    R: np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    k: int,
    n_classes: int,
    num_reads: int = 300,
    num_sweeps: int = 1000,
) -> np.ndarray:
    """
    Solve QUBO for each class and return majority-vote selected RAMs.

    Returns
    -------
    selected : ndarray [n_rams] bool
        True if RAM was selected in ≥ majority of classes.
    """
    n_rams = U.shape[1]
    votes  = np.zeros(n_rams, dtype=int)
    solver = SimulatedAnnealingSolver(num_reads=num_reads, num_sweeps=num_sweeps)

    print(f"  Solving QUBO for {n_classes} classes "
          f"(num_reads={num_reads}, num_sweeps={num_sweeps})…")

    for c in range(n_classes):
        Q   = build_qubo_matrix(U[c], R, alpha=alpha, beta=beta, lam=lam, k=k)
        res = solver.solve(Q, num_vars=n_rams, seed=42 + c)
        votes += res.weights

    # Majority: selected if chosen in more than half of classes
    selected = votes >= (n_classes // 2 + 1)
    n_sel = int(selected.sum())
    print(f"  Majority-selected: {n_sel}/{n_rams} RAMs  "
          f"(target k={k}, votes range [{votes.min()}–{votes.max()}])")
    return selected


# ------------------------------------------------------------------
# Build sparse graph for force-directed layout
# ------------------------------------------------------------------

def build_graph(
    R: np.ndarray,
    threshold_pct: float,
) -> tuple[nx.Graph, list, list, float]:
    """
    Build NetworkX graph from top-N% of R couplings.

    Returns
    -------
    G, edges, edge_weights, threshold_value
    """
    n = R.shape[0]
    rows, cols = np.triu_indices(n, k=1)
    r_vals = R[rows, cols]
    threshold = np.percentile(r_vals, 100.0 - threshold_pct)

    G = nx.Graph()
    G.add_nodes_from(range(n))

    edges, edge_weights = [], []
    for i, j, w in zip(rows, cols, r_vals):
        if w >= threshold:
            G.add_edge(int(i), int(j), weight=float(w))
            edges.append((int(i), int(j)))
            edge_weights.append(float(w))

    print(f"  Edges shown: {len(edges)} "
          f"(top {threshold_pct:.1f}%,  R ≥ {threshold:.4f})")
    return G, edges, edge_weights, threshold


# ------------------------------------------------------------------
# Force-directed layout
# ------------------------------------------------------------------

def compute_layout(
    R: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """
    Force-directed layout using the FULL R matrix as spring weights.

    Using the full R matrix (not just top-k edges) ensures every node
    is pulled toward its most correlated partners, producing meaningful
    spatial clustering of redundant RAM groups.

    Returns pos array [n_nodes, 2] normalised to [0.05, 0.92]².
    """
    n = R.shape[0]
    print("  Computing Fruchterman-Reingold layout (full R matrix)… ",
          end="", flush=True)
    t0 = time.perf_counter()

    # Build FULL weighted graph for layout physics
    G_full = nx.Graph()
    G_full.add_nodes_from(range(n))
    rows, cols = np.triu_indices(n, k=1)
    for i, j in zip(rows.tolist(), cols.tolist()):
        w = float(R[i, j])
        if w > 0.01:                      # skip near-zero to keep it sparse
            G_full.add_edge(i, j, weight=w)

    pos_dict = nx.spring_layout(
        G_full,
        k=2.2 / np.sqrt(n),              # preferred node separation
        weight="weight",
        iterations=500,
        seed=seed,
    )

    pos = np.array([pos_dict[i] for i in range(n)])

    # Normalise to [0.05, 0.92]²  (leave right margin for colorbar)
    pos -= pos.min(axis=0)
    scale = pos.max(axis=0)
    scale[scale < 1e-9] = 1.0
    pos /= scale
    pos = pos * 0.87 + 0.05

    print(f"done ({time.perf_counter() - t0:.1f}s)")
    return pos


# ------------------------------------------------------------------
# Main figure
# ------------------------------------------------------------------

def make_figure(
    pos: np.ndarray,
    edges: list,
    edge_weights: list,
    avg_utility: np.ndarray,
    selected: np.ndarray,
    n_rams: int,
    k: int,
    k_ratio: float,
    threshold_pct: float,
    threshold: float,
    n_classes: int,
) -> plt.Figure:
    """Build the publication-quality interaction graph figure."""

    plt.rcParams.update(_STYLE)
    fig, ax = plt.subplots(figsize=(8.0, 7.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # ── Utility colour map ───────────────────────────────────────────
    u_norm = (avg_utility - avg_utility.min()) / (avg_utility.max() - avg_utility.min() + 1e-9)
    node_cmap  = plt.cm.viridis

    # ── Edge rendering ───────────────────────────────────────────────
    ew  = np.array(edge_weights)
    e_lo, e_hi = ew.min(), ew.max()
    e_n  = (ew - e_lo) / (e_hi - e_lo + 1e-9)

    edge_cmap   = plt.cm.Greys
    e_vmin, e_vmax = 0.30, 0.75   # grey scale window

    for (i, j), w, en in zip(edges, ew, e_n):
        lw    = 0.4 + 2.2 * en
        alpha = 0.12 + 0.55 * en
        color = edge_cmap(e_vmin + (e_vmax - e_vmin) * en)
        ax.plot(
            [pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
            color=color, alpha=alpha, linewidth=lw, zorder=1,
            solid_capstyle="round",
        )

    # ── Non-selected nodes ───────────────────────────────────────────
    ns_idx  = np.where(~selected)[0]
    sel_idx = np.where(selected)[0]

    sc_ns = ax.scatter(
        pos[ns_idx, 0], pos[ns_idx, 1],
        c=u_norm[ns_idx],
        cmap=node_cmap, vmin=0, vmax=1,
        s=55,
        alpha=0.55,
        linewidths=0.6,
        edgecolors="#bbbbbb",
        zorder=3,
    )

    # ── Selected nodes (larger, black border) ────────────────────────
    sc_sel = ax.scatter(
        pos[sel_idx, 0], pos[sel_idx, 1],
        c=u_norm[sel_idx],
        cmap=node_cmap, vmin=0, vmax=1,
        s=240,
        alpha=0.95,
        linewidths=1.8,
        edgecolors="#111111",
        zorder=4,
    )

    # Thin halo on selected nodes (subtle glow)
    ax.scatter(
        pos[sel_idx, 0], pos[sel_idx, 1],
        c=u_norm[sel_idx],
        cmap=node_cmap, vmin=0, vmax=1,
        s=340,
        alpha=0.18,
        linewidths=0,
        zorder=2,
    )

    # ── Colourbar ────────────────────────────────────────────────────
    sm = mpl.cm.ScalarMappable(
        cmap=node_cmap,
        norm=mpl.colors.Normalize(vmin=0, vmax=1),
    )
    sm.set_array([])
    cbar = fig.colorbar(
        sm, ax=ax,
        orientation="vertical",
        fraction=0.030, pad=0.02, shrink=0.72,
        aspect=28,
    )
    cbar.set_label("Average discriminative utility", fontsize=10)
    cbar.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cbar.set_ticklabels(["0.0\n(low)", "0.25", "0.50", "0.75", "1.0\n(high)"])
    cbar.ax.tick_params(labelsize=8)

    # ── Legend ───────────────────────────────────────────────────────
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_elements = [
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="#999999", markeredgecolor="#bbbbbb",
            markeredgewidth=0.6, markersize=7,
            label=f"Non-selected RAM  ($n_{{\\mathrm{{excl}}}} = {len(ns_idx)}$)",
        ),
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="#3b528b", markeredgecolor="#111111",
            markeredgewidth=1.8, markersize=11,
            label=f"QUBO-selected RAM  ($k = {len(sel_idx)}$)",
        ),
        Line2D(
            [0], [0], color="#888888", linewidth=1.8, alpha=0.65,
            label=f"Redundancy coupling  (top {threshold_pct:.0f}%,  "
                  f"$R_{{ij}} \\geq {threshold:.2f}$)",
        ),
    ]

    leg = ax.legend(
        handles=legend_elements,
        loc="lower left",
        fontsize=9,
        framealpha=0.95,
        edgecolor="#dddddd",
        fancybox=False,
        borderpad=0.8,
        handlelength=1.8,
        labelspacing=0.5,
    )
    leg.get_frame().set_linewidth(0.8)

    # ── Annotation box (stats) ───────────────────────────────────────
    stats_text = (
        f"$n = {n_rams}$ RAM nodes\n"
        f"{len(edges)} couplings shown\n"
        f"$\\kappa = {k_ratio}$  ($k={k}$)"
    )
    ax.text(
        0.985, 0.985, stats_text,
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=9, color="#333333",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="#cccccc",
            alpha=0.92,
            linewidth=0.8,
        ),
    )

    # ── Titles ───────────────────────────────────────────────────────
    fig.suptitle(
        "QUBO Interaction Graph for WiSARD RAM Selection",
        fontsize=14,
        fontweight="bold",
        y=0.995,
        color="#1a1a1a",
    )
    ax.set_title(
        "Nodes represent RAM units and edges encode redundancy couplings",
        fontsize=10,
        style="italic",
        color="#555555",
        pad=6,
    )

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([])
    ax.set_yticks([])
    # Don't force equal aspect — let the layout use full area
    ax.set_aspect("auto")

    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout(rect=[0, 0, 0.92, 0.975])
    return fig


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    if not _ISING_NPZ.exists():
        print(f"ERROR: {_ISING_NPZ} not found.")
        print("Run:  python analysis/qubo_to_ising.py  first.")
        sys.exit(1)

    print("Loading Ising analysis data…")
    data    = np.load(_ISING_NPZ)
    U       = data["U"]
    R       = data["R"]
    alpha   = float(data["alpha"])
    beta    = float(data["beta"])
    lam     = float(data["lam"])
    k       = int(data["k"])
    k_ratio = float(data["k_ratio"])
    n_rams  = int(data["n_rams"])
    n_cls   = int(data["n_classes"])

    print(f"  n_rams={n_rams}  k={k}  κ={k_ratio}  α={alpha}  β={beta}  λ={lam}")

    # Average utility across classes
    avg_utility = U.mean(axis=0)

    # QUBO-selected nodes
    selected = get_selected_nodes(
        U, R, alpha, beta, lam, k, n_cls,
        num_reads=args.num_reads,
        num_sweeps=args.num_sweeps,
    )

    # Build graph
    G, edges, edge_weights, threshold = build_graph(R, args.threshold)

    # Force-directed layout (uses full R matrix for physics)
    pos = compute_layout(R, seed=args.seed)

    # Draw figure
    print("  Rendering figure…")
    fig = make_figure(
        pos, edges, edge_weights, avg_utility, selected,
        n_rams=n_rams, k=k, k_ratio=k_ratio,
        threshold_pct=args.threshold,
        threshold=threshold,
        n_classes=n_cls,
    )

    # Save
    _FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = _FIGURES / f"{_OUT_STEM}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
        print(f"  Saved: {out.relative_to(_ROOT)}")

    plt.close(fig)
    print("Done.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate QUBO interaction graph figure"
    )
    p.add_argument("--threshold",   type=float, default=4.0,
                   help="Top-N%% couplings to display (default: 4.0)")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--num-reads",   type=int,   default=300,
                   dest="num_reads")
    p.add_argument("--num-sweeps",  type=int,   default=1000,
                   dest="num_sweeps")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
