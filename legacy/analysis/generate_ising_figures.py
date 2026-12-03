#!/usr/bin/env python3
"""
Generate publication-ready figures for the QUBO → Ising conversion analysis.

Requires: results/ising/ising_analysis.npz
Run  python analysis/qubo_to_ising.py  first to generate this file.

Figures produced
----------------
fig_ising_coupling_heatmap.{pdf,png}
    Heatmap of the full J matrix (78×78).
    J is class-independent: the Ising coupling graph is shared by all 10 classes.
    Left panel: full J; right panel: redundancy-driven deviation J − J_card
    where J_card = −λ/2 (the uniform cardinality-only coupling baseline).

fig_ising_distributions.{pdf,png}
    Two-panel histogram figure.
    Left:  distribution of J_ij values across all RAM pairs.
           Vertical dashed line marks −λ/2 (cardinality-only baseline).
    Right: distribution of h_i values aggregated over all classes.
           Shows the spread of local fields driven by utility diversity.

fig_ising_graph.{pdf,png}
    Circular Ising graph (Kamada-Kawai approximate layout via circular).
    Nodes = RAMs, coloured by mean |h_i| across classes.
    Edges drawn only for the top 10% strongest |J_ij| above the cardinality
    baseline, revealing the redundancy-driven coupling structure.

fig_ising_scatter.{pdf,png}
    Two-panel structural scatter.
    Left:  J_ij vs R_ij for all RAM pairs — confirms J = −β/4·R − λ/2.
    Right: h_i vs U_i for one representative class — confirms h ≈ α/2·U + C.

Usage
-----
python analysis/generate_ising_figures.py
python analysis/generate_ising_figures.py --class-idx 0 --no-pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "analysis"))

from utils import FIGURES_DIR, MPL_STYLE

_ISING_NPZ = _ROOT / "results" / "ising" / "ising_analysis.npz"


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
# Figure 1 — J coupling heatmap (full + deviation)
# ------------------------------------------------------------------

def fig_ising_coupling_heatmap(
    J: np.ndarray,
    lam: float,
    save_pdf: bool,
) -> None:
    """
    Side-by-side heatmaps of J (full) and J − J_card (redundancy deviation).
    J is class-independent: one figure covers all classes.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))

    n = J.shape[0]
    J_card = -lam / 2.0   # uniform cardinality-only coupling
    J_dev  = J - J_card   # redundancy-driven deviation (zero on diagonal)

    # Left: full J
    ax = axes[0]
    vabs = max(abs(J[np.triu_indices(n, k=1)].min()),
               abs(J[np.triu_indices(n, k=1)].max()))
    im = ax.imshow(J, cmap="coolwarm_r", vmin=-vabs, vmax=vabs, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$J_{ij}$")
    ax.set_title(r"Full coupling matrix $J_{ij}$" + "\n(class-independent)")
    ax.set_xlabel("RAM index $j$")
    ax.set_ylabel("RAM index $i$")

    # Right: deviation from cardinality baseline
    ax = axes[1]
    vd = max(abs(J_dev[np.triu_indices(n, k=1)].min()),
             abs(J_dev[np.triu_indices(n, k=1)].max()))
    vd = max(vd, 1e-6)
    im2 = ax.imshow(J_dev, cmap="RdBu", vmin=-vd, vmax=vd, aspect="auto")
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04,
                 label=r"$J_{ij} - J_\mathrm{card}$")
    ax.set_title(
        rf"Redundancy deviation  $J_{{ij}} - (-\lambda/2)$"
        + "\n" + rf"(reveals $R$-structure;  $-\lambda/2 = {J_card:.3f}$)"
    )
    ax.set_xlabel("RAM index $j$")
    ax.set_ylabel("RAM index $i$")

    plt.tight_layout()
    _save(fig, "fig_ising_coupling_heatmap", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 2 — J and h distributions
# ------------------------------------------------------------------

def fig_ising_distributions(
    J: np.ndarray,
    h_all: np.ndarray,
    lam: float,
    alpha: float,
    save_pdf: bool,
) -> None:
    """
    Two-panel: distribution of J_ij values (left) and h_i values (right).
    """
    plt.rcParams.update(MPL_STYLE)
    fig, (ax_j, ax_h) = plt.subplots(1, 2, figsize=(7.5, 3.2))

    n     = J.shape[0]
    Ji    = J[np.triu_indices(n, k=1)]
    J_card = -lam / 2.0

    # ── Left: J_ij histogram ─────────────────────────────────────────────────
    ax_j.hist(Ji, bins=40, color="#1f77b4", alpha=0.75, edgecolor="none",
              density=True, label=r"$J_{ij}$ values")
    ax_j.axvline(J_card, color="#d62728", linestyle="--", linewidth=1.5,
                 label=rf"$-\lambda/2 = {J_card:.3f}$ (cardinality only)")
    ax_j.set_xlabel(r"$J_{ij}$")
    ax_j.set_ylabel("Density")
    ax_j.set_title(r"Distribution of Ising couplings $J_{ij}$")
    ax_j.legend(fontsize=8)

    # Annotate: range of redundancy contribution
    j_min = Ji.min()
    ax_j.annotate(
        f"redundancy range\n[{j_min - J_card:.4f}, 0]",
        xy=(j_min, ax_j.get_ylim()[1] * 0.5),
        xytext=(j_min + 0.001, ax_j.get_ylim()[1] * 0.65),
        fontsize=7.5,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
        color="#444444",
    )

    # ── Right: h_i histogram ─────────────────────────────────────────────────
    h_flat = h_all.ravel()
    ax_h.hist(h_flat, bins=40, color="#2ca02c", alpha=0.75, edgecolor="none",
              density=True, label=r"$h_i$ values (all classes)")

    # Mark the bias offset λ(2k−n)/2 and the utility contribution range
    n_vars = h_all.shape[1]
    k = round(0.8 * n_vars)
    bias = lam * (2 * k - n_vars) / 2.0
    ax_h.axvline(bias, color="#d62728", linestyle="--", linewidth=1.5,
                 label=rf"$\lambda(2k-n)/2 = {bias:.1f}$\n(cardinality bias)")
    ax_h.set_xlabel(r"$h_i$")
    ax_h.set_ylabel("Density")
    ax_h.set_title(r"Distribution of local fields $h_i$")
    ax_h.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "fig_ising_distributions", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 3 — Ising graph (circular, top redundancy couplings)
# ------------------------------------------------------------------

def fig_ising_graph(
    J: np.ndarray,
    h_all: np.ndarray,
    lam: float,
    percentile: float = 90.0,
    save_pdf: bool = True,
) -> None:
    """
    Circular Ising graph showing only edges with |J_ij| above the
    `percentile`-th percentile of all |J_ij| − |J_card| values.
    Nodes coloured by mean |h_i| across classes.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    n      = J.shape[0]
    J_card = -lam / 2.0
    J_dev  = J - J_card   # redundancy deviation

    # Node positions: circular layout
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos    = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    # Node colour: mean |h_i| across classes
    node_val  = np.abs(h_all).mean(axis=0)
    node_norm = (node_val - node_val.min()) / (node_val.ptp() + 1e-9)
    cmap_node = plt.cm.viridis

    # Edge filter: redundancy deviation above threshold
    Ji_dev = J_dev[np.triu_indices(n, k=1)]
    thresh = np.percentile(np.abs(Ji_dev), percentile)
    rows, cols = np.triu_indices(n, k=1)

    edge_mask = np.abs(Ji_dev) >= thresh
    e_rows = rows[edge_mask]
    e_cols = cols[edge_mask]
    e_vals = J_dev[e_rows, e_cols]

    # Normalise edge width & alpha by |deviation|
    e_abs  = np.abs(e_vals)
    if e_abs.max() > e_abs.min():
        e_norm = (e_abs - e_abs.min()) / (e_abs.max() - e_abs.min())
    else:
        e_norm = np.ones_like(e_abs)

    # Draw edges
    edge_cmap = plt.cm.Blues
    for ei, (i, j) in enumerate(zip(e_rows, e_cols)):
        lw    = 0.3 + 1.5 * e_norm[ei]
        alpha = 0.25 + 0.65 * e_norm[ei]
        color = edge_cmap(0.4 + 0.6 * e_norm[ei])
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                lw=lw, alpha=alpha, color=color, zorder=1)

    # Draw nodes
    sc = ax.scatter(
        pos[:, 0], pos[:, 1],
        c=node_norm,
        cmap=cmap_node,
        s=55,
        zorder=3,
        linewidths=0.5,
        edgecolors="#333333",
    )
    plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02,
                 label=r"Mean $|h_i|$ across classes (normalised)")

    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        f"Ising interaction graph  ($n={n}$ RAMs)\n"
        f"Edges: top {100-percentile:.0f}% redundancy-driven couplings  "
        f"({edge_mask.sum()} of {len(Ji_dev)})"
    )

    plt.tight_layout()
    _save(fig, "fig_ising_graph", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 4 — Structural scatter: J vs R and h vs U
# ------------------------------------------------------------------

def fig_ising_scatter(
    J: np.ndarray,
    h_all: np.ndarray,
    R: np.ndarray,
    U: np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    k: int,
    class_idx: int,
    save_pdf: bool,
) -> None:
    """
    Two-panel scatter.
    Left:  J_ij vs R_ij — confirms J = −β/4·R − λ/2.
    Right: h_i vs U_i for class_idx — confirms h ≈ α/2·U + C.
    """
    plt.rcParams.update(MPL_STYLE)
    fig, (ax_jr, ax_hu) = plt.subplots(1, 2, figsize=(7.5, 3.2))

    n    = J.shape[0]
    rows, cols = np.triu_indices(n, k=1)
    Ji   = J[rows, cols]
    Ri   = R[rows, cols]

    # ── Left: J vs R ─────────────────────────────────────────────────────────
    ax_jr.scatter(Ri, Ji, s=3, alpha=0.35, color="#1f77b4",
                  rasterized=True, label="$(R_{ij},\, J_{ij})$ pairs")

    # Theoretical line J = -β/4·R - λ/2
    R_line = np.linspace(Ri.min(), Ri.max(), 100)
    J_line = -(beta / 4.0) * R_line - lam / 2.0
    ax_jr.plot(R_line, J_line, color="#d62728", linewidth=1.5, linestyle="--",
               label=rf"$J = -\beta R/4 - \lambda/2$")

    ax_jr.set_xlabel(r"$R_{ij}$  (inter-RAM redundancy)")
    ax_jr.set_ylabel(r"$J_{ij}$  (Ising coupling)")
    ax_jr.set_title(r"Coupling $J_{ij}$ vs redundancy $R_{ij}$")
    ax_jr.legend(fontsize=8)

    # Annotate the R=0 intercept
    ax_jr.annotate(
        rf"$R_{{ij}}=0 \Rightarrow J = -\lambda/2 = {-lam/2:.3f}$",
        xy=(0, -lam / 2.0),
        xytext=(0.05, -lam / 2.0 - 0.006),
        fontsize=7.5,
        color="#d62728",
    )

    # ── Right: h vs U ────────────────────────────────────────────────────────
    h_c = h_all[class_idx]
    U_c = U[class_idx]

    ax_hu.scatter(U_c, h_c, s=12, alpha=0.7, color="#2ca02c",
                  label=rf"class {class_idx}")

    # Theoretical line h ≈ α/2·U + C  (C is the R-dependent offset)
    U_line = np.linspace(U_c.min(), U_c.max(), 100)
    n_vars = len(U_c)
    R_row  = R.sum(axis=1)
    C_mean = (lam * (2 * k - n_vars) / 2.0 - (beta / 4.0) * R_row).mean()
    h_line = (alpha / 2.0) * U_line + C_mean
    ax_hu.plot(U_line, h_line, color="#d62728", linewidth=1.5, linestyle="--",
               label=rf"$h \approx \alpha U/2 + C$  ($C={C_mean:.1f}$)")

    ax_hu.set_xlabel(r"$U_i^{(c)}$  (discriminative utility)")
    ax_hu.set_ylabel(r"$h_i$  (local field)")
    ax_hu.set_title(rf"Local field $h_i$ vs utility $U_i$  (class {class_idx})")
    ax_hu.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "fig_ising_scatter", save_pdf)
    plt.close(fig)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    if not _ISING_NPZ.exists():
        print(f"ERROR: {_ISING_NPZ} not found.")
        print("Run:  python analysis/qubo_to_ising.py  first.")
        sys.exit(1)

    print("Loading Ising analysis...")
    data = np.load(_ISING_NPZ)

    h_all   = data["h"]            # [n_classes, n_rams]
    J       = data["J"]            # [n_rams, n_rams]
    U       = data["U"]            # [n_classes, n_rams]
    R       = data["R"]            # [n_rams, n_rams]
    alpha   = float(data["alpha"])
    beta    = float(data["beta"])
    lam     = float(data["lam"])
    k       = int(data["k"])
    n_rams  = int(data["n_rams"])
    n_cls   = int(data["n_classes"])

    print(f"  n_rams={n_rams}  n_classes={n_cls}  k={k}  "
          f"α={alpha}  β={beta}  λ={lam}\n")

    save_pdf = not args.no_pdf
    c_idx    = min(args.class_idx, n_cls - 1)

    print("Figure 1: coupling heatmap (full J and redundancy deviation)")
    fig_ising_coupling_heatmap(J, lam, save_pdf)

    print("Figure 2: J and h distributions")
    fig_ising_distributions(J, h_all, lam, alpha, save_pdf)

    print("Figure 3: circular Ising graph (top redundancy couplings)")
    fig_ising_graph(J, h_all, lam, percentile=90.0, save_pdf=save_pdf)

    print("Figure 4: structural scatter (J vs R, h vs U)")
    fig_ising_scatter(J, h_all, R, U, alpha, beta, lam, k, c_idx, save_pdf)

    print("\nDone.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate Ising analysis figures for QUBO-WiSARD"
    )
    p.add_argument("--no-pdf",    action="store_true")
    p.add_argument("--class-idx", type=int, default=0,
                   help="Class index for h vs U scatter (default: 0)")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
