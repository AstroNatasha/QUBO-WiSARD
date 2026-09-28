#!/usr/bin/env python3
"""
Poster/publication figures for the QAOA proof-of-concept on the QUBO-WiSARD
RAM-selection instance (Letter Recognition, class A, R=16).

This script only READS existing, already-validated result files and plots
them. It does not rebuild WiSARD, does not reconstruct the QUBO, does not
rerun SA, and does not rerun any QAOA optimization. No result JSON/NPZ file
is modified.

Inputs (all already on disk, produced by earlier steps):
    experiments/qaoa_poc/results/exact_summary.json
    experiments/qaoa_poc/results/exact_state_space.npz
    experiments/qaoa_poc/results/ising_coefficients.npz
    experiments/qaoa_poc/results/qaoa_p1_restarts_summary.json
    experiments/qaoa_poc/results/qaoa_p2_restarts_summary.json
    experiments/qaoa_poc/results/qaoa_smoke_p1_probabilities.npz  (optional, fig 4 overlay)
    experiments/qaoa_poc/results/qaoa_smoke_p2_probabilities.npz  (optional, fig 4 overlay)

Outputs:
    experiments/qaoa_poc/figures/qaoa_expected_energy_restarts.{png,pdf}
    experiments/qaoa_poc/figures/qaoa_probability_enrichment.{png,pdf}
    experiments/qaoa_poc/figures/qaoa_energy_vs_popt.{png,pdf}
    experiments/qaoa_poc/figures/qaoa_energy_spectrum.{png,pdf}           (if not confusing)
    experiments/qaoa_poc/figures/qubo_ising_qaoa_pipeline.{svg,png,pdf}
    experiments/qaoa_poc/figures/poster_quantum_summary.txt

Scientific framing (enforced throughout, not just in this docstring):
  - The exact optimum (E* = -144.025076) was already found classically by
    exhaustive enumeration; simulated annealing already reaches it. QAOA is
    not presented as beating either.
  - This is an IDEAL STATEVECTOR SIMULATION (qiskit.quantum_info.Statevector),
    never described as execution on quantum hardware.
  - Ratios relative to uniform sampling are called "probability enrichment
    relative to uniform sampling", never "speedup" or "quantum advantage".

Usage
-----
    .venv/bin/python experiments/qaoa_poc/scripts/make_qaoa_figures.py
    .venv/bin/python experiments/qaoa_poc/scripts/make_qaoa_figures.py --help
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches
import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = _ROOT / "experiments" / "qaoa_poc" / "results"
DEFAULT_FIGURES_DIR = _ROOT / "experiments" / "qaoa_poc" / "figures"

EXACT_OPTIMUM_ENERGY = -144.025076
UNIFORM_STATE_ENERGY = -129.576020  # == constant offset; verified E(gamma=0,beta=0) == constant

# --------------------------------------------------------------------------
# Style: same family/spine/PDF-embedding conventions and colorblind-safe
# palette already used by analysis/generate_manuscript_figures.py in this
# repo, scaled up for poster legibility (that script targets a two-column
# journal figure at 9-10pt; a poster is read from several feet away).
# --------------------------------------------------------------------------
_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 15,
    "axes.labelsize": 17,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

C_UNIFORM = "#8a8a8a"  # grey  (same hex as the repo's existing C_TIE)
C_P1 = "#1f5fa9"       # blue  (same hex as the repo's existing C_WIN)
C_P2 = "#c8531b"       # orange(same hex as the repo's existing C_LOSS)
C_EXACT = "#1a1a1a"    # near-black, for the classical exact-optimum reference


def savefig_both(fig, out_stem: Path) -> list[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png = out_stem.with_suffix(".png")
    pdf = out_stem.with_suffix(".pdf")
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


# --------------------------------------------------------------------------
# Loading (read-only)
# --------------------------------------------------------------------------
def load_all(results_dir: Path) -> dict:
    def rj(name):
        return json.loads((results_dir / name).read_text())

    exact_summary = rj("exact_summary.json")
    p1_summary = rj("qaoa_p1_restarts_summary.json")
    p2_summary = rj("qaoa_p2_restarts_summary.json")
    state_space = np.load(results_dir / "exact_state_space.npz")
    coeffs = np.load(results_dir / "ising_coefficients.npz")

    smoke_p1_probs = smoke_p2_probs = None
    smoke_p1_meta = smoke_p2_meta = None
    p1_probs_path = results_dir / "qaoa_smoke_p1_probabilities.npz"
    p2_probs_path = results_dir / "qaoa_smoke_p2_probabilities.npz"
    if p1_probs_path.exists() and (results_dir / "qaoa_smoke_p1.json").exists():
        smoke_p1_probs = np.load(p1_probs_path)
        smoke_p1_meta = rj("qaoa_smoke_p1.json")
    if p2_probs_path.exists() and (results_dir / "qaoa_smoke_p2.json").exists():
        smoke_p2_probs = np.load(p2_probs_path)
        smoke_p2_meta = rj("qaoa_smoke_p2.json")

    return dict(
        exact_summary=exact_summary, p1_summary=p1_summary, p2_summary=p2_summary,
        state_space=state_space, coeffs=coeffs,
        smoke_p1_probs=smoke_p1_probs, smoke_p1_meta=smoke_p1_meta,
        smoke_p2_probs=smoke_p2_probs, smoke_p2_meta=smoke_p2_meta,
    )


# --------------------------------------------------------------------------
# Figure 1 -- expected energy, all restarts, both depths
# --------------------------------------------------------------------------
def fig_expected_energy(data: dict, figures_dir: Path) -> list[Path]:
    p1, p2 = data["p1_summary"], data["p2_summary"]
    fig, ax = plt.subplots(figsize=(8.5, 7))

    rng = np.random.default_rng(0)  # deterministic horizontal jitter only, cosmetic
    for xpos, (label, summ, color) in enumerate(
            [("p=1", p1, C_P1), ("p=2", p2, C_P2)]):
        energies = np.array([r["final_expected_energy"] for r in summ["per_restart"]])
        jitter = rng.uniform(-0.10, 0.10, size=len(energies))
        ax.scatter(xpos + jitter, energies, s=110, color=color, edgecolor="white",
                  linewidth=1.0, zorder=3, label=f"{label} restarts (n=5)")
        for j, (e, r) in enumerate(zip(energies, summ["per_restart"])):
            ax.annotate(str(r["restart_index"]), (xpos + jitter[j], e),
                       fontsize=10, color=color, alpha=0.75,
                       xytext=(6, 0), textcoords="offset points", va="center")

        mean_e = summ["final_expected_energy"]["mean"]
        median_e = summ["final_expected_energy"]["median"]
        best_e = summ["final_expected_energy"]["best"]
        ax.scatter([xpos], [mean_e], marker="D", s=140, facecolor=color,
                  edgecolor="black", linewidth=1.3, zorder=4)
        ax.scatter([xpos], [median_e], marker="s", s=140, facecolor="none",
                  edgecolor=color, linewidth=2.4, zorder=4)
        ax.scatter([xpos], [best_e], marker="*", s=340, facecolor=color,
                  edgecolor="black", linewidth=1.0, zorder=5)

    label_bbox = dict(facecolor="white", edgecolor="none", pad=1.5)
    ax.axhline(UNIFORM_STATE_ENERGY, color=C_UNIFORM, linestyle="--", linewidth=1.8, zorder=1)
    ax.text(1.55, UNIFORM_STATE_ENERGY, f"  uniform state  {UNIFORM_STATE_ENERGY:.4f}",
           color=C_UNIFORM, va="center", fontsize=13, zorder=2, bbox=label_bbox)
    ax.axhline(EXACT_OPTIMUM_ENERGY, color=C_EXACT, linestyle="-", linewidth=1.8, zorder=1)
    ax.text(1.55, EXACT_OPTIMUM_ENERGY, f"  exact optimum  {EXACT_OPTIMUM_ENERGY:.4f}",
           color=C_EXACT, va="center", fontsize=13, zorder=2, bbox=label_bbox)

    ax.set_xlim(-0.5, 2.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["p = 1", "p = 2"])
    ax.set_ylabel("Expected QUBO energy  (lower is better)")
    ax.set_title("QAOA expected energy across 5 deterministic restarts")

    stat_handles = [
        mlines.Line2D([], [], marker="D", linestyle="", color="black", markersize=11,
                     label="mean"),
        mlines.Line2D([], [], marker="s", linestyle="", markerfacecolor="none",
                     markeredgecolor="black", markeredgewidth=2.0, markersize=11,
                     label="median"),
        mlines.Line2D([], [], marker="*", linestyle="", color="black", markersize=18,
                     label="best"),
    ]
    depth_handles, depth_labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles=depth_handles + stat_handles, loc="lower left", ncol=1,
                    frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    leg.set_zorder(6)  # opaque, above the exact-optimum reference line it would otherwise overlap

    fig.tight_layout()
    return savefig_both(fig, figures_dir / "qaoa_expected_energy_restarts")


# --------------------------------------------------------------------------
# Figure 2 -- probability enrichment relative to uniform sampling
# --------------------------------------------------------------------------
def fig_probability_enrichment(data: dict, figures_dir: Path) -> list[Path]:
    p1, p2 = data["p1_summary"], data["p2_summary"]
    metrics = [("P_opt", "P_opt_enrichment"), ("P_top10", "P_top10_enrichment"),
              ("P_lowest_1pct", "P_lowest_1pct_enrichment")]
    metric_labels = ["P(exact\noptimum)", "P(top 10\nstates)", "P(lowest\nenergy 1%)"]

    fig, ax = plt.subplots(figsize=(9.5, 7))
    rng = np.random.default_rng(1)
    group_width = 0.7
    for gi, (key, ekey) in enumerate(metrics):
        for di, (label, summ, color) in enumerate(
                [("p=1", p1, C_P1), ("p=2", p2, C_P2)]):
            vals = np.array([r[ekey] for r in summ["per_restart"]])
            xpos = gi + (di - 0.5) * (group_width / 2)
            jitter = rng.uniform(-0.06, 0.06, size=len(vals))
            ax.scatter(np.full_like(vals, xpos) + jitter, vals, s=90, color=color,
                      edgecolor="white", linewidth=0.9, zorder=3,
                      label=(f"{label} restarts (n=5)" if gi == 0 else None))
            mean_v = np.mean(vals)
            median_v = np.median(vals)
            ax.scatter([xpos], [mean_v], marker="D", s=120, facecolor=color,
                      edgecolor="black", linewidth=1.2, zorder=4)
            ax.scatter([xpos], [median_v], marker="s", s=120, facecolor="none",
                      edgecolor=color, linewidth=2.2, zorder=4)

    ax.axhline(1.0, color=C_UNIFORM, linestyle="--", linewidth=1.8, zorder=1,
              label="uniform sampling (enrichment = 1)")
    ax.set_yscale("log")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Probability enrichment relative to uniform sampling")
    ax.set_title("Low-energy probability concentration (5 restarts per depth)",
               pad=56)

    stat_handles = [
        mlines.Line2D([], [], marker="D", linestyle="", color="black", markersize=10,
                     label="mean"),
        mlines.Line2D([], [], marker="s", linestyle="", markerfacecolor="none",
                     markeredgecolor="black", markeredgewidth=1.8, markersize=10,
                     label="median"),
    ]
    depth_handles, depth_labels = ax.get_legend_handles_labels()
    ax.legend(handles=depth_handles + stat_handles, loc="lower center",
             bbox_to_anchor=(0.5, 1.01), ncol=4, columnspacing=1.4, handletextpad=0.6)

    fig.tight_layout()
    return savefig_both(fig, figures_dir / "qaoa_probability_enrichment")


# --------------------------------------------------------------------------
# Figure 3 -- final expected energy vs P_opt (do they coincide?)
# --------------------------------------------------------------------------
def fig_energy_vs_popt(data: dict, figures_dir: Path) -> list[Path]:
    p1, p2 = data["p1_summary"], data["p2_summary"]
    fig, ax = plt.subplots(figsize=(9, 7))

    for label, summ, color, marker in [("p=1", p1, C_P1, "o"), ("p=2", p2, C_P2, "^")]:
        for r in summ["per_restart"]:
            ax.scatter(r["final_expected_energy"], r["P_opt"], s=140, color=color,
                      marker=marker, edgecolor="white", linewidth=1.0, zorder=3)
            ax.annotate(str(r["restart_index"]),
                       (r["final_expected_energy"], r["P_opt"]),
                       fontsize=10, color=color, alpha=0.8,
                       xytext=(7, 5), textcoords="offset points")
        ax.scatter([], [], color=color, marker=marker, s=140, label=f"{label} restarts")

    ax.axvline(EXACT_OPTIMUM_ENERGY, color=C_EXACT, linestyle="-", linewidth=1.6, zorder=1)
    ax.set_yscale("log")
    ax.set_xlabel("Final expected QUBO energy")
    ax.set_ylabel(r"$P_{\mathrm{opt}}$ (probability of the exact optimum)")
    ax.set_title("Expected energy vs. optimum probability, per restart")
    ymin, ymax = ax.get_ylim()
    ax.text(EXACT_OPTIMUM_ENERGY, ymax, " exact\n optimum\n energy", color=C_EXACT,
           fontsize=12, va="top", ha="left")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.text(0.5, 0.02,
            "Numbers label restart index. Lowest energy and highest "
            r"$P_{\mathrm{opt}}$ need not be the same restart.",
            ha="center", fontsize=11, color="#444444")
    return savefig_both(fig, figures_dir / "qaoa_energy_vs_popt")


# --------------------------------------------------------------------------
# Figure 4 -- exact energy spectrum, with an optional smoke-run overlay
# --------------------------------------------------------------------------
def fig_energy_spectrum(data: dict, figures_dir: Path) -> list[Path]:
    energies = data["state_space"]["energy"]
    threshold = data["exact_summary"]["lowest_energy_window"]["energy_threshold"]

    have_overlay = data["smoke_p1_probs"] is not None and data["smoke_p2_probs"] is not None
    fig, axes = plt.subplots(
        2 if have_overlay else 1, 1, sharex=True,
        figsize=(9.5, 8.5 if have_overlay else 5.5),
        gridspec_kw=dict(height_ratios=[3, 1.6]) if have_overlay else None)
    ax_top = axes[0] if have_overlay else axes

    label_bbox = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85)
    ax_top.hist(energies, bins=150, color="#9fb8d8", edgecolor="none", log=True, zorder=2)
    ax_top.axvline(EXACT_OPTIMUM_ENERGY, color=C_EXACT, linestyle="-", linewidth=1.8, zorder=3)
    ax_top.axvline(threshold, color="#7a1f9c", linestyle="--", linewidth=1.8, zorder=3)
    ax_top.set_ylabel("Number of states\n(log scale)")
    ax_top.set_title("Exact QUBO energy spectrum (all 65,536 states)")
    top_y = ax_top.get_ylim()[1]
    ax_top.text(EXACT_OPTIMUM_ENERGY - 2.0, top_y * 0.55, "exact\noptimum", color=C_EXACT,
               ha="right", va="top", fontsize=11.5, zorder=4, bbox=label_bbox)
    ax_top.text(threshold + 2.0, top_y * 0.15, "lowest-energy\n1% threshold", color="#7a1f9c",
               ha="left", va="top", fontsize=11.5, zorder=4, bbox=label_bbox)

    if have_overlay:
        ax_bot = axes[1]
        prob_thresh = 1e-3  # coarser than fig-1..3's 1e-4: keeps the overlay legible (tens,
                            # not thousands, of stems) rather than a dense unreadable forest
        for label, probs_npz, meta, color in [
                ("p=1 smoke run", data["smoke_p1_probs"], data["smoke_p1_meta"], C_P1),
                ("p=2 smoke run", data["smoke_p2_probs"], data["smoke_p2_meta"], C_P2)]:
            probs = probs_npz["probabilities"]
            mask = probs > prob_thresh
            markerline, stemlines, _ = ax_bot.stem(
                energies[mask], probs[mask], linefmt=color, markerfmt="o", basefmt=" ")
            plt.setp(stemlines, linewidth=1.2, alpha=0.6)
            plt.setp(markerline, markersize=5, markerfacecolor=color, markeredgecolor="white",
                    markeredgewidth=0.5)
            ax_bot.scatter([], [], color=color, s=60,
                          label=f"{label}\n(final E={meta['final_expected_energy']:.2f}, "
                                f"P_opt={meta['P_opt']:.2e})")
        ax_bot.axvline(EXACT_OPTIMUM_ENERGY, color=C_EXACT, linestyle="-", linewidth=1.8)
        ax_bot.axvline(threshold, color="#7a1f9c", linestyle="--", linewidth=1.8)
        ax_bot.set_yscale("log")
        ax_bot.set_ylabel(f"QAOA probability\n(states > {prob_thresh:.0e})")
        ax_bot.set_xlabel("QUBO energy")
        ax_bot.legend(loc="upper right", fontsize=10, handletextpad=0.8, labelspacing=1.1)
        fig.subplots_adjust(bottom=0.24)
        fig.text(0.5, 0.02,
                "Overlay selection: the single smoke-test run saved per depth "
                "(gamma0=0.1,beta0=0.2 for p=1; gamma0=[0.1,0.1],beta0=[0.2,0.2] for p=2). "
                "Not the best-performing restart -- only the smoke runs' full probability "
                "vectors were persisted to disk.",
                ha="center", fontsize=9.5, color="#555555", wrap=True)
    else:
        ax_top.set_xlabel("QUBO energy")

    if not have_overlay:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    return savefig_both(fig, figures_dir / "qaoa_energy_spectrum")


# --------------------------------------------------------------------------
# Figure 5 -- QUBO -> Ising -> QAOA pipeline schematic
# --------------------------------------------------------------------------
def fig_pipeline_schematic(figures_dir: Path) -> list[Path]:
    boxes = [
        ("Trained WiSARD", None),
        ("16 RAM-selection variables", None),
        ("QUBO\nutility + redundancy + cardinality", None),
        ("Ising Hamiltonian\n16 Z terms + 120 ZZ terms", None),
        ("QAOA  (p = 1 / p = 2)", "Ideal statevector simulation"),
        ("Low-energy RAM masks", None),
    ]
    n = len(boxes)
    box_h = 1.0
    gap = 0.55
    total_h = n * box_h + (n - 1) * gap
    fig_w, fig_h = 6.5, total_h * 0.9 + 0.5

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, total_h + 0.4)
    ax.axis("off")

    y = total_h
    centers = []
    for title, note in boxes:
        y_bottom = y - box_h
        rect = plt.Rectangle((1.0, y_bottom), 8.0, box_h, facecolor="#eef3f9",
                            edgecolor=C_EXACT, linewidth=1.6, zorder=2)
        ax.add_patch(rect)
        ax.text(5.0, y_bottom + box_h / 2, title, ha="center", va="center",
               fontsize=15, zorder=3, linespacing=1.3)
        if note:
            ax.text(5.0, y_bottom - 0.16, note, ha="center", va="top",
                   fontsize=11.5, style="italic", color="#444444", zorder=3)
        centers.append((5.0, y_bottom, y))
        y -= box_h + gap

    for i in range(n - 1):
        _, prev_bottom, _ = centers[i]
        top_of_next = centers[i + 1][2]
        ax.annotate("", xy=(5.0, top_of_next), xytext=(5.0, prev_bottom),
                   arrowprops=dict(arrowstyle="-|>", color=C_EXACT, lw=1.6,
                                  shrinkA=2, shrinkB=2))

    ax.set_title("QUBO-WiSARD $\\rightarrow$ Ising $\\rightarrow$ QAOA pipeline",
               fontsize=17, pad=14)

    fig.tight_layout()
    out_stem = figures_dir / "qubo_ising_qaoa_pipeline"
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    svg = out_stem.with_suffix(".svg")
    png = out_stem.with_suffix(".png")
    pdf = out_stem.with_suffix(".pdf")
    fig.savefig(svg)
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return [svg, png, pdf]


# --------------------------------------------------------------------------
# Figure 6 -- horizontal QAOA circuit-concept schematic (16 qubits, p layers)
# --------------------------------------------------------------------------
def fig_qaoa_circuit_schematic(figures_dir: Path) -> list[Path]:
    """A block-level QAOA circuit concept, not a 16-wire gate diagram: state prep
    -> [cost layer, mixer layer] x p -> measurement -> low-energy RAM masks.
    Deliberately abstract (no hardware imagery, no per-qubit wires)."""
    fig_w, fig_h = 16.0, 6.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    row_y = 3.85       # vertical center of the main station row
    box_h = 1.35
    box_bot = row_y - box_h / 2

    def draw_box(x_left, width, title, op, two_line_label=None, final=False):
        rect = plt.Rectangle((x_left, box_bot), width, box_h,
                            facecolor=("#eef3f9" if not final else "#f3ede3"),
                            edgecolor=C_EXACT, linewidth=1.6, zorder=2)
        ax.add_patch(rect)
        cx = x_left + width / 2
        if two_line_label:
            ax.text(cx, row_y, two_line_label, ha="center", va="center",
                   fontsize=14.5, zorder=3, linespacing=1.6)
        else:
            ax.text(cx, row_y + 0.28, title, ha="center", va="center",
                   fontsize=15.5, zorder=3)
            ax.text(cx, row_y - 0.28, op, ha="center", va="center",
                   fontsize=15.5, zorder=3)
        return cx

    def draw_arrow(x_from, x_to):
        ax.annotate("", xy=(x_to, row_y), xytext=(x_from, row_y),
                   arrowprops=dict(arrowstyle="-|>", color=C_EXACT, lw=1.6,
                                  shrinkA=1, shrinkB=1), zorder=2)

    gap = 0.55
    x = 0.5

    # 1. initial state
    ax.text(x + 0.55, row_y, r"$|+\rangle^{\otimes 16}$", ha="center", va="center",
           fontsize=20, zorder=3)
    x_state_right = x + 1.1
    x = x_state_right + gap

    # 2. cost layer 1
    w = 2.15
    draw_arrow(x_state_right, x)
    cost1_x_left = x
    draw_box(x, w, "Cost layer", r"$U_C(\gamma_1)$")
    x_right = x + w
    x = x_right + gap

    # 3. mixer layer 1
    w = 2.25
    draw_arrow(x_right, x)
    mixer1_x_left = x
    draw_box(x, w, "Mixer layer", r"$U_M(\beta_1)$")
    x_right = x + w
    x = x_right + gap

    # 4. ellipsis
    draw_arrow(x_right, x)
    ax.text(x + 0.35, row_y, "...", ha="center", va="center", fontsize=22,
           fontweight="bold", zorder=3)
    x_right = x + 0.7
    x = x_right + gap

    # 5. cost layer p
    w = 2.0
    draw_arrow(x_right, x)
    draw_box(x, w, "Cost layer", r"$U_C(\gamma_p)$")
    x_right = x + w
    x = x_right + gap

    # 6. mixer layer p
    w = 2.25
    draw_arrow(x_right, x)
    draw_box(x, w, "Mixer layer", r"$U_M(\beta_p)$")
    x_right = x + w
    x = x_right + gap

    # 7. measurement icon (simple meter: arc + needle, no decorative imagery)
    draw_arrow(x_right, x)
    meter_cx = x + 0.55
    arc = matplotlib.patches.Arc((meter_cx, row_y - 0.05), 1.15, 1.15, theta1=20, theta2=160,
                                 linewidth=1.8, color=C_EXACT, zorder=3)
    ax.add_patch(arc)
    needle_angle = np.deg2rad(65)
    ax.plot([meter_cx, meter_cx + 0.42 * np.cos(needle_angle)],
           [row_y - 0.05, row_y - 0.05 + 0.42 * np.sin(needle_angle)],
           color=C_EXACT, linewidth=1.8, zorder=3)
    ax.plot([meter_cx], [row_y - 0.05], marker="o", markersize=4, color=C_EXACT, zorder=4)
    ax.text(meter_cx, row_y - 0.75, "0 / 1", ha="center", va="top", fontsize=12.5,
           color="#333333", zorder=3)
    x_right = meter_cx + 0.65
    x = x_right + gap

    # 8. final result
    w = 3.75
    draw_arrow(x_right, x)
    draw_box(x, w, None, None, two_line_label="Low-energy\nRAM-selection masks", final=True)
    x_right = x + w

    ax.set_xlim(0, max(fig_w, x_right + 0.6))

    ax.set_title("QAOA circuit concept: Ising Hamiltonian from a QUBO-WiSARD "
               "RAM-selection problem", fontsize=17, pad=18)

    # Operator definitions, given once below the circuit row (not crammed under
    # each narrow box) so the two formulas have room and cannot collide.
    def_y = box_bot - 0.55
    ax.text(cost1_x_left - 0.15, def_y, r"$U_C(\gamma)=\exp\!\left[-i\gamma\!\left("
           r"\sum_i h_i Z_i+\sum_{i<j} J_{ij} Z_i Z_j\right)\right]$",
           ha="left", va="top", fontsize=13.5, color="#333333", zorder=3)
    ax.text(cost1_x_left - 0.15, def_y - 0.5, r"$U_M(\beta)=\exp\!\left[-i\beta\sum_i X_i\right]$",
           ha="left", va="top", fontsize=13.5, color="#333333", zorder=3)

    fig.text(0.5, 0.10, "QAOA depths evaluated: p = 1, 2", ha="center",
            fontsize=13.5, color="#222222")
    fig.text(0.5, 0.055, "Ideal Qiskit statevector simulation "
            "— not executed on physical quantum hardware", ha="center",
            fontsize=12.5, style="italic", color="#555555")

    out_stem = figures_dir / "qaoa_circuit_schematic"
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    svg = out_stem.with_suffix(".svg")
    png = out_stem.with_suffix(".png")
    pdf = out_stem.with_suffix(".pdf")
    fig.savefig(svg, bbox_inches=None)
    fig.savefig(png, bbox_inches=None)
    fig.savefig(pdf, bbox_inches=None)
    plt.close(fig)
    return [svg, png, pdf]


# --------------------------------------------------------------------------
# Figure 7 -- QUBO -> Ising Hamiltonian infographic (problem-structure summary)
# --------------------------------------------------------------------------
def fig_qubo_ising_infographic(figures_dir: Path) -> list[Path]:
    """Compact infographic: variables -> QUBO -> Ising -> QAOA progression,
    the Hamiltonian formula, a schematic (not exhaustive) density graph, and
    four technical callouts. Distinct from fig_qaoa_circuit_schematic (which
    is the circuit-level p-layer diagram); this one is the problem-structure
    summary."""
    fig_w, fig_h = 14.0, 9.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    ax.set_title("QUBO-WiSARD → Ising Hamiltonian", fontsize=22, pad=16,
               loc="center")

    # ---- left column: 4-stage progression ----
    stages = ["16 RAM-selection\nvariables", "QUBO", "Ising cost\nHamiltonian", "QAOA"]
    col_x, col_w = 0.35, 2.85
    box_h, box_gap = 1.05, 0.55
    total_stage_h = len(stages) * box_h + (len(stages) - 1) * box_gap
    y_top = 7.55
    y = y_top
    prev_bottom = None
    for i, label in enumerate(stages):
        y_bottom = y - box_h
        rect = plt.Rectangle((col_x, y_bottom), col_w, box_h, facecolor="#eef3f9",
                            edgecolor=C_EXACT, linewidth=1.5, zorder=2)
        ax.add_patch(rect)
        ax.text(col_x + col_w / 2, y_bottom + box_h / 2, label, ha="center",
               va="center", fontsize=13.5, zorder=3, linespacing=1.3)
        if prev_bottom is not None:
            ax.annotate("", xy=(col_x + col_w / 2, y), xytext=(col_x + col_w / 2, prev_bottom),
                       arrowprops=dict(arrowstyle="-|>", color=C_EXACT, lw=1.5,
                                      shrinkA=2, shrinkB=2), zorder=2)
        prev_bottom = y_bottom
        y = y_bottom - box_gap

    # ---- right column: Hamiltonian formula, prominently boxed ----
    right_x0, right_x1 = 4.0, 13.65
    formula_box_bottom = 6.55
    formula_box = plt.Rectangle((right_x0, formula_box_bottom), right_x1 - right_x0, 1.4,
                               facecolor="#f7f4ec", edgecolor=C_EXACT, linewidth=1.6, zorder=2)
    ax.add_patch(formula_box)
    ax.text((right_x0 + right_x1) / 2, formula_box_bottom + 0.7,
           r"$H_C=\sum_i h_i Z_i+\sum_{i<j} J_{ij}\, Z_i Z_j$",
           ha="center", va="center", fontsize=23, zorder=3)

    # ---- schematic density graph: 16 nodes, a readable SUBSET of edges,
    # not all 120 -- illustrates "densely connected", not the literal Q matrix ----
    graph_cx, graph_cy, graph_r = right_x0 + 2.35, 4.6, 1.3
    n_nodes = 16
    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False) + np.pi / 2
    node_xy = np.stack([graph_cx + graph_r * np.cos(angles),
                        graph_cy + graph_r * np.sin(angles)], axis=1)
    edge_offsets = [1, 4, 6, 7]  # deterministic, illustrative only
    drawn = set()
    for off in edge_offsets:
        for i in range(n_nodes):
            j = (i + off) % n_nodes
            key = frozenset((i, j))
            if key in drawn:
                continue
            drawn.add(key)
            ax.plot([node_xy[i, 0], node_xy[j, 0]], [node_xy[i, 1], node_xy[j, 1]],
                   color="#9fb8d8", linewidth=0.9, alpha=0.55, zorder=2)
    ax.scatter(node_xy[:, 0], node_xy[:, 1], s=90, color=C_P1, edgecolor="white",
             linewidth=1.0, zorder=3)
    ax.text(graph_cx, graph_cy - graph_r - 0.35, "16 qubits, densely coupled\n(subset of edges shown)",
           ha="center", va="top", fontsize=11, color="#444444", zorder=3)

    # ---- four technical callouts, 2x2 grid ----
    callouts = ["16 logical qubits", "16 Z terms", "120 ZZ interactions", "QAOA p = 1, 2"]
    badge_w, badge_h = 2.15, 0.85
    badge_x0 = right_x0 + 5.05
    badge_gap_x, badge_gap_y = 0.3, 0.3
    for k, text in enumerate(callouts):
        row, col = divmod(k, 2)
        bx = badge_x0 + col * (badge_w + badge_gap_x)
        by = 5.05 - row * (badge_h + badge_gap_y)
        badge = matplotlib.patches.FancyBboxPatch(
            (bx, by), badge_w, badge_h, boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor="#eef3f9", edgecolor=C_P1, linewidth=1.4, zorder=2)
        ax.add_patch(badge)
        ax.text(bx + badge_w / 2, by + badge_h / 2, text, ha="center", va="center",
               fontsize=12, zorder=3)

    # ---- separate callout: simulation method ----
    sim_w, sim_h = 6.4, 0.85
    sim_x = (fig_w - sim_w) / 2
    sim_y = 1.15
    sim_badge = matplotlib.patches.FancyBboxPatch(
        (sim_x, sim_y), sim_w, sim_h, boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor="white", edgecolor=C_P2, linewidth=1.6, linestyle="--", zorder=2)
    ax.add_patch(sim_badge)
    ax.text(fig_w / 2, sim_y + sim_h / 2, "Ideal Qiskit statevector simulation",
           ha="center", va="center", fontsize=13.5, style="italic", color="#333333", zorder=3)

    # ---- validation note ----
    ax.text(fig_w / 2, 0.55,
           "Exact QUBO–Ising equivalence validated over all 65,536 computational-basis states.",
           ha="center", va="center", fontsize=12, color="#444444", zorder=3)

    out_stem = figures_dir / "qubo_ising_infographic"
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    svg = out_stem.with_suffix(".svg")
    png = out_stem.with_suffix(".png")
    pdf = out_stem.with_suffix(".pdf")
    fig.savefig(svg, bbox_inches=None)
    fig.savefig(png, bbox_inches=None)
    fig.savefig(pdf, bbox_inches=None)
    plt.close(fig)
    return [svg, png, pdf]


# --------------------------------------------------------------------------
# Figure 8 -- gate-level schematic of ONE QAOA layer (4 representative wires)
# --------------------------------------------------------------------------
def fig_qaoa_gate_level_schematic(figures_dir: Path) -> list[Path]:
    """Conceptual gate-level circuit for one QAOA layer: H -> [RZ + RZZ] -> RX,
    drawn on 4 representative wires (q0, q1, q2, ..., q15) with an ellipsis
    standing in for the other 12. Not the full compiled 16-qubit/120-ZZ-gate
    circuit -- deliberately abstracted, per fig_qaoa_circuit_schematic's
    block-level companion figure."""
    fig_w, fig_h = 13.0, 7.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    ax.set_title("One QAOA layer: gate-level schematic (16-qubit Ising problem)",
               fontsize=18, pad=14)

    # ---- wires ----
    y0, y1, y2, y_dots, y15 = 6.35, 5.65, 4.95, 4.25, 3.55
    label_x, wire_x0, wire_x1 = 0.5, 1.15, 11.6
    for y, label in [(y0, "q0"), (y1, "q1"), (y2, "q2"), (y15, "q15")]:
        ax.text(label_x, y, label, ha="right", va="center", fontsize=14, zorder=3)
        ax.plot([wire_x0, wire_x1], [y, y], color=C_EXACT, linewidth=1.3, zorder=1)
    ax.text(label_x, y_dots, "⋮", ha="right", va="center", fontsize=16, zorder=3)
    ax.text((wire_x0 + wire_x1) / 2, 2.85,
           "4 of 16 qubit wires shown; the rest follow the same pattern",
           ha="center", va="center", fontsize=11, color="#555555", zorder=3)

    def gate_box(x_center, y_center, line1, line2=None, w=0.62, h=0.5):
        rect = plt.Rectangle((x_center - w / 2, y_center - h / 2), w, h,
                            facecolor="white", edgecolor=C_EXACT, linewidth=1.4, zorder=3)
        ax.add_patch(rect)
        if line2:
            ax.text(x_center, y_center + 0.115, line1, ha="center", va="center",
                   fontsize=11.5, fontweight="bold", zorder=4)
            ax.text(x_center, y_center - 0.15, line2, ha="center", va="center",
                   fontsize=9.5, zorder=4)
        else:
            ax.text(x_center, y_center, line1, ha="center", va="center",
                   fontsize=13, fontweight="bold", zorder=4)

    def zz_gate(x_center, y_a, y_b, label_line2):
        ax.plot([x_center, x_center], [y_a, y_b], color=C_EXACT, linewidth=1.4, zorder=2)
        ax.plot([x_center], [y_a], marker="o", markersize=7, color=C_EXACT, zorder=3)
        ax.plot([x_center], [y_b], marker="o", markersize=7, color=C_EXACT, zorder=3)
        mid = (y_a + y_b) / 2
        ax.text(x_center + 0.42, mid + 0.14, "RZZ", ha="left", va="center",
               fontsize=11.5, fontweight="bold", zorder=4)
        ax.text(x_center + 0.42, mid - 0.16, label_line2, ha="left", va="center",
               fontsize=9.5, zorder=4)

    # ---- stage 1: initial Hadamard preparation ----
    x_h = 2.15
    for y in (y0, y1, y2, y15):
        gate_box(x_h, y, "H")
    ax.text(x_h, 6.95, "Initial Hadamard\npreparation", ha="center", va="bottom",
           fontsize=12.5, zorder=3, linespacing=1.3)

    div1_x, div2_x = 3.05, 8.05
    div_y_bot, div_y_top = 2.65, 6.85
    for dx in (div1_x, div2_x):
        ax.plot([dx, dx], [div_y_bot, div_y_top], color="#bbbbbb", linewidth=1.1,
               linestyle=(0, (4, 3)), zorder=1)

    # ---- stage 2: cost layer U_C(gamma) -- representative RZ + two representative
    # RZZ couplings (short-range q0-q1, and long-range q2-q15), NOT all 120 ----
    x_rz = 4.05
    for y in (y0, y1, y2, y15):
        gate_box(x_rz, y, "RZ", r"$(2\gamma h_i)$", w=0.85)
    zz_gate(5.55, y0, y1, r"$(2\gamma J_{01})$")
    zz_gate(6.85, y2, y15, r"$(2\gamma J_{2,15})$")
    ax.text((div1_x + div2_x) / 2, 6.95, r"Cost layer  $U_C(\gamma)$",
           ha="center", va="bottom", fontsize=12.5, zorder=3)
    ax.text((div1_x + div2_x) / 2, 2.35,
           "16 Z terms + 120 ZZ interactions (2 of each shown, representatively)",
           ha="center", va="center", fontsize=11.5, color="#333333", zorder=3)

    # ---- stage 3: mixer layer U_M(beta) ----
    x_rx = 9.5
    for y in (y0, y1, y2, y15):
        gate_box(x_rx, y, "RX", r"$(2\beta)$", w=0.85)
    ax.text(x_rx, 6.95, r"Mixer layer  $U_M(\beta)$", ha="center", va="bottom",
           fontsize=12.5, zorder=3)

    # ---- captions below the circuit ----
    ax.text(fig_w / 2, 1.72, "One QAOA layer:", ha="center", va="center",
           fontsize=13, zorder=3)
    ax.text(fig_w / 2, 1.32, r"$U_M(\beta)\,U_C(\gamma)$", ha="center", va="center",
           fontsize=17, zorder=3)
    ax.text(fig_w / 2, 0.86, "Repeated p = 1 or 2 times in this study.",
           ha="center", va="center", fontsize=12.5, color="#222222", zorder=3)
    ax.text(fig_w / 2, 0.5, "Conceptual gate-level schematic — not the complete "
           "compiled circuit.", ha="center", va="center", fontsize=10.5,
           style="italic", color="#666666", zorder=3)
    ax.text(fig_w / 2, 0.17, "Ideal statevector simulation in Qiskit", ha="center",
           va="center", fontsize=12.5, style="italic", color="#333333", zorder=3)

    out_stem = figures_dir / "qaoa_gate_level_schematic"
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    svg = out_stem.with_suffix(".svg")
    png = out_stem.with_suffix(".png")
    pdf = out_stem.with_suffix(".pdf")
    fig.savefig(svg, bbox_inches=None)
    fig.savefig(png, bbox_inches=None)
    fig.savefig(pdf, bbox_inches=None)
    plt.close(fig)
    return [svg, png, pdf]


# --------------------------------------------------------------------------
# Figure 9 -- "How a traditional WiSARD works" explainer infographic
# --------------------------------------------------------------------------
def fig_wisard_explainer(figures_dir: Path) -> list[Path]:
    """Background/context infographic (not tied to any experiment result):
    binary input -> pseudo-random tuple mapping -> RAM-node discriminators ->
    summed class scores -> prediction. RAM-memory blocks are the visual
    metaphor throughout; deliberately NOT drawn as a layered neural net."""
    C_INPUT = C_P1                 # blue: input bits / tuple addresses
    C_MEMORY = "#2f7d5c"           # green: RAM memory / stored addresses
    C_SCORE = C_P2                 # orange: scores / prediction

    fig_w, fig_h = 16.0, 9.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    ax.set_title("How a Traditional WiSARD Works", fontsize=22, pad=16)

    bits = [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0]
    tuples = ["1011", "0110", "1100"]

    # ================= stage 1: binary input =================
    cell_w, cell_h, cell_gap = 1.05, 0.335, 0.05
    pitch = cell_h + cell_gap
    n = len(bits)
    stack_h = n * cell_h + (n - 1) * cell_gap
    cell_x0 = 0.55
    top_y = 8.35  # fixed top; layout below cascades from here, plenty of room to y=0

    cell_centers = []
    for i, b in enumerate(bits):
        y_top = top_y - i * pitch
        y_bot = y_top - cell_h
        yc = (y_top + y_bot) / 2
        cell_centers.append(yc)
        rect = plt.Rectangle((cell_x0, y_bot), cell_w, cell_h, facecolor="white",
                            edgecolor=C_INPUT, linewidth=1.3, zorder=3)
        ax.add_patch(rect)
        ax.text(cell_x0 + cell_w / 2, yc, str(b), ha="center", va="center",
               fontsize=12, color=C_INPUT, fontweight="bold", zorder=4)

    ax.text(cell_x0 + cell_w / 2, top_y + 0.35, "Binary input", ha="center",
           va="bottom", fontsize=14, fontweight="bold", zorder=3)
    ax.text(cell_x0 + cell_w / 2, top_y - stack_h - 0.3,
           "illustrative example only\n(real inputs are far longer)",
           ha="center", va="top", fontsize=10, color="#666666", zorder=3,
           linespacing=1.3)

    group_yc = [np.mean(cell_centers[g * 4:g * 4 + 4]) for g in range(3)]

    # ================= stage 2: pseudo-random tuple mapping =================
    tuple_x0, tuple_w, tuple_h = 4.35, 1.55, 0.8
    for g in range(3):
        for i in range(4):
            ax.plot([cell_x0 + cell_w, tuple_x0], [cell_centers[g * 4 + i], group_yc[g]],
                   color=C_INPUT, linewidth=0.7, alpha=0.45, zorder=1)

    tuple_right = tuple_x0 + tuple_w
    for g in range(3):
        rect = plt.Rectangle((tuple_x0, group_yc[g] - tuple_h / 2), tuple_w, tuple_h,
                            facecolor="#eaf0f8", edgecolor=C_INPUT, linewidth=1.4, zorder=3)
        ax.add_patch(rect)
        ax.text(tuple_x0 + tuple_w / 2, group_yc[g] + 0.19, f"Tuple {g + 1}", ha="center",
               va="center", fontsize=11.5, fontweight="bold", zorder=4)
        ax.text(tuple_x0 + tuple_w / 2, group_yc[g] - 0.19, f"→ {tuples[g]}", ha="center",
               va="center", fontsize=12, color=C_INPUT, zorder=4)

    ax.text(tuple_x0 + tuple_w / 2, top_y + 0.35, "Pseudo-random mapping",
           ha="center", va="bottom", fontsize=14, fontweight="bold", zorder=3)
    ax.text(tuple_x0 + tuple_w / 2, top_y - stack_h - 0.3,
           "Binary tuples become\nRAM addresses", ha="center", va="top",
           fontsize=10.5, color="#444444", zorder=3, linespacing=1.3)

    # ================= stage 3: RAM-based class discriminators =================
    ram_x0, ram_w, ram_h, ram_gap = 7.05, 1.85, 0.85, 0.18
    ram_yc = group_yc  # keep tuple -> RAM arrows horizontal

    for g in range(3):
        ax.annotate("", xy=(ram_x0, ram_yc[g]), xytext=(tuple_right, group_yc[g]),
                   arrowprops=dict(arrowstyle="-|>", color=C_INPUT, lw=1.3), zorder=2)

    classA_x0 = ram_x0 - 0.35
    classA_x1 = ram_x0 + ram_w + 2.35
    classA_y0 = min(ram_yc) - ram_h / 2 - 0.95
    classA_y1 = max(ram_yc) + ram_h / 2 + 0.55
    classA_box = plt.Rectangle((classA_x0, classA_y0), classA_x1 - classA_x0,
                              classA_y1 - classA_y0, facecolor="#fbfbf8",
                              edgecolor=C_EXACT, linewidth=1.7, zorder=1)
    ax.add_patch(classA_box)
    ax.text((classA_x0 + classA_x1) / 2, classA_y1 - 0.32, "Class A discriminator",
           ha="center", va="center", fontsize=14.5, fontweight="bold", zorder=3)

    mem_tables = [
        ("RAM 1", ["0011", "1011", "1101"], 1),
        ("RAM 2", ["0011", "0110", "1001"], 1),
        ("RAM 3", ["0001", "1100", "1010"], 1),
    ]
    act_x = ram_x0 + ram_w + 0.75
    for g, (name, rows, hl_idx) in enumerate(mem_tables):
        yc = ram_yc[g]
        rect = plt.Rectangle((ram_x0, yc - ram_h / 2), ram_w, ram_h, facecolor="white",
                            edgecolor=C_MEMORY, linewidth=1.5, zorder=3)
        ax.add_patch(rect)
        ax.text(ram_x0 + ram_w / 2, yc + ram_h / 2 - 0.16, name, ha="center", va="center",
               fontsize=11, fontweight="bold", color=C_MEMORY, zorder=4)
        row_y0 = yc + ram_h / 2 - 0.38
        for r, row in enumerate(rows):
            ry = row_y0 - r * 0.19
            if r == 1:  # queried / stored address, visually highlighted
                hl = plt.Rectangle((ram_x0 + 0.08, ry - 0.09), ram_w - 0.16, 0.17,
                                  facecolor=C_MEMORY, alpha=0.18, edgecolor="none", zorder=3)
                ax.add_patch(hl)
                ax.text(ram_x0 + ram_w / 2, ry, f"{row}  → stored", ha="center",
                       va="center", fontsize=8.3, color=C_MEMORY, fontweight="bold", zorder=4)
            else:
                ax.text(ram_x0 + ram_w / 2, ry, row, ha="center", va="center",
                       fontsize=8.3, color="#999999", zorder=4)
        # activation output
        ax.annotate("", xy=(act_x, yc), xytext=(ram_x0 + ram_w, yc),
                   arrowprops=dict(arrowstyle="-|>", color=C_MEMORY, lw=1.2), zorder=2)
        act_circ = plt.Circle((act_x + 0.28, yc), 0.24, facecolor="white",
                             edgecolor=C_MEMORY, linewidth=1.4, zorder=3)
        ax.add_patch(act_circ)
        ax.text(act_x + 0.28, yc, "1", ha="center", va="center", fontsize=12,
               fontweight="bold", color=C_MEMORY, zorder=4)

    ax.text((classA_x0 + classA_x1) / 2, classA_y0 + 0.28,
           r"Score A  =  1 + 1 + 1  =  $\mathbf{3}$", ha="center", va="center",
           fontsize=13, zorder=3)

    # simplified sibling discriminators B and C
    sib_y1 = classA_y0 - 0.55
    sib_h = 0.62
    sib_y0 = sib_y1 - sib_h
    sib_w = (classA_x1 - classA_x0 - 0.3) / 2
    for k, (label, score) in enumerate([("Class B discriminator", 1), ("Class C discriminator", 2)]):
        sx0 = classA_x0 + k * (sib_w + 0.3)
        rect = plt.Rectangle((sx0, sib_y0), sib_w, sib_h, facecolor="#f2f2f0",
                            edgecolor="#999999", linewidth=1.1,
                            linestyle="--", zorder=1)
        ax.add_patch(rect)
        ax.text(sx0 + sib_w / 2, sib_y0 + sib_h / 2 + 0.14, label, ha="center",
               va="center", fontsize=10.5, color="#555555", zorder=3)
        ax.text(sx0 + sib_w / 2, sib_y0 + sib_h / 2 - 0.16, f"Score = {score}",
               ha="center", va="center", fontsize=10.5, color="#555555", zorder=3)
    ax.text((classA_x0 + classA_x1) / 2, sib_y1 + 0.10,
           "every class has its own discriminator — same RAM-node structure",
           ha="center", va="bottom", fontsize=9.5, style="italic", color="#666666", zorder=3)

    # ================= stage 4: response and classification =================
    resp_x0 = classA_x1 + 0.85
    resp_x1 = fig_w - 0.35
    scores = [("Class A", 3, True), ("Class B", 1, False), ("Class C", 2, False)]
    max_score = 3
    bar_max_w = resp_x1 - resp_x0 - 1.7
    bar_h = 0.42
    bar_gap = 0.55
    bars_top = classA_y1 - 0.35
    for i, (name, sc, is_winner) in enumerate(scores):
        yc = bars_top - i * (bar_h + bar_gap)
        ax.text(resp_x0, yc, name, ha="left", va="center", fontsize=12,
               fontweight=("bold" if is_winner else "normal"), zorder=3)
        bar_w = bar_max_w * sc / max_score
        bx0 = resp_x0 + 1.5
        rect = plt.Rectangle((bx0, yc - bar_h / 2), bar_w, bar_h,
                            facecolor=(C_SCORE if is_winner else "#d9d9d9"),
                            edgecolor="none", zorder=3)
        ax.add_patch(rect)
        ax.text(bx0 + bar_w + 0.12, yc, str(sc), ha="left", va="center", fontsize=12,
               fontweight="bold", color=(C_SCORE if is_winner else "#666666"), zorder=4)

    pred_y = bars_top - 3 * (bar_h + bar_gap) + 0.15
    ax.text((resp_x0 + resp_x1) / 2, pred_y, "Prediction: Class A", ha="center",
           va="center", fontsize=15, fontweight="bold", color=C_SCORE, zorder=3,
           bbox=dict(facecolor="#fdf1ea", edgecolor=C_SCORE, linewidth=1.4,
                    boxstyle="round,pad=0.35"))

    ax.text((resp_x0 + resp_x1) / 2, pred_y - 0.75,
           r"$S_c(x) = \sum_r A_{c,r}(x)$", ha="center", va="center", fontsize=13.5, zorder=3)
    ax.text((resp_x0 + resp_x1) / 2, pred_y - 1.12, "class score = sum of RAM responses",
           ha="center", va="center", fontsize=10, color="#555555", zorder=3)

    # ================= footer callout: training vs inference =================
    footer_y1 = sib_y0 - 0.45
    footer_y0 = max(0.18, footer_y1 - 1.35)
    footer = plt.Rectangle((0.3, footer_y0), fig_w - 0.6, footer_y1 - footer_y0,
                          facecolor="#f4f6f4", edgecolor="#bbbbbb", linewidth=1.0,
                          zorder=1)
    ax.add_patch(footer)
    fy_top = footer_y1 - 0.24
    ax.text(1.3, fy_top, "TRAINING", ha="left", va="top", fontsize=11.5,
           fontweight="bold", color=C_MEMORY, zorder=3)
    ax.text(1.3, fy_top - 0.32, "observed address → store / increment memory",
           ha="left", va="top", fontsize=10.5, zorder=3)
    ax.text(6.6, fy_top, "INFERENCE", ha="left", va="top", fontsize=11.5,
           fontweight="bold", color=C_INPUT, zorder=3)
    ax.text(6.6, fy_top - 0.32, "address → RAM response → aggregate score",
           ha="left", va="top", fontsize=10.5, zorder=3)
    ax.text(fig_w / 2, footer_y0 + 0.35,
           "Learning stores observed binary addresses in RAM nodes — "
           "no gradient descent, no learned real-valued weights",
           ha="center", va="center", fontsize=10.8, style="italic",
           color="#333333", zorder=3)

    out_stem = figures_dir / "wisard_explainer"
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    svg = out_stem.with_suffix(".svg")
    png = out_stem.with_suffix(".png")
    pdf = out_stem.with_suffix(".pdf")
    fig.savefig(svg, bbox_inches=None)
    fig.savefig(png, bbox_inches=None)
    fig.savefig(pdf, bbox_inches=None)
    plt.close(fig)
    return [svg, png, pdf]


# --------------------------------------------------------------------------
# Poster summary text
# --------------------------------------------------------------------------
SUMMARY_TEXT = """\
We built a real 16-variable RAM-selection QUBO from a trained QUBO-WiSARD classifier \
(Letter Recognition, Gaussian-thermometer encoding, class A) and converted it exactly \
to a 16-qubit Ising Hamiltonian (16 linear and 120 quadratic Pauli-Z terms), validating \
the conversion by exhaustive comparison against all 65,536 classical QUBO energies \
(max error 8.5e-14). Using an ideal Qiskit statevector simulation of QAOA at depth p=1 \
and p=2, five deterministic initializations per depth were optimized with COBYLA. Across \
restarts, QAOA concentrated probability in low-energy regions on the order of 100x \
above uniform sampling for the exact optimum, with p=2 showing a higher best-case \
concentration but greater sensitivity to initialization than p=1. The exact global \
optimum (E*=-144.025076) was already known from classical exhaustive enumeration and is \
reached by simulated annealing; this proof-of-concept does not claim quantum advantage \
or execution on physical quantum hardware.
"""


def write_summary(figures_dir: Path) -> Path:
    out = figures_dir / "poster_quantum_summary.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(SUMMARY_TEXT)
    return out


# --------------------------------------------------------------------------
# Optimizer-status inspection (read-only report, no rerun)
# --------------------------------------------------------------------------
def report_p2_optimizer_status(data: dict) -> None:
    print("p=2 optimizer status (read from saved restart JSON, not rerun):")
    for r in data["p2_summary"]["per_restart"]:
        print(f"  restart {r['restart_index']}: success={r['optimizer_success']} "
             f"status={r['optimizer_status']} nfev={r['nfev']} "
             f"message={r['optimizer_message']!r}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    plt.rcParams.update(_STYLE)
    data = load_all(args.results_dir)

    report_p2_optimizer_status(data)

    written = []
    written += fig_expected_energy(data, args.figures_dir)
    written += fig_probability_enrichment(data, args.figures_dir)
    written += fig_energy_vs_popt(data, args.figures_dir)
    written += fig_energy_spectrum(data, args.figures_dir)
    written += fig_pipeline_schematic(args.figures_dir)
    written += fig_qaoa_circuit_schematic(args.figures_dir)
    written += fig_qubo_ising_infographic(args.figures_dir)
    written += fig_qaoa_gate_level_schematic(args.figures_dir)
    written += fig_wisard_explainer(args.figures_dir)
    written.append(write_summary(args.figures_dir))

    print("\nwrote:")
    for p in written:
        print(f"  {p.relative_to(_ROOT)}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate poster/publication figures from the already-validated "
                    "QAOA proof-of-concept results. Read-only: no experiment is rerun.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, dest="results_dir")
    p.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR, dest="figures_dir")
    return p.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
