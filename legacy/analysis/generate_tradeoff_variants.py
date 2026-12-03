#!/usr/bin/env python3
"""
Gera 4 variantes do fig_tradeoff com estilos de seta diferentes.

  fig_tradeoff_vA.png  — sem setas, só labels colados ao ponto
  fig_tradeoff_vB.png  — seta com ponta (->), linha fina
  fig_tradeoff_vC.png  — cotovelo reto (angle connector)
  fig_tradeoff_vD.png  — seta preenchida moderna (fancy/filled wedge)
"""

from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "analysis"))
from utils import COLORS, FIGURES_DIR, LABELS, LINESTYLES, MARKERS, compute_summary, load_exp05_detail

_STYLE = {
    "font.family": "sans-serif", "font.size": 13,
    "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.18,
    "grid.linestyle": "--", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
}

# Posições das labels (mesmas para todas as variantes)
_ANNOT = {
    (0.9, "qubo"):   dict(xytext=(15.0, 0.689), ha="left",  va="center"),
    (0.8, "qubo"):   dict(xytext=(25.5, 0.674), ha="left",  va="center"),
    (0.6, "qubo"):   dict(xytext=(41.1, 0.670), ha="center", va="bottom"),
    (0.9, "random"): dict(xytext=( 5.5, 0.648), ha="right", va="center"),
    (0.8, "random"): dict(xytext=(14.0, 0.639), ha="center",va="top"),
    (0.6, "random"): dict(xytext=(33.5, 0.622), ha="right", va="center"),
}

# Estilos de seta para cada variante
_ARROW_STYLES = {
    "vA": None,   # sem seta
    "vB": dict(arrowstyle="->,head_width=0.25,head_length=0.12",
               color="auto", lw=0.9, alpha=0.80,
               connectionstyle="arc3,rad=0.0"),   # reta com ponta
    "vC": dict(arrowstyle="-",
               color="auto", lw=1.1, alpha=0.80,
               connectionstyle="angle,angleA=0,angleB=90,rad=3"),  # cotovelo
    "vD": dict(arrowstyle="fancy,head_width=0.35,head_length=0.25,tail_width=0.10",
               color="auto", lw=0.0, alpha=0.70,
               connectionstyle="arc3,rad=0.15"),  # wedge preenchido
}

_TITLES = {
    "vA": "Sem setas — labels colados",
    "vB": "Seta fina com ponta (→)",
    "vC": "Cotovelo reto (angle)",
    "vD": "Seta preenchida (fancy wedge)",
}


def _build_ax(ax, summary, arrow_spec):
    baseline = summary[summary["method"] == "baseline"].iloc[0]
    b_mean, b_std = float(baseline["acc_mean"]), float(baseline["acc_std"])

    all_acc = summary["acc_mean"].values
    all_std = summary["acc_std"].values
    x_max = float(summary["reduction_pct"].max()) + 3.0
    y_lo  = float((all_acc - all_std).min()) - 0.022
    y_hi  = float((all_acc + all_std).max()) + 0.026

    ax.axhline(b_mean, color=COLORS["baseline"], linestyle=":", lw=1.0, alpha=0.50, zorder=1)
    ax.axhspan(b_mean - b_std, b_mean + b_std, color=COLORS["baseline"], alpha=0.055, zorder=0)

    ax.errorbar([0], [b_mean], yerr=[b_std],
                color=COLORS["baseline"], marker=MARKERS["baseline"],
                markersize=9, linestyle="", capsize=4, capthick=1.0,
                elinewidth=1.2, label=LABELS["baseline"], zorder=6)

    # Baseline label — mesmo estilo da variante
    _add_label(ax, 0.0, b_mean, "Baseline",
               spec=dict(xytext=(4.5, b_mean + 0.016), ha="left", va="center"),
               color=COLORS["baseline"],
               arrow_spec=arrow_spec,
               conn_rad=-0.2)

    for method in ("qubo", "random"):
        sub = summary[summary["method"] == method].sort_values("reduction_pct")
        if sub.empty: continue
        xs, ys, es = sub["reduction_pct"].values, sub["acc_mean"].values, sub["acc_std"].values
        ax.errorbar(xs, ys, yerr=es,
                    color=COLORS[method], marker=MARKERS[method],
                    linestyle=LINESTYLES[method], linewidth=1.6,
                    markersize=7, capsize=4, capthick=1.0,
                    elinewidth=1.2, label=LABELS[method], zorder=4)
        for _, row in sub.iterrows():
            k = float(row["k_ratio"])
            spec = _ANNOT.get((k, method))
            if spec is None: continue
            rad = -0.25 if method == "qubo" else 0.25
            _add_label(ax, float(row["reduction_pct"]), float(row["acc_mean"]),
                       rf"$\kappa={k}$", spec, COLORS[method], arrow_spec, rad)

    ax.set_xlabel("RAM Reduction (%)", labelpad=6)
    ax.set_ylabel("Accuracy", labelpad=6)
    ax.set_xlim(-3.5, x_max)
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax.tick_params(axis="both", which="major", length=3, width=0.7)
    ax.legend(loc="lower left", framealpha=0.95, edgecolor="#cccccc",
              fontsize=9, fancybox=False, borderpad=0.7)


def _add_label(ax, x, y, text, spec, color, arrow_spec, conn_rad):
    bbox_kw = dict(boxstyle="round,pad=0.35", fc="white",
                   ec=color, alpha=0.92, linewidth=0.9)

    if arrow_spec is None:
        # Variante A: sem seta
        ax.annotate(text, xy=(x, y), xytext=spec["xytext"],
                    ha=spec["ha"], va=spec["va"],
                    fontsize=12, fontweight="semibold", color=color,
                    bbox=bbox_kw, annotation_clip=False, zorder=12)
    else:
        ap = dict(arrow_spec)  # cópia
        # substitui "auto" pela cor real
        if ap.get("color") == "auto":
            ap["color"] = color
        # para fancy arrow precisamos de fc
        if "fancy" in ap.get("arrowstyle", ""):
            ap["fc"] = color
        # adiciona connectionstyle com o rad correto desta seta
        cs = ap.pop("connectionstyle", "arc3,rad=0.0")
        if "rad=" in cs:
            cs_base = cs.split(",rad=")[0]
            cs = f"{cs_base},rad={conn_rad}"
        ap["connectionstyle"] = cs

        ax.annotate(text, xy=(x, y), xytext=spec["xytext"],
                    ha=spec["ha"], va=spec["va"],
                    fontsize=12, fontweight="semibold", color=color,
                    bbox=bbox_kw, arrowprops=ap,
                    annotation_clip=False, zorder=12)


def run():
    detail = load_exp05_detail()
    summary = compute_summary(detail)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for key, arrow_spec in _ARROW_STYLES.items():
        plt.rcParams.update(_STYLE)
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        _build_ax(ax, summary, arrow_spec)
        ax.set_title("Compression–Accuracy Trade-off", pad=10)
        plt.tight_layout()
        out = FIGURES_DIR / f"fig_tradeoff_{key}.png"
        fig.savefig(out, dpi=300)
        plt.close(fig)
        print(f"  saved: {out.relative_to(_ROOT)}")

    print("Done.")


if __name__ == "__main__":
    run()
