#!/usr/bin/env python3
"""
Publication-quality figures for the tabular QUBO-WiSARD benchmark (T=15, a=20).

Reads only files produced by run_tabular.py under experiments/tabular_T15_a20/
(tabular_summary.csv + per-dataset results_detailed.csv). Writes PNGs to
experiments/tabular_T15_a20/figures/. Does NOT touch image-experiment outputs.

Figures:
  1. fig1_accuracy_by_dataset_kappa.png   Full vs Random vs QUBO accuracy
  2. fig2_qubo_gain_over_random.png        QUBO - Random gain by dataset and kappa
  3. fig3_reduction_vs_loss.png            RAM reduction vs accuracy loss
  4. fig4_optimization_time.png           QUBO optimization time by dataset
  5. fig5_qubo_size.png                    QUBO vars / couplers per class by dataset
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "figure.autolayout": True,
})

C_FULL, C_RAND, C_QUBO = "#444444", "#d1495b", "#1f77b4"
KAPPAS = [0.6, 0.8, 0.9]


def load():
    summ = pd.read_csv(OUT / "tabular_summary.csv")
    datasets = list(dict.fromkeys(summ["dataset"]))
    detailed = {}
    for d in datasets:
        p = OUT / d / "results_detailed.csv"
        if p.exists():
            detailed[d] = pd.read_csv(p)
    return summ, detailed, datasets


def fig1(summ, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 4.2),
                             sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    x = np.arange(len(KAPPAS))
    w = 0.26
    for ax, d in zip(axes, datasets):
        g = summ[summ.dataset == d].set_index("k_ratio")
        full = [g.loc[k, "full_acc_mean"] for k in KAPPAS]
        rand = [g.loc[k, "random_acc_mean"] for k in KAPPAS]
        qubo = [g.loc[k, "qubo_acc_mean"] for k in KAPPAS]
        rand_e = [g.loc[k, "random_acc_std"] for k in KAPPAS]
        qubo_e = [g.loc[k, "qubo_acc_std"] for k in KAPPAS]
        ax.axhline(np.mean(full), color=C_FULL, ls="--", lw=1.2,
                   label=f"Full WiSARD ({np.mean(full):.3f})", zorder=1)
        ax.bar(x - w, rand, w, yerr=rand_e, capsize=3, color=C_RAND,
               label="Random", zorder=2)
        ax.bar(x, qubo, w, yerr=qubo_e, capsize=3, color=C_QUBO,
               label="QUBO", zorder=2)
        ax.bar(x + w, full, w, color=C_FULL, alpha=0.35, label="Full", zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k:.1f}" for k in KAPPAS])
        ax.set_xlabel(r"$\kappa$ (target keep ratio)")
        ax.set_title(f"{d}  (R={int(g.iloc[0]['rams_per_class'])}, "
                     f"C={int(g.iloc[0]['n_classes'])})")
        lo = min(min(rand), min(qubo), np.mean(full)) - 0.03
        ax.set_ylim(max(0, lo), 1.005)
        if ax is axes[0]:
            ax.set_ylabel("Test accuracy")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("Full WiSARD vs Random vs QUBO accuracy (T=15, a=20; mean ± std over 5 seeds)",
                 y=1.02, fontsize=12)
    fig.savefig(FIG / "fig1_accuracy_by_dataset_kappa.png", bbox_inches="tight")
    plt.close(fig)


def fig2(summ, datasets):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(datasets))
    w = 0.26
    colors = ["#8ecae6", "#219ebc", "#023047"]
    for i, k in enumerate(KAPPAS):
        vals, errs = [], []
        for d in datasets:
            g = summ[(summ.dataset == d) & (summ.k_ratio == k)].iloc[0]
            vals.append(g["qubo_gain_over_random"])
            # std of gain approximated from qubo/random stds (independent)
            errs.append(np.hypot(g["qubo_acc_std"], g["random_acc_std"]))
        bars = ax.bar(x + (i - 1) * w, vals, w, yerr=errs, capsize=3,
                      color=colors[i], label=f"$\\kappa$={k:.1f}")
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:+.3f}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=8, xytext=(0, 3 if v >= 0 else -3),
                        textcoords="offset points")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("QUBO accuracy − Random accuracy")
    ax.set_title("QUBO gain over Random by dataset and $\\kappa$ (T=15, a=20)")
    ax.legend()
    fig.savefig(FIG / "fig2_qubo_gain_over_random.png", bbox_inches="tight")
    plt.close(fig)


def fig3(summ, datasets):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    markers = {"PenDigits": "o", "LetterRecognition": "s", "Satimage": "^"}
    for d in datasets:
        g = summ[summ.dataset == d].sort_values("k_ratio")
        ax.plot(g["ram_reduction_pct"], g["acc_loss_vs_full"], "-",
                color="#999", lw=1, zorder=1)
        sc = ax.scatter(g["ram_reduction_pct"], g["acc_loss_vs_full"],
                        s=90, marker=markers.get(d, "o"),
                        c=g["k_ratio"], cmap="viridis", vmin=0.55, vmax=0.95,
                        edgecolor="k", linewidth=0.6, zorder=2, label=d)
        for _, r in g.iterrows():
            ax.annotate(f"$\\kappa$={r['k_ratio']:.1f}",
                        (r["ram_reduction_pct"], r["acc_loss_vs_full"]),
                        fontsize=7, xytext=(5, 4), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("RAM reduction (%)  — more compression →")
    ax.set_ylabel("Accuracy loss vs Full WiSARD  (lower is better)")
    ax.set_title("Compression vs accuracy loss (QUBO, T=15, a=20)")
    ax.legend(title="Dataset")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("$\\kappa$")
    fig.savefig(FIG / "fig3_reduction_vs_loss.png", bbox_inches="tight")
    plt.close(fig)


def fig4(detailed, datasets):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    data, labels, Rs = [], [], []
    for d in datasets:
        df = detailed[d]
        q = df[df.method == "qubo"]["qubo_opt_time_s"].dropna()
        data.append(q.values)
        R = int(df["n_rams"].iloc[0])
        labels.append(f"{d}\n(R={R})")
        Rs.append(R)
    bp = ax.boxplot(data, tick_labels=labels, showmeans=True, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#8ecae6")
        patch.set_alpha(0.8)
    for i, arr in enumerate(data):
        ax.annotate(f"mean {np.mean(arr):.2f}s", (i + 1, np.mean(arr)),
                    fontsize=8, xytext=(8, 0), textcoords="offset points",
                    va="center")
    ax.set_ylabel("QUBO optimization time per (seed, $\\kappa$) — all classes (s)")
    ax.set_title("QUBO optimization time by dataset (SA 500×2000)")
    fig.savefig(FIG / "fig4_optimization_time.png", bbox_inches="tight")
    plt.close(fig)


def fig5(summ, datasets):
    fig, ax1 = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(datasets))
    w = 0.38
    varss, coups, Rs, Cs = [], [], [], []
    for d in datasets:
        g = summ[summ.dataset == d].iloc[0]
        varss.append(int(g["qubo_vars_per_class"]))
        coups.append(int(g["qubo_couplers_per_class"]))
        Rs.append(int(g["rams_per_class"]))
        Cs.append(int(g["n_classes"]))
    b1 = ax1.bar(x - w / 2, varss, w, color=C_QUBO, label="QUBO vars/class (= R)")
    ax1.set_ylabel("QUBO variables per class", color=C_QUBO)
    ax1.tick_params(axis="y", labelcolor=C_QUBO)
    ax2 = ax1.twinx()
    b2 = ax2.bar(x + w / 2, coups, w, color=C_RAND, label="QUBO couplers/class")
    ax2.set_ylabel("QUBO couplers per class = R(R−1)/2", color=C_RAND)
    ax2.tick_params(axis="y", labelcolor=C_RAND)
    ax2.grid(False)
    for xi, v in zip(x - w / 2, varss):
        ax1.annotate(str(v), (xi, v), ha="center", va="bottom", fontsize=9, color=C_QUBO)
    for xi, v in zip(x + w / 2, coups):
        ax2.annotate(str(v), (xi, v), ha="center", va="bottom", fontsize=9, color=C_RAND)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{d}\n(C={c})" for d, c in zip(datasets, Cs)])
    ax1.set_title("QUBO size per class by dataset (T=15, a=20)")
    lines = [b1, b2]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left")
    fig.savefig(FIG / "fig5_qubo_size.png", bbox_inches="tight")
    plt.close(fig)


def main():
    summ, detailed, datasets = load()
    fig1(summ, datasets)
    fig2(summ, datasets)
    fig3(summ, datasets)
    fig4(detailed, datasets)
    fig5(summ, datasets)
    print("Wrote figures:")
    for p in sorted(FIG.glob("*.png")):
        print("  ", p.relative_to(OUT))


if __name__ == "__main__":
    main()
