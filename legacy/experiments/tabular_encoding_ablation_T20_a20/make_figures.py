#!/usr/bin/env python3
"""
Figures for the tabular encoding ablation (uniform/quantile/gaussian, T=20, a=20).
Reads only encoding_ablation_summary.csv and per-cell detailed CSVs. Writes to
figures/. Nothing rerun, nothing else modified.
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

ENCODINGS = ["uniform", "quantile", "gaussian"]
DATASETS = ["PenDigits", "LetterRecognition", "Satimage"]
KAPPAS = [0.6, 0.8, 0.9]
ECOL = {"uniform": "#4c72b0", "quantile": "#dd8452", "gaussian": "#55a868"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "figure.autolayout": True,
})


def load():
    s = pd.read_csv(OUT / "encoding_ablation_summary.csv")
    det = {}
    for e in ENCODINGS:
        for d in DATASETS:
            p = OUT / e / d / "results_detailed.csv"
            if p.exists():
                det[(e, d)] = pd.read_csv(p)
    return s, det


def fig1_full(s):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(DATASETS)); w = 0.26
    full = s.drop_duplicates(["encoding", "dataset"])
    for i, e in enumerate(ENCODINGS):
        vals = [full[(full.encoding == e) & (full.dataset == d)]["full_acc_mean"].iloc[0]
                for d in DATASETS]
        stds = [full[(full.encoding == e) & (full.dataset == d)]["full_acc_std"].iloc[0]
                for d in DATASETS]
        b = ax.bar(x + (i - 1) * w, vals, w, yerr=stds, capsize=3, color=ECOL[e], label=e)
        for bar, v in zip(b, vals):
            ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(DATASETS)
    ax.set_ylabel("Full WiSARD accuracy"); ax.set_ylim(0.7, 1.0)
    ax.set_title("Full WiSARD accuracy by encoding (T=20, a=20; mean±std over 5 seeds)")
    ax.legend(title="encoding")
    fig.savefig(FIG / "fig1_full_by_encoding.png", bbox_inches="tight")
    plt.close(fig)


def fig2_qubo(s):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    x = np.arange(len(KAPPAS)); w = 0.26
    for ax, d in zip(axes, DATASETS):
        for i, e in enumerate(ENCODINGS):
            g = s[(s.encoding == e) & (s.dataset == d)].set_index("k_ratio")
            vals = [g.loc[k, "qubo_acc_mean"] for k in KAPPAS]
            errs = [g.loc[k, "qubo_acc_std"] for k in KAPPAS]
            ax.bar(x + (i - 1) * w, vals, w, yerr=errs, capsize=2, color=ECOL[e], label=e)
        ax.set_xticks(x); ax.set_xticklabels([f"{k:.1f}" for k in KAPPAS])
        ax.set_xlabel("κ"); ax.set_title(d)
        g0 = s[s.dataset == d]
        lo = g0["qubo_acc_mean"].min() - 0.03
        ax.set_ylim(max(0, lo), min(1.0, g0["qubo_acc_mean"].max() + 0.03))
        if ax is axes[0]:
            ax.set_ylabel("QUBO accuracy"); ax.legend(title="encoding", fontsize=8)
    fig.suptitle("QUBO-WiSARD accuracy by encoding, dataset and κ", y=1.03, fontsize=12)
    fig.savefig(FIG / "fig2_qubo_by_encoding.png", bbox_inches="tight")
    plt.close(fig)


def fig3_gain(s):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    x = np.arange(len(KAPPAS)); w = 0.26
    for ax, d in zip(axes, DATASETS):
        for i, e in enumerate(ENCODINGS):
            g = s[(s.encoding == e) & (s.dataset == d)].set_index("k_ratio")
            vals = [g.loc[k, "qubo_gain_over_random"] for k in KAPPAS]
            b = ax.bar(x + (i - 1) * w, vals, w, color=ECOL[e], label=e)
            for bar, v in zip(b, vals):
                ax.annotate(f"{v:+.3f}", (bar.get_x() + bar.get_width() / 2, v),
                            ha="center", va="bottom" if v >= 0 else "top", fontsize=6,
                            xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([f"{k:.1f}" for k in KAPPAS])
        ax.set_xlabel("κ"); ax.set_title(d)
        if ax is axes[0]:
            ax.set_ylabel("QUBO − Random"); ax.legend(title="encoding", fontsize=8)
    fig.suptitle("QUBO gain over Random by encoding and κ", y=1.03, fontsize=12)
    fig.savefig(FIG / "fig3_gain_by_encoding.png", bbox_inches="tight")
    plt.close(fig)


def fig4_loss_vs_reduction(s):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    markers = {"PenDigits": "o", "LetterRecognition": "s", "Satimage": "^"}
    for e in ENCODINGS:
        for d in DATASETS:
            g = s[(s.encoding == e) & (s.dataset == d)].sort_values("ram_reduction_pct")
            ax.scatter(g["ram_reduction_pct"], g["acc_loss_vs_full"], s=70,
                       marker=markers[d], color=ECOL[e], edgecolor="k", linewidth=0.4,
                       zorder=2)
            ax.plot(g["ram_reduction_pct"], g["acc_loss_vs_full"], "-", color=ECOL[e],
                    alpha=0.3, lw=1, zorder=1)
    ax.axhline(0, color="k", lw=0.8, ls=":")
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=ECOL[e], marker="s", ls="", label=e) for e in ENCODINGS]
    h += [Line2D([0], [0], color="gray", marker=m, ls="", label=d[:10])
          for d, m in markers.items()]
    ax.legend(handles=h, fontsize=8, ncol=2)
    ax.set_xlabel("RAM reduction (%)  — more compression →")
    ax.set_ylabel("QUBO accuracy loss vs Full  (lower = better)")
    ax.set_title("Accuracy loss vs compression, by encoding")
    fig.savefig(FIG / "fig4_loss_vs_reduction.png", bbox_inches="tight")
    plt.close(fig)


def fig5_cost(s, det):
    """Optimization cost by encoding — should be ~identical (cost-controlled)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    # opt time distribution per encoding (all qubo rows)
    data = []
    for e in ENCODINGS:
        vals = []
        for d in DATASETS:
            df = det[(e, d)]
            vals.extend(df[df.method == "qubo"]["qubo_opt_time_s"].dropna().values)
        data.append(vals)
    bp = ax1.boxplot(data, tick_labels=ENCODINGS, patch_artist=True, showmeans=True)
    for patch, e in zip(bp["boxes"], ENCODINGS):
        patch.set_facecolor(ECOL[e]); patch.set_alpha(0.8)
    ax1.set_ylabel("QUBO opt. time per (seed,κ) — all classes (s)")
    ax1.set_title("Optimization time by encoding\n(same solver, same QUBO size)")
    # couplers/vars per class — identical across encodings, grouped by dataset
    dd = s.drop_duplicates(["dataset"])[["dataset", "rams_per_class", "qubo_couplers_per_class"]]
    x = np.arange(len(dd)); w = 0.35
    ax2.bar(x - w / 2, dd["rams_per_class"], w, color="#4c72b0", label="vars/class (R)")
    ax2b = ax2.twinx()
    ax2b.bar(x + w / 2, dd["qubo_couplers_per_class"], w, color="#c44e52",
             label="couplers/class")
    ax2b.grid(False)
    ax2.set_xticks(x); ax2.set_xticklabels(dd["dataset"], fontsize=8)
    ax2.set_ylabel("QUBO vars/class", color="#4c72b0")
    ax2b.set_ylabel("QUBO couplers/class", color="#c44e52")
    ax2.set_title("QUBO size (identical for all 3 encodings)")
    fig.suptitle("Cost is encoding-independent by construction", y=1.03, fontsize=12)
    fig.savefig(FIG / "fig5_cost_by_encoding.png", bbox_inches="tight")
    plt.close(fig)


def fig6_heatmap(s):
    """Heatmap: mean QUBO accuracy delta vs uniform, per dataset×κ × {quantile,gaussian}."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    cells = [(d, k) for d in DATASETS for k in KAPPAS]
    ylabels = [f"{d[:8]} κ{k:.1f}" for d, k in cells]
    for ax, enc in zip(axes, ["quantile", "gaussian"]):
        mat = []
        for d, k in cells:
            u = s[(s.encoding == "uniform") & (s.dataset == d) & (s.k_ratio == k)]["qubo_acc_mean"].iloc[0]
            v = s[(s.encoding == enc) & (s.dataset == d) & (s.k_ratio == k)]["qubo_acc_mean"].iloc[0]
            mat.append([v - u])
        mat = np.array(mat)
        im = ax.imshow(mat, cmap="RdBu_r", aspect="auto",
                       vmin=-0.02, vmax=0.02)
        ax.set_yticks(range(len(cells))); ax.set_yticklabels(ylabels, fontsize=8)
        ax.set_xticks([0]); ax.set_xticklabels([f"{enc}\n− uniform"], fontsize=9)
        for i, v in enumerate(mat[:, 0]):
            ax.text(0, i, f"{v:+.3f}", ha="center", va="center", fontsize=8,
                    color="k" if abs(v) < 0.012 else "w")
        ax.set_title(f"QUBO acc: {enc} − uniform")
    fig.colorbar(im, ax=axes, label="QUBO accuracy Δ vs uniform", shrink=0.8)
    fig.suptitle("Encoding comparison (Δ QUBO accuracy vs uniform baseline)",
                 y=1.02, fontsize=12)
    fig.savefig(FIG / "fig6_encoding_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def main():
    s, det = load()
    fig1_full(s); fig2_qubo(s); fig3_gain(s)
    fig4_loss_vs_reduction(s); fig5_cost(s, det); fig6_heatmap(s)
    print("Wrote figures:")
    for p in sorted(FIG.glob("*.png")):
        print("  ", p.relative_to(OUT))


if __name__ == "__main__":
    main()
