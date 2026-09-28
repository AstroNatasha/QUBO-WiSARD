#!/usr/bin/env python3
"""
Final protocol-decision report for QUBO-WiSARD.

Synthesizes ALL completed experiments (no new runs, nothing modified):
    experiments/encoding/results_summary.csv                 (image protocol)
    experiments/tabular_T15_a20, tabular_T20_a20             (tabular T sweep)
    experiments/tabular_T15_vs_T20, tabular_mechanism_analysis
    experiments/tabular_encoding_ablation_T20_a20            (encoding ablation)
    experiments/consolidated_feedback_response

Recommended protocols:
    IMAGE   : MNIST/EMNIST, binary, uniform thermometer T=3, address_size=28, SA.
    TABULAR : PenDigits/Letter/Satimage, binary, GAUSSIAN thermometer T=20,
              address_size=20, SA. (Quantile is a near-equivalent alternative.)

Outputs (experiments/final_protocol_decision/):
    protocol_decision_report.md
    final_protocol_table.csv / .tex          (paper-ready recommended protocols)
    final_recommended_results.csv / .tex     (tabular encoding comparison)
    figures/fig1..fig6.png
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ENC_SUM = ROOT / "experiments" / "encoding" / "results_summary.csv"
ABL = ROOT / "experiments" / "tabular_encoding_ablation_T20_a20" / "encoding_ablation_summary.csv"

KAPPAS = [0.6, 0.8, 0.9]
TAB_DATASETS = ["PenDigits", "LetterRecognition", "Satimage"]
REC_ENC = "gaussian"
ALT_ENC = "quantile"
ENCODINGS = ["uniform", "quantile", "gaussian"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "figure.autolayout": True,
})
C_IMG, C_TAB = "#5b5f97", "#2a9d8f"
C_FULL, C_RAND, C_QUBO = "#444444", "#d1495b", "#1f77b4"
ECOL = {"uniform": "#4c72b0", "quantile": "#dd8452", "gaussian": "#55a868"}


# --------------------------------------------------------------------------
# Assemble recommended-protocol rows (image + tabular gaussian)
# --------------------------------------------------------------------------
def image_rows():
    df = pd.read_csv(ENC_SUM)
    rows = []
    for ds in ["emnist", "mnist"]:
        r = df[(df.dataset == ds) & (df["T"] == 3) & (df["response"] == "binary")].iloc[0]
        R = int(r["n_rams"]); coup = int(r["couplers_per_class"]); full = float(r["baseline_acc"])
        opt_total = float(r["opt_time_per_seed_s"])
        for k in KAPPAS:
            q = float(r[f"qubo_acc_k{k:g}"]); rnd = float(r[f"random_acc_k{k:g}"])
            kk = max(1, int(k * R)); reduction = 100.0 * (1 - kk / R)
            rows.append(dict(domain="IMAGE", dataset=ds.upper(), encoding="Uniform",
                             T=3, address_size=28, k_ratio=k, R=R, kept=kk,
                             reduction=round(reduction, 1), full=round(full, 4),
                             random=round(rnd, 4), qubo=round(q, 4),
                             gain=round(q - rnd, 4), loss=round(full - q, 4),
                             vars=R, couplers=coup, opt_time=round(opt_total / 3, 2),
                             opt_est=True))
    return rows


def tabular_rows(encoding=REC_ENC):
    s = pd.read_csv(ABL)
    rows = []
    for ds in TAB_DATASETS:
        for k in KAPPAS:
            r = s[(s.encoding == encoding) & (s.dataset == ds) & (s.k_ratio == k)].iloc[0]
            rows.append(dict(domain="TABULAR", dataset=ds, encoding=encoding.capitalize(),
                             T=20, address_size=20, k_ratio=k,
                             R=int(r["rams_per_class"]), kept=round(float(r["rams_kept"]), 1),
                             reduction=round(float(r["ram_reduction_pct"]), 1),
                             full=round(float(r["full_acc_mean"]), 4),
                             random=round(float(r["random_acc_mean"]), 4),
                             qubo=round(float(r["qubo_acc_mean"]), 4),
                             gain=round(float(r["qubo_gain_over_random"]), 4),
                             loss=round(float(r["acc_loss_vs_full"]), 4),
                             vars=int(r["qubo_vars_per_class"]),
                             couplers=int(r["qubo_couplers_per_class"]),
                             opt_time=round(float(r["qubo_opt_time_s_mean"]), 2),
                             opt_est=False))
    return rows


def recommended_df():
    return pd.DataFrame(image_rows() + tabular_rows())


# --------------------------------------------------------------------------
# Table 1 — final_protocol_table (paper-ready recommended protocols)
# --------------------------------------------------------------------------
T1_COLS = ["domain", "dataset", "encoding", "T", "address_size", "k_ratio", "R",
           "kept", "reduction", "full", "random", "qubo", "gain", "loss", "vars",
           "couplers", "opt_time"]
T1_ALIAS = {"k_ratio": "kappa", "R": "full_rams_per_class", "kept": "kept_rams_per_class",
            "reduction": "ram_reduction_pct", "full": "full_acc", "random": "random_acc",
            "qubo": "qubo_acc", "gain": "qubo_gain_vs_random", "loss": "qubo_loss_vs_full",
            "vars": "qubo_vars_per_class", "couplers": "qubo_couplers_per_class",
            "opt_time": "opt_time_s"}


def write_table1(df):
    df[T1_COLS].rename(columns=T1_ALIAS).to_csv(HERE / "final_protocol_table.csv", index=False)
    lines = [
        r"% Final recommended QUBO-WiSARD protocols (IMAGE + TABULAR). Auto-generated.",
        r"% Requires \usepackage{booktabs}",
        # cas-sc is a single-column class, so table* (a two-column float) has no
        # second column to span; it only makes the float top-only and defers it.
        r"\begin{table}[t]", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Final recommended QUBO-WiSARD protocols. \textbf{Image}: "
        r"MNIST/EMNIST, binary, uniform thermometer $T{=}3$, $a{=}28$. "
        r"\textbf{Tabular}: PenDigits/Letter/Satimage, binary, \emph{Gaussian} "
        r"thermometer $T{=}20$, $a{=}20$. Accuracy is mean over 5 seeds "
        r"(image: encoding sweep). Gain $=$ QUBO$-$Random, Loss $=$ Full$-$QUBO. "
        r"Per-seed optimisation times are in Table~\ref{tab:opt-cost}.}",
        r"\label{tab:final-protocol}",
        r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
        r"Dom. & Dataset & $\kappa$ & $R$ & Kept & Red.\% & "
        r"Full & Rand & QUBO & Gain & Loss & Coup. \\", r"\midrule",
    ]
    pdom = pds = None
    for _, r in df.iterrows():
        if pdom is not None and r["domain"] != pdom:
            lines.append(r"\midrule")
        dom = r["domain"] if r["domain"] != pdom else ""
        ds = r["dataset"].replace("_", r"\_") if r["dataset"] != pds else ""
        pdom, pds = r["domain"], r["dataset"]
        gain = f"{r['gain']:+.4f}"
        if r["gain"] > 0:
            gain = rf"\textbf{{{gain}}}"
        ot = f"{r['opt_time']:.1f}" + (r"$^\dagger$" if r["opt_est"] else "")
        lines.append(
            f"{dom} & {ds} & "
            f"{r['k_ratio']:.1f} & {r['R']} & {r['kept']} & {r['reduction']:.1f} & "
            f"{r['full']:.4f} & {r['random']:.4f} & {r['qubo']:.4f} & {gain} & "
            f"{r['loss']:+.4f} & {r['couplers']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (HERE / "final_protocol_table.tex").write_text("\n".join(lines))


# --------------------------------------------------------------------------
# Table 2 — final_recommended_results (tabular encoding comparison, mean over kappa)
# --------------------------------------------------------------------------
def encoding_comparison_df():
    s = pd.read_csv(ABL)
    rows = []
    for ds in TAB_DATASETS:
        for enc in ENCODINGS:
            g = s[(s.encoding == enc) & (s.dataset == ds)]
            rows.append(dict(
                dataset=ds, encoding=enc,
                full_acc=round(g["full_acc_mean"].mean(), 4),
                qubo_acc=round(g["qubo_acc_mean"].mean(), 4),
                random_acc=round(g["random_acc_mean"].mean(), 4),
                qubo_gain_vs_random=round(g["qubo_gain_over_random"].mean(), 4),
                qubo_loss_vs_full=round(g["acc_loss_vs_full"].mean(), 4),
                qubo_vars_per_class=int(g["qubo_vars_per_class"].iloc[0]),
                qubo_couplers_per_class=int(g["qubo_couplers_per_class"].iloc[0])))
    return pd.DataFrame(rows)


def write_table2(df):
    df.to_csv(HERE / "final_recommended_results.csv", index=False)
    lines = [
        r"% Tabular encoding comparison (mean over kappa, T=20, a=20). Auto-generated.",
        r"% Requires \usepackage{booktabs}",
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Tabular thermometer-encoding comparison ($T{=}20$, $a{=}20$, mean "
        r"over $\kappa\in\{0.6,0.8,0.9\}$ and 5 seeds). QUBO variables/couplers are "
        r"identical across encodings (cost-controlled): only threshold placement "
        r"differs. Gaussian/Quantile lift Full and QUBO accuracy over Uniform while "
        r"the QUBO$-$Random gain shrinks (Random rises too).}",
        r"\label{tab:encoding-comparison}",
        r"\begin{tabular}{ll rrr rr c}", r"\toprule",
        r"Dataset & Enc. & Full & QUBO & Rand & Gain & Loss & vars/coup \\", r"\midrule",
    ]
    pds = None
    for _, r in df.iterrows():
        if pds is not None and r["dataset"] != pds:
            lines.append(r"\midrule")
        ds = r["dataset"].replace("_", r"\_") if r["dataset"] != pds else ""
        pds = r["dataset"]
        enc = rf"\textbf{{{r['encoding']}}}" if r["encoding"] == REC_ENC else r["encoding"]
        lines.append(
            f"{ds} & {enc} & {r['full_acc']:.4f} & {r['qubo_acc']:.4f} & "
            f"{r['random_acc']:.4f} & {r['qubo_gain_vs_random']:+.4f} & "
            f"{r['qubo_loss_vs_full']:+.4f} & {r['qubo_vars_per_class']}/"
            f"{r['qubo_couplers_per_class']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (HERE / "final_recommended_results.tex").write_text("\n".join(lines))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig1_accuracy(df):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    d = df[df.k_ratio == 0.8].copy()
    order = list(d["dataset"])
    x = np.arange(len(order)); w = 0.26
    ax.bar(x - w, d["full"], w, color=C_FULL, alpha=0.55, label="Full")
    ax.bar(x, d["random"], w, color=C_RAND, label="Random")
    ax.bar(x + w, d["qubo"], w, color=C_QUBO, label="QUBO")
    for i, (_, r) in enumerate(d.iterrows()):
        ax.annotate(f"{r['qubo']:.3f}", (i + w, r["qubo"]), ha="center", va="bottom", fontsize=7)
    ax.axvline(1.5, color="k", ls=":", lw=1)
    ax.text(0.5, 0.55, "IMAGE (Uniform T=3)", ha="center", color=C_IMG, fontweight="bold")
    ax.text(3, 0.55, "TABULAR (Gaussian T=20)", ha="center", color=C_TAB, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(order, fontsize=9)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test accuracy")
    ax.set_title("Final recommended protocols: Full vs Random vs QUBO (κ=0.8)")
    ax.legend(loc="upper right")
    fig.savefig(FIG / "fig1_final_accuracy.png", bbox_inches="tight")
    plt.close(fig)


def fig2_loss_vs_reduction(df):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    markers = {"EMNIST": "P", "MNIST": "X", "PenDigits": "o",
               "LetterRecognition": "s", "Satimage": "^"}
    for ds, m in markers.items():
        g = df[df.dataset == ds].sort_values("reduction")
        c = C_IMG if g.iloc[0]["domain"] == "IMAGE" else C_TAB
        ax.plot(g["reduction"], g["loss"], "-", color=c, alpha=0.35, lw=1)
        ax.scatter(g["reduction"], g["loss"], s=90, marker=m, color=c,
                   edgecolor="k", linewidth=0.5, label=f"{ds[:10]}")
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("RAM reduction (%)  — more compression →")
    ax.set_ylabel("QUBO accuracy loss vs Full  (lower = better)")
    ax.set_title("Compression vs accuracy loss, final protocols")
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(FIG / "fig2_loss_vs_reduction.png", bbox_inches="tight")
    plt.close(fig)


def fig3_gain(df):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    order = ["EMNIST", "MNIST", "PenDigits", "LetterRecognition", "Satimage"]
    x = np.arange(len(order)); w = 0.26
    shades_img = ["#9aa0c9", "#5b5f97", "#33365e"]
    shades_tab = ["#8fd0c4", "#2a9d8f", "#1c6b60"]
    for i, k in enumerate(KAPPAS):
        vals, colors = [], []
        for ds in order:
            row = df[(df.dataset == ds) & (df.k_ratio == k)].iloc[0]
            vals.append(row["gain"])
            colors.append((shades_img if row["domain"] == "IMAGE" else shades_tab)[i])
        b = ax.bar(x + (i - 1) * w, vals, w, color=colors, label=f"κ={k:.1f}")
        for bar, v in zip(b, vals):
            ax.annotate(f"{v:+.3f}", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=6,
                        xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    ax.axhline(0, color="k", lw=1); ax.axvline(1.5, color="k", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([d[:10] for d in order], fontsize=9)
    ax.set_ylabel("QUBO − Random accuracy")
    ax.set_title("QUBO gain over Random under final protocols "
                 "(blue=image, green=tabular; shade=κ)")
    ax.legend(fontsize=8)
    fig.savefig(FIG / "fig3_gain_final.png", bbox_inches="tight")
    plt.close(fig)


def fig4_encoding(cmp):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(TAB_DATASETS)); w = 0.26
    for ax, col, title in [(axes[0], "full_acc", "Full accuracy"),
                           (axes[1], "qubo_acc", "QUBO accuracy")]:
        for i, e in enumerate(ENCODINGS):
            vals = [cmp[(cmp.dataset == d) & (cmp.encoding == e)][col].iloc[0]
                    for d in TAB_DATASETS]
            b = ax.bar(x + (i - 1) * w, vals, w, color=ECOL[e], label=e)
            for bar, v in zip(b, vals):
                ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x); ax.set_xticklabels([d[:10] for d in TAB_DATASETS], fontsize=8)
        ax.set_ylim(0.7, 1.0); ax.set_title(title); ax.legend(fontsize=8)
    axes[0].set_ylabel("Accuracy (mean over κ)")
    fig.suptitle("Tabular encoding comparison: Uniform vs Quantile vs Gaussian "
                 "(same QUBO size)", y=1.03, fontsize=12)
    fig.savefig(FIG / "fig4_encoding_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig5_cost(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    protos = [("IMAGE\nUniform T=3", 84, 3486, C_IMG),
              ("TABULAR\nGaussian T=20\n(Pen/Letter)", 16, 120, C_TAB),
              ("TABULAR\nGaussian T=20\n(Satimage)", 36, 630, "#1c6b60")]
    x = np.arange(len(protos))
    ax1.bar(x, [p[1] for p in protos], color=[p[3] for p in protos])
    for xi, p in zip(x, protos):
        ax1.annotate(str(p[1]), (xi, p[1]), ha="center", va="bottom", fontsize=10)
    ax1.set_xticks(x); ax1.set_xticklabels([p[0] for p in protos], fontsize=8)
    ax1.set_ylabel("QUBO variables/class (= R)"); ax1.set_title("QUBO variables per class")
    ax2.bar(x, [p[2] for p in protos], color=[p[3] for p in protos])
    for xi, p in zip(x, protos):
        ax2.annotate(str(p[2]), (xi, p[2]), ha="center", va="bottom", fontsize=10)
    ax2.set_xticks(x); ax2.set_xticklabels([p[0] for p in protos], fontsize=8)
    ax2.set_ylabel("QUBO couplers/class"); ax2.set_title("QUBO couplers per class")
    fig.suptitle("QUBO cost under final protocols (tabular << image)", y=1.03, fontsize=12)
    fig.savefig(FIG / "fig5_cost_final.png", bbox_inches="tight")
    plt.close(fig)


def fig6_repr_vs_selection(df, cmp):
    """The conceptual figure: representation quality (Full) vs selection gain (QUBO-Random)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    # tabular encoding ablation points (per dataset,encoding averaged over kappa)
    s = pd.read_csv(ABL)
    for e in ENCODINGS:
        for d in TAB_DATASETS:
            g = s[(s.encoding == e) & (s.dataset == d)]
            fx = g["full_acc_mean"].mean(); gy = g["qubo_gain_over_random"].mean()
            ax.scatter(fx, gy, s=130, color=ECOL[e], edgecolor="k", linewidth=0.6,
                       zorder=3)
            ax.annotate(f"{d[:4]}", (fx, gy), fontsize=6.5, xytext=(4, 3),
                        textcoords="offset points")
    # trend: connect encodings within each dataset to show the negative slope
    for d in TAB_DATASETS:
        pts = [(s[(s.encoding == e) & (s.dataset == d)]["full_acc_mean"].mean(),
                s[(s.encoding == e) & (s.dataset == d)]["qubo_gain_over_random"].mean())
               for e in ENCODINGS]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color="gray",
                alpha=0.4, lw=1, zorder=1)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", ls="", color=ECOL[e], label=e) for e in ENCODINGS]
    ax.legend(handles=handles, title="encoding", fontsize=9)
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("Representation quality  →  Full WiSARD accuracy")
    ax.set_ylabel("Selection gain  →  QUBO − Random accuracy")
    ax.set_title("Representation quality vs selection gain (tabular, T=20)\n"
                 "better representation ⇒ higher Full, but smaller QUBO−Random gap")
    fig.savefig(FIG / "fig6_representation_vs_selection.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def write_report(df, cmp):
    img = df[df.domain == "IMAGE"]
    tab = df[df.domain == "TABULAR"]
    em8 = df[(df.dataset == "EMNIST") & (df.k_ratio == 0.8)].iloc[0]
    lr6 = df[(df.dataset == "LetterRecognition") & (df.k_ratio == 0.6)].iloc[0]
    tab_beats = int((tab["gain"] > 0).sum())
    # encoding means
    em = cmp.groupby("encoding")[["full_acc", "qubo_acc", "qubo_gain_vs_random"]].mean()

    L = []
    L.append("# QUBO-WiSARD — Final Protocol Decision")
    L.append("")
    L.append("*Synthesizes every completed QUBO-WiSARD experiment into a single "
             "recommendation. No new experiments were run; no existing results were "
             "modified.*")
    L.append("")
    L.append("## TL;DR")
    L.append("")
    L.append("- **Image protocol:** MNIST/EMNIST · binary · uniform thermometer "
             "**T=3, address_size=28** · sparse · SA (dwave-neal). Unchanged.")
    L.append("- **Tabular protocol:** PenDigits/Letter/Satimage · binary · "
             "**Gaussian thermometer T=20, address_size=20** · sparse · SA. "
             "(Quantile is a near-equivalent alternative.)")
    L.append("- **QUBO-WiSARD is a structural *compression* method, not an "
             "accuracy-improvement method over Full WiSARD.** The correct benchmark "
             "is **QUBO vs Random at a fixed RAM budget**, where QUBO wins in "
             f"**{tab_beats}/9** tabular settings.")
    L.append("")
    L.append("---")
    L.append("")
    # 1
    L.append("## 1. Recommended IMAGE protocol")
    L.append("")
    L.append("MNIST, EMNIST Digits · binary response · uniform thermometer T=3 · "
             "address_size=28 · sparse backend · simulated annealing (dwave-neal, "
             "500 reads × 2000 sweeps).")
    L.append("")
    L.append("| Dataset | Full | QUBO κ0.8 | Random κ0.8 | R | Kept κ0.8 | Red.% | "
             "Loss vs Full | Gain vs Random | vars/coup | opt s/seed |")
    L.append("|---|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|")
    for _, r in img[img.k_ratio == 0.8].iterrows():
        L.append(f"| {r['dataset']} | {r['full']:.4f} | {r['qubo']:.4f} | "
                 f"{r['random']:.4f} | {r['R']} | {r['kept']} | {r['reduction']:.1f}% | "
                 f"{r['loss']:+.4f} | {r['gain']:+.4f} | {r['vars']}/{r['couplers']} | "
                 f"{r['opt_time']:.1f}† |")
    L.append("")
    L.append("(† image opt time estimated as per-seed total / 3 κ; the encoding "
             "sweep logged only per-seed totals.) The strongest image result is "
             f"**EMNIST κ=0.8: Full {em8['full']:.4f}, QUBO {em8['qubo']:.4f}** "
             f"(Random {em8['random']:.4f}) at ~{em8['reduction']:.0f}% RAM "
             "reduction — QUBO holds near-full accuracy while removing ~1 in 5 RAMs.")
    L.append("")
    # 2
    L.append("## 2. Recommended TABULAR protocol")
    L.append("")
    L.append("PenDigits, Letter Recognition, Satimage · binary response · "
             "**Gaussian thermometer T=20** · address_size=20 · sparse backend · "
             "simulated annealing (dwave-neal). **Quantile is a near-equivalent "
             "alternative** (within ~0.002 mean QUBO accuracy).")
    L.append("")
    L.append("Why this protocol, from the evidence:")
    L.append("")
    L.append("- **T=20 improves representation over T=15** — a finer thermometer "
             "gives each RAM a more informative address; Full accuracy rose 9/9 "
             "cells (mean +0.019), QUBO 9/9 (mean +0.027). "
             "(`tabular_T15_vs_T20`, `tabular_mechanism_analysis`.)")
    L.append("- **Gaussian/Quantile improve representation over Uniform at fixed "
             "QUBO size** — placing thresholds where the data actually lies "
             f"lifts mean Full {em.loc['uniform','full_acc']:.3f}→"
             f"{em.loc['gaussian','full_acc']:.3f} and mean QUBO "
             f"{em.loc['uniform','qubo_acc']:.3f}→{em.loc['gaussian','qubo_acc']:.3f}, "
             "with a **+0.10 jump on Letter Recognition** — all at identical "
             "d_eff/R/vars/couplers. (`tabular_encoding_ablation_T20_a20`.)")
    L.append(f"- **Gaussian gives the best mean QUBO accuracy** "
             f"({em.loc['gaussian','qubo_acc']:.4f}), a hair above Quantile "
             f"({em.loc['quantile','qubo_acc']:.4f}) and well above Uniform "
             f"({em.loc['uniform','qubo_acc']:.4f}).")
    L.append(f"- **QUBO still beats Random in {tab_beats}/9 tabular settings** under "
             "the recommended protocol (only the saturated Satimage κ=0.9 cell is "
             "neutral).")
    L.append("- **The QUBO−Random gap shrinks under better encodings** — because a "
             "richer representation lifts Random too, mean gain falls "
             f"{em.loc['uniform','qubo_gain_vs_random']:+.4f} (Uniform) → "
             f"{em.loc['gaussian','qubo_gain_vs_random']:+.4f} (Gaussian). This is a "
             "feature, not a bug (see §3).")
    L.append("")
    L.append(f"Strongest tabular result: **Letter Recognition** — with Gaussian, "
             f"Full {lr6['full']:.3f} and QUBO {lr6['qubo']:.3f} at κ=0.6; and under "
             "Uniform it is where QUBO's *selection* advantage over Random is "
             "largest (+0.083). Either way, Letter is the clearest tabular signal.")
    L.append("")
    # 3
    L.append("## 3. Representation quality vs selection quality")
    L.append("")
    L.append("These are **four different measurements** and must not be conflated:")
    L.append("")
    L.append("| Metric | What it measures |")
    L.append("|---|---|")
    L.append("| **Full accuracy** | *Representation quality* of the WiSARD encoding (no compression) |")
    L.append("| **QUBO gain over Random** | *Selection quality* — informed vs random choice at the **same** RAM budget |")
    L.append("| **QUBO loss vs Full** | *Compression damage* — accuracy given up to compress |")
    L.append("| **RAM reduction** | *Structural compression* — fraction of RAMs removed |")
    L.append("")
    L.append("The encoding ablation makes the key point concrete: **a better "
             "representation raises Full and QUBO accuracy while *lowering* the "
             "QUBO−Random gain.** Going Uniform→Gaussian, mean Full "
             f"{em.loc['uniform','full_acc']:.3f}→{em.loc['gaussian','full_acc']:.3f} "
             f"and mean QUBO {em.loc['uniform','qubo_acc']:.3f}→"
             f"{em.loc['gaussian','qubo_acc']:.3f} both rise, yet mean gain "
             f"{em.loc['uniform','qubo_gain_vs_random']:+.4f}→"
             f"{em.loc['gaussian','qubo_gain_vs_random']:+.4f} falls. The reason: a "
             "good representation makes *every* RAM informative, so even a random "
             "subset classifies well — the **headroom (Full−Random) that selection "
             "can exploit shrinks.** Selection quality (QUBO's ability to recover "
             "that headroom) is undiminished; there is simply less headroom left. "
             "**Conclusion: judge an encoding by absolute Full/QUBO accuracy, and "
             "judge the QUBO selector by its gain over Random at fixed budget — "
             "never mix the two.**")
    L.append("")
    # 4 tables pointer
    L.append("## 4. Recommended result tables")
    L.append("")
    L.append("- **[`final_protocol_table.csv`](final_protocol_table.csv) / "
             "[`.tex`](final_protocol_table.tex)** — paper-ready recommended "
             "protocols (image Uniform T=3 + tabular Gaussian T=20), all columns.")
    L.append("- **[`final_recommended_results.csv`](final_recommended_results.csv) / "
             "[`.tex`](final_recommended_results.tex)** — tabular encoding "
             "comparison (Uniform vs Quantile vs Gaussian, mean over κ).")
    L.append("")
    L.append("Encoding comparison (mean over κ and seeds):")
    L.append("")
    L.append("| Encoding | mean Full | mean QUBO | mean Random | mean gain vs Random |")
    L.append("|---|--:|--:|--:|--:|")
    for e in ENCODINGS:
        g = cmp[cmp.encoding == e]
        L.append(f"| {e}{' **(rec.)**' if e==REC_ENC else ''} | {g['full_acc'].mean():.4f} | "
                 f"{g['qubo_acc'].mean():.4f} | {g['random_acc'].mean():.4f} | "
                 f"{g['qubo_gain_vs_random'].mean():+.4f} |")
    L.append("")
    # 5 figures
    L.append("## 5. Figures")
    L.append("")
    for f, d in [("fig1_final_accuracy", "Full vs Random vs QUBO under final protocols (κ=0.8)"),
                 ("fig2_loss_vs_reduction", "RAM reduction vs QUBO loss vs Full"),
                 ("fig3_gain_final", "QUBO gain over Random under final protocols"),
                 ("fig4_encoding_comparison", "Tabular encoding: Uniform vs Quantile vs Gaussian"),
                 ("fig5_cost_final", "QUBO cost (vars/couplers) under final protocols"),
                 ("fig6_representation_vs_selection", "Representation quality vs selection gain")]:
        L.append(f"- `figures/{f}.png` — {d}")
    L.append("")
    # 6 interpretation
    L.append("## 6. Final interpretation (for the paper)")
    L.append("")
    L.append("- **QUBO-WiSARD is not primarily an accuracy-improvement method over "
             "Full WiSARD.** Against the uncompressed model it shows a small "
             "*loss*, not a gain. Its purpose is elsewhere.")
    L.append("- **It is a structural compression method** — it removes RAM nodes "
             "(20–43% here) while retaining most accuracy.")
    L.append("- **The correct comparison is QUBO vs Random at a fixed RAM budget.** "
             "On that axis QUBO wins consistently (8/9 tabular, and on every image "
             "cell), which is the real claim.")
    L.append("- **The best encodings improve all three methods and thereby reduce "
             "selection headroom** — a better representation lifts Random toward "
             "Full, so QUBO's *relative* edge narrows even as absolute accuracy "
             "rises. Representation and selection are orthogonal wins.")
    L.append("- **QUBO is most useful when compression is aggressive (low κ) or the "
             "task is difficult** (many classes, e.g. Letter Recognition) — exactly "
             "where headroom is largest.")
    L.append("- **Different input domains need different WiSARD encodings** — the "
             "784-pixel image config (T=3, a=28) collapses on 16–36-feature tabular "
             "data; tabular needs high-resolution, data-adaptive thermometers "
             "(Gaussian T=20, a=20).")
    L.append("")
    # 7 next steps
    L.append("## 7. Remaining next steps (not run here)")
    L.append("")
    L.append("1. **Decide Gaussian vs Quantile as the tabular default** — they are "
             "within noise; Gaussian is marginally best on mean QUBO accuracy, "
             "Quantile is fully distribution-free. A one-line choice for the team.")
    L.append("2. **Optionally test image encoding alternatives** — only if a richer "
             "image front-end is deemed relevant; current image results are final.")
    L.append("3. **Add more datasets only after the protocol is fixed** — avoid "
             "moving the target mid-benchmark.")
    L.append("4. **Consider hardware-oriented QUBO/Ising experiments later** — map "
             "the (small) tabular QUBOs to annealing hardware / SQA.")
    L.append("5. **Prepare final paper figures/tables once protocols are frozen** — "
             "the tables/figures here are the starting point.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Synthesis only — "
             "no experiments rerun, no results modified.*")
    (HERE / "protocol_decision_report.md").write_text("\n".join(L))
    return em, em8, lr6, tab_beats


# --------------------------------------------------------------------------
def main():
    df = recommended_df()
    cmp = encoding_comparison_df()
    write_table1(df)
    write_table2(cmp)
    fig1_accuracy(df); fig2_loss_vs_reduction(df); fig3_gain(df)
    fig4_encoding(cmp); fig5_cost(df); fig6_repr_vs_selection(df, cmp)
    em, em8, lr6, tab_beats = write_report(df, cmp)

    print("\n=== FINAL RECOMMENDED PROTOCOL ROWS (κ=0.8) ===")
    print(df[df.k_ratio == 0.8][["domain", "dataset", "encoding", "T", "address_size",
          "R", "reduction", "full", "random", "qubo", "gain", "loss"]].to_string(index=False))
    print("\n=== TABULAR ENCODING COMPARISON (mean over κ) ===")
    print(cmp.to_string(index=False))

    print("\n1. Recommended IMAGE protocol: MNIST/EMNIST · binary · uniform "
          "thermometer T=3 · address_size=28 · sparse · SA (dwave-neal).")
    print("2. Recommended TABULAR protocol: PenDigits/Letter/Satimage · binary · "
          "GAUSSIAN thermometer T=20 · address_size=20 · sparse · SA "
          "(Quantile near-equivalent).")
    print(f"3. Strongest IMAGE result: EMNIST κ=0.8 — Full {em8['full']:.4f}, "
          f"QUBO {em8['qubo']:.4f} (Random {em8['random']:.4f}), "
          f"{em8['reduction']:.0f}% RAM reduction.")
    print(f"4. Strongest TABULAR result: Letter Recognition (Gaussian T=20) — "
          f"Full {lr6['full']:.3f}, QUBO {lr6['qubo']:.3f} at κ=0.6; largest "
          f"selection gain over Random under Uniform (+0.083).")
    print("5. Main methodological conclusion: QUBO-WiSARD is a structural "
          "COMPRESSION method; benchmark it as QUBO vs Random at fixed RAM budget "
          f"(wins {tab_beats}/9 tabular). Better encodings raise all methods and "
          "shrink the QUBO−Random gap — representation and selection are separate axes.")
    print("6. Generated files:")
    for f in ["protocol_decision_report.md", "final_protocol_table.csv",
              "final_protocol_table.tex", "final_recommended_results.csv",
              "final_recommended_results.tex",
              "figures/fig1_final_accuracy.png", "figures/fig2_loss_vs_reduction.png",
              "figures/fig3_gain_final.png", "figures/fig4_encoding_comparison.png",
              "figures/fig5_cost_final.png", "figures/fig6_representation_vs_selection.png"]:
        print(f"   experiments/final_protocol_decision/{f}")
    print("7. Caveats: image per-κ opt time is ESTIMATED (per-seed total / 3); "
          "image accuracies come from the encoding sweep (T-sweep at a=28), tabular "
          "from the encoding ablation — both binary/SA but different runs; n=5 "
          "means two-sided p<0.05 is unreachable (lead with effect size/consistency).")


if __name__ == "__main__":
    main()
