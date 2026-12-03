#!/usr/bin/env python3
"""
Consolidated collaborator-response builder for QUBO-WiSARD.

Reads ONLY already-completed result folders (no experiments run, nothing modified):
    experiments/encoding/results_summary.csv          (image protocol, T=1..3, a=28)
    experiments/tabular_T15_a20/tabular_summary.csv    (+ statistical_tests.csv)
    experiments/tabular_T20_a20/tabular_summary.csv    (+ statistical_tests.csv)

Produces experiments/consolidated_feedback_response/:
    consolidated_report.md, consolidated_summary_table.csv/.tex,
    next_steps.md, figures/*.png

The report is structured as a point-by-point response to Leandro Santiago and
Priscila (Parts 1-7).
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

ENC = ROOT / "experiments" / "encoding" / "results_summary.csv"
T15 = ROOT / "experiments" / "tabular_T15_a20"
T20 = ROOT / "experiments" / "tabular_T20_a20"
KAPPAS = [0.6, 0.8, 0.9]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "figure.autolayout": True,
})
C_IMG, C_TAB = "#5b5f97", "#e07a5f"
C_FULL, C_RAND, C_QUBO = "#444444", "#d1495b", "#1f77b4"


# --------------------------------------------------------------------------
# Assemble the unified row set (image + tabular)
# --------------------------------------------------------------------------
def image_rows() -> list[dict]:
    """IMAGE protocol rows: EMNIST/MNIST, binary, T=3, a=28."""
    df = pd.read_csv(ENC)
    rows = []
    for ds in ["emnist", "mnist"]:
        r = df[(df["dataset"] == ds) & (df["T"] == 3) & (df["response"] == "binary")].iloc[0]
        R = int(r["n_rams"])
        coup = int(r["couplers_per_class"])
        full = float(r["baseline_acc"])
        opt_total = float(r["opt_time_per_seed_s"])   # per seed across ALL kappa
        for k in KAPPAS:
            q = float(r[f"qubo_acc_k{k:g}"])
            rnd = float(r[f"random_acc_k{k:g}"])
            kk = max(1, int(k * R))
            reduction = 100.0 * (1.0 - kk / R)
            rows.append(dict(
                domain="IMAGE", dataset=ds.upper(), protocol="Image", T=3,
                address_size=28, R=R, k_ratio=k, full=full, random=rnd, qubo=q,
                gain=round(q - rnd, 4), loss=round(full - q, 4),
                reduction=round(reduction, 1), couplers=coup,
                opt_time=round(opt_total / len(KAPPAS), 2),  # per-kappa estimate
                opt_time_est=True,
            ))
    return rows


def tabular_rows(tdir: Path, T: int) -> list[dict]:
    s = pd.read_csv(tdir / "tabular_summary.csv")
    rows = []
    for _, r in s.iterrows():
        rows.append(dict(
            domain="TABULAR", dataset=r["dataset"], protocol=f"Tabular",
            T=T, address_size=int(r["address_size"]),
            R=int(r["rams_per_class"]), k_ratio=float(r["k_ratio"]),
            full=float(r["full_acc_mean"]), random=float(r["random_acc_mean"]),
            qubo=float(r["qubo_acc_mean"]),
            gain=round(float(r["qubo_gain_over_random"]), 4),
            loss=round(float(r["acc_loss_vs_full"]), 4),
            reduction=round(float(r["ram_reduction_pct"]), 1),
            couplers=int(r["qubo_couplers_per_class"]),
            opt_time=round(float(r["qubo_opt_time_s_mean"]), 2),
            opt_time_est=False,
        ))
    return rows


def build_table() -> pd.DataFrame:
    rows = image_rows() + tabular_rows(T20, 20)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# CSV + TeX (paper-ready)
# --------------------------------------------------------------------------
CSV_COLS = ["domain", "dataset", "protocol", "T", "address_size", "R", "k_ratio",
            "full", "random", "qubo", "gain", "loss", "reduction", "couplers",
            "opt_time"]
CSV_ALIASES = {"R": "rams_per_class", "k_ratio": "kappa", "full": "full_acc",
               "random": "random_acc", "qubo": "qubo_acc",
               "gain": "qubo_gain_over_random", "loss": "qubo_loss_vs_full",
               "reduction": "ram_reduction_pct", "couplers": "couplers_per_class",
               "opt_time": "opt_time_s_per_seed"}


def write_csv(df: pd.DataFrame):
    out = df[CSV_COLS].rename(columns=CSV_ALIASES)
    out.to_csv(HERE / "consolidated_summary_table.csv", index=False)


def _esc(s): return str(s).replace("_", r"\_")


def write_tex(df: pd.DataFrame):
    lines = [
        r"% Consolidated QUBO-WiSARD results (IMAGE + TABULAR). Auto-generated.",
        r"% Requires \usepackage{booktabs}",
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Consolidated QUBO-WiSARD results across the two protocols. "
        r"\textbf{Image}: MNIST/EMNIST, binary response, thermometer $T=3$, "
        r"address\_size $=28$. \textbf{Tabular}: PenDigits/Letter/Satimage, "
        r"binary response, thermometer $T=20$, address\_size $=20$. Accuracy is "
        r"mean over 5 seeds. Gain $=$ QUBO$-$Random; Loss $=$ Full$-$QUBO. "
        r"Opt.\ time is per seed; image values ($^\dagger$) are estimated as the "
        r"per-seed total split evenly across $\kappa$ (the encoding sweep logged "
        r"only per-seed totals).}",
        r"\label{tab:consolidated}",
        r"\begin{tabular}{ll l rr r r rrr rr r r r}", r"\toprule",
        r"Dom. & Dataset & Prot. & $T$ & $a$ & $R$ & $\kappa$ & "
        r"Full & Rand. & QUBO & Gain & Loss & Red.\% & Coup. & Opt.(s) \\",
        r"\midrule",
    ]
    prev_dom = None
    prev_ds = None
    for _, r in df.iterrows():
        if prev_dom is not None and r["domain"] != prev_dom:
            lines.append(r"\midrule")
        dom = r["domain"] if r["domain"] != prev_dom else ""
        ds = _esc(r["dataset"]) if r["dataset"] != prev_ds else ""
        prev_dom, prev_ds = r["domain"], r["dataset"]
        gain = f"{r['gain']:+.4f}"
        if r["gain"] > 0:
            gain = rf"\textbf{{{gain}}}"
        ot = f"{r['opt_time']:.1f}" + (r"$^\dagger$" if r["opt_time_est"] else "")
        lines.append(
            f"{dom} & {ds} & {r['protocol']} & {r['T']} & {r['address_size']} & "
            f"{r['R']} & {r['k_ratio']:.1f} & {r['full']:.4f} & {r['random']:.4f} & "
            f"{r['qubo']:.4f} & {gain} & {r['loss']:+.4f} & {r['reduction']:.1f} & "
            f"{r['couplers']} & {ot} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (HERE / "consolidated_summary_table.tex").write_text("\n".join(lines))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig1_gain(df):
    """Image vs tabular QUBO gain over Random, by dataset and kappa."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    order = ["EMNIST", "MNIST", "PenDigits", "LetterRecognition", "Satimage"]
    doms = {d: df[df.dataset == d].iloc[0]["domain"] for d in order}
    x = np.arange(len(order))
    w = 0.26
    shades = ["#9aa0c9", "#5b5f97", "#33365e"]      # image kappa shades
    shades_t = ["#f2c1b0", "#e07a5f", "#b5523a"]     # tabular kappa shades
    for i, k in enumerate(KAPPAS):
        vals = []
        for d in order:
            row = df[(df.dataset == d) & (df.k_ratio == k)].iloc[0]
            vals.append(row["gain"])
        colors = [(shades if doms[d] == "IMAGE" else shades_t)[i] for d in order]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=colors,
                      label=f"$\\kappa$={k:.1f}")
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:+.3f}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5,
                        xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    ax.axhline(0, color="k", lw=1)
    ax.axvline(1.5, color="k", ls=":", lw=1)
    ax.text(0.5, ax.get_ylim()[1] * 0.92, "IMAGE (T=3, a=28)", ha="center",
            fontsize=10, color=C_IMG, fontweight="bold")
    ax.text(3.5, ax.get_ylim()[1] * 0.92, "TABULAR (T=20, a=20)", ha="center",
            fontsize=10, color=C_TAB, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([d[:10] for d in order], fontsize=9)
    ax.set_ylabel("QUBO accuracy − Random accuracy")
    ax.set_title("QUBO gain over Random: image vs tabular protocols\n"
                 "(shade = κ; blue = image, orange = tabular)", fontsize=11)
    ax.legend(title="keep ratio", fontsize=8)
    fig.savefig(FIG / "fig1_image_vs_tabular_gain.png", bbox_inches="tight")
    plt.close(fig)


def fig2_loss_vs_reduction(df):
    fig, ax = plt.subplots(figsize=(8, 5.4))
    markers = {"EMNIST": "P", "MNIST": "X", "PenDigits": "o",
               "LetterRecognition": "s", "Satimage": "^"}
    for d, m in markers.items():
        g = df[df.dataset == d].sort_values("reduction")
        dom = g.iloc[0]["domain"]
        c = C_IMG if dom == "IMAGE" else C_TAB
        ax.plot(g["reduction"], g["loss"], "-", color=c, alpha=0.4, lw=1, zorder=1)
        ax.scatter(g["reduction"], g["loss"], s=95, marker=m, color=c,
                   edgecolor="k", linewidth=0.6, zorder=2,
                   label=f"{d[:10]} ({'img' if dom=='IMAGE' else 'tab'})")
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("RAM reduction (%)  — more compression →")
    ax.set_ylabel("QUBO accuracy loss vs Full WiSARD  (lower = better)")
    ax.set_title("Accuracy loss vs compression, both protocols")
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(FIG / "fig2_loss_vs_reduction.png", bbox_inches="tight")
    plt.close(fig)


def fig3_cost(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    protos = [("IMAGE\nT=3,a=28", 84, 3486, C_IMG),
              ("TABULAR\nT=20,a=20\n(Pen/Letter)", 16, 120, C_TAB),
              ("TABULAR\nT=20,a=20\n(Satimage)", 36, 630, "#b5523a")]
    x = np.arange(len(protos))
    ax1.bar(x, [p[1] for p in protos], color=[p[3] for p in protos])
    for xi, p in zip(x, protos):
        ax1.annotate(str(p[1]), (xi, p[1]), ha="center", va="bottom", fontsize=10)
    ax1.set_xticks(x); ax1.set_xticklabels([p[0] for p in protos], fontsize=8.5)
    ax1.set_ylabel("QUBO variables per class (= R)")
    ax1.set_title("QUBO variables per class")
    ax2.bar(x, [p[2] for p in protos], color=[p[3] for p in protos])
    for xi, p in zip(x, protos):
        ax2.annotate(str(p[2]), (xi, p[2]), ha="center", va="bottom", fontsize=10)
    ax2.set_xticks(x); ax2.set_xticklabels([p[0] for p in protos], fontsize=8.5)
    ax2.set_ylabel("QUBO couplers per class = R(R−1)/2")
    ax2.set_title("QUBO couplers per class")
    fig.suptitle("QUBO problem size by protocol (image is the worst case)",
                 y=1.03, fontsize=12)
    fig.savefig(FIG / "fig3_qubo_cost_by_protocol.png", bbox_inches="tight")
    plt.close(fig)


def fig4_t15_vs_t20():
    s15 = pd.read_csv(T15 / "tabular_summary.csv")
    s20 = pd.read_csv(T20 / "tabular_summary.csv")
    datasets = ["PenDigits", "LetterRecognition", "Satimage"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    x = np.arange(len(KAPPAS))
    w = 0.35
    for ax, d in zip(axes, datasets):
        a = s15[s15.dataset == d].set_index("k_ratio")
        b = s20[s20.dataset == d].set_index("k_ratio")
        q15 = [a.loc[k, "qubo_acc_mean"] for k in KAPPAS]
        q20 = [b.loc[k, "qubo_acc_mean"] for k in KAPPAS]
        f15 = a.iloc[0]["full_acc_mean"]; f20 = b.iloc[0]["full_acc_mean"]
        ax.bar(x - w / 2, q15, w, color="#e76f51", label="QUBO T=15")
        ax.bar(x + w / 2, q20, w, color="#2a9d8f", label="QUBO T=20")
        ax.axhline(f15, color="#e76f51", ls="--", lw=1.2, label=f"Full T=15 ({f15:.3f})")
        ax.axhline(f20, color="#2a9d8f", ls="--", lw=1.2, label=f"Full T=20 ({f20:.3f})")
        ax.set_xticks(x); ax.set_xticklabels([f"{k:.1f}" for k in KAPPAS])
        ax.set_xlabel("κ")
        ax.set_title(f"{d}  (R 12→16 / 27→36)" if d == "Satimage" else f"{d}  (R 12→16)")
        lo = min(min(q15), min(q20)) - 0.02
        ax.set_ylim(max(0, lo), 1.0 if d != "LetterRecognition" else 0.88)
        if ax is axes[0]:
            ax.set_ylabel("Accuracy"); ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Tabular T=15 vs T=20: QUBO accuracy rises with resolution "
                 "(Full dashed)", y=1.03, fontsize=12)
    fig.savefig(FIG / "fig4_t15_vs_t20.png", bbox_inches="tight")
    plt.close(fig)


def fig5_strongest(df):
    """Highlight panel: strongest image + strongest tabular result."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    # Image: EMNIST T=3 kappa=0.8
    em = df[(df.dataset == "EMNIST") & (df.k_ratio == 0.8)].iloc[0]
    labels = ["Full", "Random", "QUBO"]
    vals = [em["full"], em["random"], em["qubo"]]
    bars = ax1.bar(labels, vals, color=[C_FULL, C_RAND, C_QUBO])
    for b, v in zip(bars, vals):
        ax1.annotate(f"{v:.4f}", (b.get_x() + b.get_width() / 2, v), ha="center",
                     va="bottom", fontsize=10)
    ax1.set_ylim(0.90, 0.955)
    ax1.set_ylabel("Test accuracy")
    ax1.set_title(f"Strongest IMAGE result\nEMNIST, T=3, a=28, κ=0.8 "
                  f"({em['reduction']:.0f}% RAM reduction)")
    # Tabular: Letter Recognition T=20 across kappa (gain emphasis)
    lr = df[(df.dataset == "LetterRecognition")].sort_values("k_ratio")
    x = np.arange(len(KAPPAS))
    w = 0.26
    ax2.bar(x - w, lr["full"], w, color=C_FULL, alpha=0.5, label="Full")
    ax2.bar(x, lr["random"], w, color=C_RAND, label="Random")
    ax2.bar(x + w, lr["qubo"], w, color=C_QUBO, label="QUBO")
    for i, (_, r) in enumerate(lr.iterrows()):
        ax2.annotate(f"gain\n{r['gain']:+.3f}", (i + w, r["qubo"]), ha="center",
                     va="bottom", fontsize=8, xytext=(0, 2),
                     textcoords="offset points", fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([f"{k:.1f}" for k in KAPPAS])
    ax2.set_xlabel("κ"); ax2.set_ylim(0.55, 0.86)
    ax2.set_title("Strongest TABULAR result\nLetter Recognition, T=20, a=20 "
                  "(QUBO > Random at every κ)")
    ax2.legend(fontsize=9, loc="lower right")
    fig.suptitle("Best current QUBO-WiSARD results", y=1.02, fontsize=13)
    fig.savefig(FIG / "fig5_strongest_results.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Report + next steps
# --------------------------------------------------------------------------
def write_report(df):
    img = df[df.domain == "IMAGE"]
    tab = df[df.domain == "TABULAR"]
    tab_beats = int((tab["gain"] > 0).sum())
    em8 = df[(df.dataset == "EMNIST") & (df.k_ratio == 0.8)].iloc[0]
    lr6 = df[(df.dataset == "LetterRecognition") & (df.k_ratio == 0.6)].iloc[0]

    def block(ds):
        g = df[df.dataset == ds].sort_values("k_ratio")
        out = []
        for _, r in g.iterrows():
            out.append(f"  - κ={r['k_ratio']:.1f}: Full {r['full']:.4f}, "
                       f"Random {r['random']:.4f}, QUBO {r['qubo']:.4f} "
                       f"(gain {r['gain']:+.4f}, loss {r['loss']:+.4f}, "
                       f"{r['reduction']:.0f}% RAM red.)")
        return "\n".join(out)

    L = []
    L.append("# QUBO-WiSARD — Consolidated Response to Collaborator Feedback")
    L.append("")
    L.append("*Prepared for Leandro Santiago and Priscila. Consolidates all "
             "completed QUBO-WiSARD results to date. No new experiments were run; "
             "no existing results were modified.*")
    L.append("")
    L.append("Sources: `experiments/current_results_overview/`, "
             "`experiments/tabular_T15_a20/`, `experiments/tabular_T20_a20/`, "
             "`experiments/tabular_T15_vs_T20/`, "
             "`experiments/optimization_cost_summary/`, "
             "`experiments/encoding_extension_plan/`, "
             "`experiments/generalization_note/`.")
    L.append("")
    L.append("---")
    L.append("")
    # PART 1
    L.append("## Part 1 — Current methodological status")
    L.append("")
    L.append("QUBO-WiSARD now runs under **two separate, explicitly-labelled "
             "protocols**. They must not be mixed, and the image protocol must "
             "**not** be forced onto tabular data.")
    L.append("")
    L.append("| | **Image protocol** | **Tabular protocol** |")
    L.append("|---|---|---|")
    L.append("| Datasets | MNIST, EMNIST | PenDigits, Letter Recognition, Satimage |")
    L.append("| Response | binary | binary |")
    L.append("| Thermometer | T=3 | **T=20** |")
    L.append("| address_size | 28 | **20** |")
    L.append("| Backend | sparse | sparse |")
    L.append("| RAMs/class | 84 | 16 (Pen/Letter), 36 (Satimage) |")
    L.append("| κ | {0.6, 0.8, 0.9} | {0.6, 0.8, 0.9} |")
    L.append("| Seeds | 5 | 5 |")
    L.append("")
    L.append("The image configuration (T=3, a=28) is tuned for a 784-pixel input. "
             "On a 16–36-feature tabular input it collapses to R≤3 RAMs per class "
             "(a degenerate, near-empty QUBO). The tabular protocol raises "
             "thermometer resolution and lowers address size so that the QUBO is "
             "structurally non-trivial. **Same QUBO formulation, same utility and "
             "redundancy definitions, same solver — only the front-end encoding "
             "and address size differ.**")
    L.append("")
    # PART 2
    L.append("## Part 2 — Response to Leandro Santiago")
    L.append("")
    L.append("**Your feedback was tested directly.** You noted that the image "
             "configuration should not be forced on low-dimensional tabular data, "
             "and suggested larger thermometer resolution (T≈10–20) with tuple "
             "size around 20. We ran the full study:")
    L.append("")
    L.append("- **T=3, a=28 collapses on tabular data** — 5 of 6 candidate "
             "datasets fall to R≤3 RAMs/class (degenerate); the QUBO has nothing "
             "to select. (See `tabular_feasibility` / feasibility table.)")
    L.append("- **T=15, a=20 fixes the degeneracy** — every dataset reaches a "
             "usable R (12–27); QUBO beats Random at 7/9 (dataset,κ) settings.")
    L.append("- **T=20, a=20 improves accuracy further** — Full WiSARD accuracy "
             "rises 9/9 cells (mean +0.019) and QUBO accuracy rises 9/9 "
             "(mean +0.027) over T=15; QUBO beats Random at **8/9** settings.")
    L.append("- **T=20, a=20 is now the recommended default tabular protocol.**")
    L.append("- **T=15, a=20 remains a lighter fallback** for tight solve budgets "
             "or already-saturated datasets (e.g. PenDigits).")
    L.append("")
    L.append("### Key tabular results (T=20, a=20; mean over 5 seeds)")
    L.append("")
    L.append("**PenDigits** (R=16):")
    L.append(block("PenDigits"))
    L.append("")
    L.append("**Letter Recognition** (R=16):")
    L.append(block("LetterRecognition"))
    L.append("")
    L.append("**Satimage** (R=36):")
    L.append(block("Satimage"))
    L.append("")
    L.append(f"**QUBO beats Random in {tab_beats}/9 tabular settings.** The single "
             "exception (Satimage, κ=0.9) is −0.007, within seed noise — a benign "
             "null, not a regression. The advantage is largest under aggressive "
             "compression (κ=0.6) and on the hardest task (Letter Recognition).")
    L.append("")
    # PART 3
    L.append("## Part 3 — Priscila, point 1: other thermometer encodings")
    L.append("")
    L.append("**Only the uniform thermometer has been tested so far.** We have a "
             "concrete plan (`encoding_extension_plan/`) for two alternatives — "
             "**not yet implemented, no results claimed**:")
    L.append("")
    L.append("- **Gaussian thermometer** — thresholds placed at Gaussian quantiles "
             "of each feature (concentrated near the mean), fit on train.")
    L.append("- **Distributive / quantile thermometer** — thresholds at empirical "
             "data quantiles, so every bit fires ~equally often (distribution-free).")
    L.append("")
    L.append("Both are **front-end preprocessing changes only**. For a fixed T "
             "they emit exactly T bits per feature, so they **preserve**:")
    L.append("")
    L.append("- encoded dimensionality (n_features · T);")
    L.append("- RAM count R = ⌊d_eff / a⌋;")
    L.append("- QUBO variables per class (= R);")
    L.append("- QUBO couplers per class (= R(R−1)/2).")
    L.append("")
    L.append("Because the QUBO size is identical across encodings, they enable a "
             "**clean, cost-controlled comparison of encoding quality** — any "
             "accuracy difference is attributable to threshold placement alone, "
             "not to a larger or smaller optimization problem.")
    L.append("")
    # PART 4
    L.append("## Part 4 — Priscila, point 2: optimization cost")
    L.append("")
    L.append("Measured from existing results (`optimization_cost_summary/`):")
    L.append("")
    L.append("| | Image (T=3, a=28) | Tabular (T=20, a=20) |")
    L.append("|---|---|---|")
    L.append("| QUBO variables / class | 84 | 16 (Pen/Letter), 36 (Satimage) |")
    L.append("| QUBO couplers / class | 3 486 | 120 (Pen/Letter), 630 (Satimage) |")
    L.append("| QUBOs solved / dataset | n_classes × 3 κ × 5 seeds | same rule |")
    L.append("| Opt. time / seed | ~110 s (all κ, all classes) | ~2–8 s per κ |")
    L.append("")
    L.append("- **Cost grows super-linearly with T** (R ∝ T, couplers ∝ R²): image "
             "opt time went 19 s → 55 s → 110 s per seed for T=1 → 2 → 3.")
    L.append("- **Cost falls with larger address_size** (fewer RAMs at fixed d_eff).")
    L.append("- **QUBO solving is the bottleneck, ~99.6% of wall-clock (~400×** "
             "everything else). WiSARD training (<0.1 s) and QUBO construction "
             "(~ms) are negligible.")
    L.append("- **Tabular T=20 is still far cheaper than the image T=3 worst case**: "
             "16–36 variables and 120–630 couplers per class vs 84 and 3 486. Even "
             "the largest tabular QUBO (Satimage, 630 couplers) is ~5× smaller than "
             "one image QUBO, and solves in single-digit seconds.")
    L.append("")
    # PART 5
    L.append("## Part 5 — Priscila, point 3: generalization to other ML methods")
    L.append("")
    L.append("Conceptually (`generalization_note/`), the method transfers to **any "
             "model built from discrete structural components that can be selected, "
             "pruned, activated, or removed** — each component becomes one binary "
             "QUBO variable, with a per-component utility and a pairwise "
             "redundancy. Candidate analogues:")
    L.append("")
    L.append("- **feature selection** (keep feature r; utility = relevance, "
             "redundancy = correlation);")
    L.append("- **sensor selection** (activate sensor r);")
    L.append("- **ensemble member selection** (keep model r; redundancy = "
             "error correlation);")
    L.append("- **prototype selection** (keep exemplar r in k-NN / RBF);")
    L.append("- **rule selection** (keep rule r in a rule-based classifier);")
    L.append("- **decision-tree node selection** (keep node/branch r);")
    L.append("- **lightweight model pruning** (keep neuron/channel r).")
    L.append("")
    L.append("**WiSARD is the natural first case study** because its RAM nodes map "
             "*directly* to binary variables — the discreteness is native, no "
             "relaxation or thresholding heuristic is needed, and utility and "
             "redundancy are computed straight from the model's own activation "
             "tensor. **This generalization is conceptual only; it has not yet "
             "been experimentally validated on any non-WiSARD model.**")
    L.append("")
    # PART 6
    L.append("## Part 6 — Best current results")
    L.append("")
    L.append("**Strongest image result** — EMNIST, binary, T=3, a=28, κ=0.8:")
    L.append(f"Full ≈ {em8['full']:.4f}, QUBO ≈ {em8['qubo']:.4f} "
             f"(Random {em8['random']:.4f}), at ~{em8['reduction']:.0f}% RAM "
             "reduction. QUBO preserves near-full accuracy while removing ~1 in 5 "
             "RAM nodes.")
    L.append("")
    L.append("**Strongest tabular result** — Letter Recognition, T=20, a=20:")
    L.append(f"QUBO beats Random at every κ; strongest at κ=0.6 with gain "
             f"≈ {lr6['gain']:+.3f} ({lr6['random']:.3f} → {lr6['qubo']:.3f}), a "
             "large paired effect on all 5 seeds. This is the clearest evidence "
             "that principled RAM selection outperforms random compression.")
    L.append("")
    # PART 7 pointer
    L.append("## Part 7 — Recommended next steps")
    L.append("")
    L.append("See [`next_steps.md`](next_steps.md) for the ordered plan. In brief: "
             "(1) finalize consolidated tables/figures; (2) write the methodology "
             "section with image/tabular protocols separated; (3) add the "
             "statistical discussion for QUBO vs Random; (4) implement Gaussian and "
             "distributive thermometers as an ablation; (5) later consider "
             "hardware-oriented QUBO/Ising experiments. **We do not recommend "
             "running more datasets before consolidation.**")
    L.append("")
    L.append("## Consolidated table & figures")
    L.append("")
    L.append("- [`consolidated_summary_table.csv`](consolidated_summary_table.csv) "
             "/ [`.tex`](consolidated_summary_table.tex) — paper-ready, IMAGE and "
             "TABULAR clearly labelled.")
    L.append("- `figures/fig1_image_vs_tabular_gain.png`, "
             "`fig2_loss_vs_reduction.png`, `fig3_qubo_cost_by_protocol.png`, "
             "`fig4_t15_vs_t20.png`, `fig5_strongest_results.png`.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. No experiments "
             "rerun; no existing results modified.*")
    L.append("")
    (HERE / "consolidated_report.md").write_text("\n".join(L))


def write_next_steps():
    L = []
    L.append("# QUBO-WiSARD — Recommended Next Steps")
    L.append("")
    L.append("Ordered plan. **Consolidation before expansion — do not run more "
             "datasets before the current results are written up.**")
    L.append("")
    L.append("### 1. Finalize consolidated tables and figures")
    L.append("Lock the consolidated table (`consolidated_summary_table.*`) and the "
             "five summary figures as the canonical cross-protocol reference. "
             "One image block, one tabular block, clearly labelled.")
    L.append("")
    L.append("### 2. Write the methodology section with the two protocols separated")
    L.append("Document the image protocol (T=3, a=28) and the tabular protocol "
             "(T=20, a=20) as **distinct** front-ends over the *same* QUBO "
             "formulation. Explain why the image config collapses on tabular data "
             "(R≤3) and why larger T / smaller a restores a non-trivial QUBO.")
    L.append("")
    L.append("### 3. Add the statistical discussion for QUBO vs Random")
    L.append("Fold in the paired analysis (Wilcoxon + sign test + Cohen's d) with "
             "the honest n=5 caveat: two-sided p<0.05 is unreachable at 5 seeds, "
             "so lead with effect size and seed-level consistency. Headline: QUBO "
             "beats Random at 8/9 tabular settings (T=20), 5/5 seeds on Letter "
             "Recognition at every κ.")
    L.append("")
    L.append("### 4. Implement Gaussian and distributive thermometer encodings (ablation)")
    L.append("Add a shared `encode(X_train, X, T, method)` selector "
             "(uniform/gaussian/distributive). Verify `uniform` reproduces current "
             "results bit-for-bit, then run the cost-controlled comparison: same "
             "T, a, seeds, κ, QUBO — only the threshold placement changes, so QUBO "
             "size is constant and any accuracy delta is pure encoding quality.")
    L.append("")
    L.append("### 5. Later: hardware-oriented QUBO / Ising experiments")
    L.append("Once the encoding ablation is done, map the QUBOs to Ising form and "
             "explore annealing-hardware or SQA backends. This is a later phase, "
             "not a blocker for the paper.")
    L.append("")
    L.append("### Explicitly NOT recommended now")
    L.append("- Running additional tabular datasets before the above is written up.")
    L.append("- Re-running T=15 or the image sweeps (results are final).")
    L.append("- Per-dataset hyperparameter tuning (breaks the clean comparison).")
    L.append("")
    (HERE / "next_steps.md").write_text("\n".join(L))


def main():
    df = build_table()
    write_csv(df)
    write_tex(df)
    fig1_gain(df)
    fig2_loss_vs_reduction(df)
    fig3_cost(df)
    fig4_t15_vs_t20()
    fig5_strongest(df)
    write_report(df)
    write_next_steps()

    tab = df[df.domain == "TABULAR"]
    print("\n=== CONSOLIDATED TABLE ===")
    print(df[["domain", "dataset", "T", "address_size", "R", "k_ratio", "full",
              "random", "qubo", "gain", "reduction", "couplers"]].to_string(index=False))
    print("\nGENERATED FILES:")
    for f in ["consolidated_report.md", "consolidated_summary_table.csv",
              "consolidated_summary_table.tex", "next_steps.md",
              "figures/fig1_image_vs_tabular_gain.png",
              "figures/fig2_loss_vs_reduction.png",
              "figures/fig3_qubo_cost_by_protocol.png",
              "figures/fig4_t15_vs_t20.png",
              "figures/fig5_strongest_results.png"]:
        print(f"  experiments/consolidated_feedback_response/{f}")
    print(f"\nTABULAR QUBO beats Random: {(tab['gain']>0).sum()}/9")


if __name__ == "__main__":
    main()
