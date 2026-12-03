#!/usr/bin/env python3
"""
Consolidation script for the QUBO-WiSARD MNIST/EMNIST results overview.

READ-ONLY with respect to experimental data: it only READS existing result
files and WRITES into experiments/current_results_overview/.  It runs NO
experiments and modifies NO methodology.

Sources (all pre-existing):
  experiments/encoding/results_summary.csv          (T x Response study, a=28)
  experiments/emnist_address10/results/results_summary.csv   (count, factorial)
  experiments/emnist_address28/results/results_summary.csv   (count, factorial)
  experiments/mnist_address10/results/results_summary.csv    (count, factorial)
  experiments/mnist_address28/results/results_summary.csv    (count, factorial)
  experiments/*/results/meta.json                            (problem-size counts)
  experiments/encoding/pareto.json                           (Pareto knees)
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.join(EXP, "current_results_overview")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# ----------------------------------------------------------------------------
# Load sources
# ----------------------------------------------------------------------------
ENC_SRC = "experiments/encoding/results_summary.csv"
enc = pd.read_csv(os.path.join(ROOT, ENC_SRC))

FACT_CELLS = {
    "emnist_address10": "experiments/emnist_address10/results/results_summary.csv",
    "emnist_address28": "experiments/emnist_address28/results/results_summary.csv",
    "mnist_address10":  "experiments/mnist_address10/results/results_summary.csv",
    "mnist_address28":  "experiments/mnist_address28/results/results_summary.csv",
}
fact = {}
for k, rel in FACT_CELLS.items():
    fact[k] = pd.read_csv(os.path.join(ROOT, rel))

metas = {}
for k in FACT_CELLS:
    with open(os.path.join(ROOT, "experiments", k, "results", "meta.json")) as f:
        metas[k] = json.load(f)

with open(os.path.join(ROOT, "experiments/encoding/pareto.json")) as f:
    pareto = json.load(f)


def enc_row(dataset, T, response):
    r = enc[(enc.dataset == dataset) & (enc["T"] == T) & (enc.response == response)]
    assert len(r) == 1, (dataset, T, response)
    return r.iloc[0]


# ----------------------------------------------------------------------------
# 1. consolidated_results.csv  (tidy long format, one row per measurement)
# ----------------------------------------------------------------------------
rows = []

# --- Encoding study (T x Response), address_size = 28 -----------------------
for _, r in enc.iterrows():
    for k in (0.6, 0.8, 0.9):
        for method in ("qubo", "random"):
            rows.append(dict(
                study="encoding_TxResponse",
                dataset=r.dataset,
                response=r.response,
                T=int(r["T"]),
                address_size=int(r.address_size),
                n_rams_per_class=int(r.n_rams),
                qubo_vars_total=int(r.qubo_vars_total),
                couplers_per_class=int(r.couplers_per_class),
                baseline_acc=r.baseline_acc,
                baseline_std=r.baseline_std,
                method=method,
                k_ratio=k,
                acc_mean=r[f"{method}_acc_k{k}"],
                acc_std=r[f"{method}_std_k{k}"],
                opt_time_per_seed_s=r.opt_time_per_seed_s,
                source_file=ENC_SRC,
            ))
        # baseline row (one per config)
    rows.append(dict(
        study="encoding_TxResponse", dataset=r.dataset, response=r.response,
        T=int(r["T"]), address_size=int(r.address_size),
        n_rams_per_class=int(r.n_rams), qubo_vars_total=int(r.qubo_vars_total),
        couplers_per_class=int(r.couplers_per_class),
        baseline_acc=r.baseline_acc, baseline_std=r.baseline_std,
        method="baseline", k_ratio=np.nan,
        acc_mean=r.baseline_acc, acc_std=r.baseline_std,
        opt_time_per_seed_s=r.opt_time_per_seed_s, source_file=ENC_SRC,
    ))

# --- Factorial study (Dataset x address_size), COUNT response ----------------
name_map = {"emnist": "emnist", "mnist": "mnist"}
for cell, df in fact.items():
    m = metas[cell]
    dataset = "emnist" if m["dataset"].startswith("emnist") else "mnist"
    a = m["address_size"]
    nram = m["n_rams_per_class"]
    vars_total = m["qubo_total_variables"]
    coup = m.get("qubo_couplers_per_class")  # NOTE: missing in mnist_address28
    if coup is None:
        coup = nram * (nram - 1) // 2  # recovered from n_rams; flagged in report
    base = df[df.method == "baseline"].iloc[0]
    src = FACT_CELLS[cell]
    for _, r in df.iterrows():
        if r.method == "baseline":
            k = np.nan
        else:
            k = float(r.k_ratio)
        rows.append(dict(
            study="factorial_count", dataset=dataset, response="count",
            T=1, address_size=a, n_rams_per_class=nram,
            qubo_vars_total=vars_total, couplers_per_class=coup,
            baseline_acc=base.acc_mean, baseline_std=base.acc_std,
            method=r.method, k_ratio=k, acc_mean=r.acc_mean, acc_std=r.acc_std,
            opt_time_per_seed_s=np.nan, source_file=src,
        ))

cons = pd.DataFrame(rows)
cons = cons[[
    "study", "dataset", "response", "T", "address_size", "n_rams_per_class",
    "qubo_vars_total", "couplers_per_class", "baseline_acc", "baseline_std",
    "method", "k_ratio", "acc_mean", "acc_std", "opt_time_per_seed_s",
    "source_file",
]]
cons.to_csv(os.path.join(OUT, "consolidated_results.csv"), index=False)
print("wrote consolidated_results.csv:", len(cons), "rows")


# ----------------------------------------------------------------------------
# LaTeX tables (Tables 1-4) -> consolidated_results.tex
# ----------------------------------------------------------------------------
def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def f4(x):
    return "--" if pd.isna(x) else f"{x:+.4f}"


tex = []
tex.append("% Auto-generated by build_overview.py from existing result files.")
tex.append("% Do NOT hand-edit; regenerate to update.\n")

# --- Table 1: current main results (binary, a=28, all T) --------------------
tex.append(r"\begin{table}[t]\centering")
tex.append(r"\caption{Current main MNIST/EMNIST results (binary WiSARD response, "
           r"address size $a=28$). QUBO/Random at $\kappa=0.8$. "
           r"Source: experiments/encoding/results\_summary.csv.}")
tex.append(r"\label{tab:main}")
tex.append(r"\resizebox{\textwidth}{!}{\begin{tabular}{llccccccccc}")
tex.append(r"\toprule")
tex.append(r"Dataset & Resp. & $T$ & $a$ & RAMs/cls & QUBO vars & Coup./cls & "
           r"Base. & QUBO$_{0.8}$ & Rand$_{0.8}$ & Gain & Opt.\,s/seed \\")
tex.append(r"\midrule")
for ds in ("emnist", "mnist"):
    for T in (1, 2, 3):
        r = enc_row(ds, T, "binary")
        gain = r["qubo_acc_k0.8"] - r["random_acc_k0.8"]
        tex.append(
            f"{ds.upper()} & binary & {T} & 28 & {int(r.n_rams)} & "
            f"{int(r.qubo_vars_total)} & {int(r.couplers_per_class)} & "
            f"{f3(r.baseline_acc)} & {f3(r['qubo_acc_k0.8'])} & "
            f"{f3(r['random_acc_k0.8'])} & {f4(gain)} & {r.opt_time_per_seed_s:.1f} \\\\"
        )
    tex.append(r"\midrule")
tex[-1] = r"\bottomrule"
tex.append(r"\end{tabular}}")
tex.append(r"\end{table}" + "\n")

# --- Table 2: response function effect (count vs binary, T=1, a=28) ----------
tex.append(r"\begin{table}[t]\centering")
tex.append(r"\caption{Effect of response function (count vs.\ binary) at $T=1$, "
           r"$a=28$, $\kappa=0.8$. Gain is relative to the count response of the "
           r"same dataset. Source: experiments/encoding/results\_summary.csv.}")
tex.append(r"\label{tab:response}")
tex.append(r"\begin{tabular}{llcccccc}")
tex.append(r"\toprule")
tex.append(r"Dataset & Resp. & Base. & QUBO$_{0.8}$ & $\Delta$ vs count & "
           r"QUBO vars & Coup./cls \\")
tex.append(r"\midrule")
for ds in ("emnist", "mnist"):
    cnt = enc_row(ds, 1, "count")
    for resp in ("count", "binary"):
        r = enc_row(ds, 1, resp)
        delta = r["qubo_acc_k0.8"] - cnt["qubo_acc_k0.8"]
        dtxt = "ref" if resp == "count" else f4(delta)
        tex.append(
            f"{ds.upper()} & {resp} & {f3(r.baseline_acc)} & "
            f"{f3(r['qubo_acc_k0.8'])} & {dtxt} & "
            f"{int(r.qubo_vars_total)} & {int(r.couplers_per_class)} \\\\"
        )
    tex.append(r"\midrule")
tex[-1] = r"\bottomrule"
tex.append(r"\end{tabular}")
tex.append(r"\end{table}" + "\n")

# --- Table 3: thermometer resolution (binary, a=28) -------------------------
tex.append(r"\begin{table}[t]\centering")
tex.append(r"\caption{Effect of thermometer resolution $T$ (binary response, "
           r"$a=28$, $\kappa=0.8$). Source: experiments/encoding/results\_summary.csv.}")
tex.append(r"\label{tab:thermometer}")
tex.append(r"\begin{tabular}{lcccccc}")
tex.append(r"\toprule")
tex.append(r"Dataset & $T$ & Base. & QUBO$_{0.8}$ & QUBO vars & "
           r"Coup./cls & Opt.\,s/seed \\")
tex.append(r"\midrule")
for ds in ("emnist", "mnist"):
    for T in (1, 2, 3):
        r = enc_row(ds, T, "binary")
        tex.append(
            f"{ds.upper()} & {T} & {f3(r.baseline_acc)} & "
            f"{f3(r['qubo_acc_k0.8'])} & {int(r.qubo_vars_total)} & "
            f"{int(r.couplers_per_class)} & {r.opt_time_per_seed_s:.1f} \\\\"
        )
    tex.append(r"\midrule")
tex[-1] = r"\bottomrule"
tex.append(r"\end{tabular}")
tex.append(r"\end{table}" + "\n")

# --- Table 4: factorial address-size study (COUNT response) -----------------
tex.append(r"\begin{table}[t]\centering")
tex.append(r"\caption{Factorial Dataset$\times$address-size study. "
           r"\textbf{OLD count response} (not binary). QUBO/Random at $\kappa=0.8$. "
           r"Sources: experiments/\{emnist,mnist\}\_address\{10,28\}/results/"
           r"results\_summary.csv.}")
tex.append(r"\label{tab:factorial}")
tex.append(r"\resizebox{\textwidth}{!}{\begin{tabular}{lccccccccc}")
tex.append(r"\toprule")
tex.append(r"Dataset & $a$ & RAMs/cls & QUBO vars & Coup./cls & Base. & "
           r"QUBO$_{0.8}$ & Rand$_{0.8}$ & Gain & Wall (min) \\")
tex.append(r"\midrule")
order = ["emnist_address10", "emnist_address28", "mnist_address10", "mnist_address28"]
for cell in order:
    df = fact[cell]
    m = metas[cell]
    ds = "EMNIST" if m["dataset"].startswith("emnist") else "MNIST"
    base = df[df.method == "baseline"].iloc[0].acc_mean
    q = df[(df.method == "qubo") & (df.k_ratio == 0.8)].iloc[0].acc_mean
    rnd = df[(df.method == "random") & (df.k_ratio == 0.8)].iloc[0].acc_mean
    coup = m.get("qubo_couplers_per_class", m["n_rams_per_class"] * (m["n_rams_per_class"] - 1) // 2)
    tex.append(
        f"{ds} & {m['address_size']} & {m['n_rams_per_class']} & "
        f"{m['qubo_total_variables']} & {coup} & {f3(base)} & {f3(q)} & "
        f"{f3(rnd)} & {f4(q - rnd)} & {m['wall_time_min']:.3f} \\\\"
    )
tex.append(r"\bottomrule")
tex.append(r"\end{tabular}}")
tex.append(r"\end{table}")

with open(os.path.join(OUT, "consolidated_results.tex"), "w") as f:
    f.write("\n".join(tex) + "\n")
print("wrote consolidated_results.tex")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "figure.facecolor": "white",
})
C_EMNIST, C_MNIST = "#1f77b4", "#d62728"
C_BASE, C_RAND, C_QUBO = "#7f7f7f", "#ff7f0e", "#2ca02c"


def savefig(fig, name):
    p = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("  fig:", name)


# --- Fig 1: binary vs count QUBO acc @0.8 (grouped bar, T=1, a=28) ----------
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ds_list = ["EMNIST", "MNIST"]
binv = [enc_row(d.lower(), 1, "binary")["qubo_acc_k0.8"] for d in ds_list]
cntv = [enc_row(d.lower(), 1, "count")["qubo_acc_k0.8"] for d in ds_list]
x = np.arange(len(ds_list)); w = 0.36
b1 = ax.bar(x - w/2, cntv, w, label="count (old)", color=C_BASE)
b2 = ax.bar(x + w/2, binv, w, label="binary (correct)", color=C_QUBO)
for bars in (b1, b2):
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(ds_list)
ax.set_ylabel(r"QUBO accuracy at $\kappa=0.8$")
ax.set_ylim(0, 1.18)
ax.set_title("Binary vs count response  (T=1, address size=28)")
ax.legend(loc="upper left")
savefig(fig, "fig1_binary_vs_count.png")

# --- Fig 2: thermometer resolution effect (line, binary, QUBO @0.8) ---------
fig, ax = plt.subplots(figsize=(6.2, 4.2))
Ts = [1, 2, 3]
for ds, c in [("emnist", C_EMNIST), ("mnist", C_MNIST)]:
    y = [enc_row(ds, T, "binary")["qubo_acc_k0.8"] for T in Ts]
    ax.plot(Ts, y, "o-", color=c, label=ds.upper(), lw=2, ms=8)
    for T, yy in zip(Ts, y):
        ax.annotate(f"{yy:.3f}", (T, yy), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
ax.set_xticks(Ts)
ax.set_xlabel("Thermometer resolution T")
ax.set_ylabel(r"QUBO accuracy at $\kappa=0.8$")
ax.set_title("Thermometer resolution effect (binary response, a=28)")
ax.legend()
savefig(fig, "fig2_thermometer_effect.png")

# --- Fig 3: QUBO complexity vs T (couplers/class + vars total) --------------
fig, ax = plt.subplots(figsize=(6.4, 4.2))
coup = [378, 1540, 3486]
vars_total = [280, 560, 840]
x = np.arange(len(Ts)); w = 0.38
b1 = ax.bar(x - w/2, coup, w, label="Couplers / class", color="#9467bd")
ax.bar_label(b1, fmt="%d", padding=2, fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([f"T={t}" for t in Ts])
ax.set_ylabel("Couplers per class", color="#9467bd")
ax.tick_params(axis="y", labelcolor="#9467bd")
ax2 = ax.twinx(); ax2.grid(False)
b2 = ax2.bar(x + w/2, vars_total, w, label="QUBO vars (total)", color="#8c564b")
ax2.bar_label(b2, fmt="%d", padding=2, fontsize=9)
ax2.set_ylabel("QUBO variables (total, 10 classes)", color="#8c564b")
ax2.tick_params(axis="y", labelcolor="#8c564b")
ax.set_title("QUBO complexity vs thermometer resolution (a=28)")
savefig(fig, "fig3_complexity_vs_T.png")

# --- Fig 4: Pareto plot (couplers vs QUBO acc @0.8) -------------------------
fig, ax = plt.subplots(figsize=(7.2, 5.0))
for _, r in enc.iterrows():
    ds = r.dataset
    resp = r.response
    marker = "o" if ds == "emnist" else "s"
    color = C_QUBO if resp == "binary" else C_BASE
    ax.scatter(r.couplers_per_class, r["qubo_acc_k0.8"], marker=marker,
               s=110, color=color, edgecolor="black", linewidth=0.6, zorder=3)
    ax.annotate(f"{ds[0].upper()}{ds[1:]}/T{int(r["T"])}/{resp[:3]}",
                (r.couplers_per_class, r["qubo_acc_k0.8"]),
                textcoords="offset points", xytext=(6, 4), fontsize=7)
# legend proxies
from matplotlib.lines import Line2D
handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_QUBO,
           markeredgecolor="k", markersize=10, label="EMNIST / binary"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=C_QUBO,
           markeredgecolor="k", markersize=10, label="MNIST / binary"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BASE,
           markeredgecolor="k", markersize=10, label="EMNIST / count"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=C_BASE,
           markeredgecolor="k", markersize=10, label="MNIST / count"),
]
ax.legend(handles=handles, loc="center right", fontsize=9)
ax.set_xscale("log")
ax.set_xlabel("Couplers per class (log scale)")
ax.set_ylabel(r"QUBO accuracy at $\kappa=0.8$")
ax.set_title("Pareto: accuracy vs QUBO complexity (all encoding configs)")
savefig(fig, "fig4_pareto.png")

# --- Fig 5: QUBO vs Random gain @0.8 (binary, T=3) --------------------------
fig, ax = plt.subplots(figsize=(6.2, 4.2))
gains, labels, cols = [], [], []
for ds, c in [("emnist", C_EMNIST), ("mnist", C_MNIST)]:
    r = enc_row(ds, 3, "binary")
    gains.append(r["qubo_acc_k0.8"] - r["random_acc_k0.8"])
    labels.append(ds.upper()); cols.append(c)
bars = ax.bar(labels, gains, color=cols, width=0.5)
ax.bar_label(bars, fmt="%+.4f", padding=3, fontsize=10)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel(r"QUBO $-$ Random accuracy at $\kappa=0.8$")
ax.set_title("QUBO gain over Random (binary, T=3, a=28)")
ax.set_ylim(min(gains) - 0.004, max(gains) + 0.004)
savefig(fig, "fig5_qubo_vs_random.png")

# --- Fig 6: accuracy vs kappa (baseline/random/qubo), binary T=3 ------------
for ds in ("emnist", "mnist"):
    r = enc_row(ds, 3, "binary")
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ks = [0.6, 0.8, 0.9]
    qy = [r[f"qubo_acc_k{k}"] for k in ks]
    ry = [r[f"random_acc_k{k}"] for k in ks]
    qerr = [r[f"qubo_std_k{k}"] for k in ks]
    rerr = [r[f"random_std_k{k}"] for k in ks]
    ax.axhline(r.baseline_acc, color=C_BASE, ls="--", lw=2,
               label=f"Baseline (full) = {r.baseline_acc:.3f}")
    ax.errorbar(ks, ry, yerr=rerr, fmt="s-", color=C_RAND, capsize=3,
                lw=2, label="Random selection")
    ax.errorbar(ks, qy, yerr=qerr, fmt="o-", color=C_QUBO, capsize=3,
                lw=2, label="QUBO-WiSARD")
    ax.set_xticks(ks)
    ax.set_xlabel(r"Compression ratio $\kappa$ (fraction of RAMs kept)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{ds.upper()}: accuracy vs compression (binary, T=3, a=28)")
    ax.legend(loc="lower right", fontsize=9)
    savefig(fig, f"fig6_accuracy_vs_kappa_{ds}.png")

print("DONE")
