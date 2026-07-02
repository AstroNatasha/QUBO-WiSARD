#!/usr/bin/env python3
"""
Pareto analysis of the encoding/response sweep (address_size = 28 fixed).

Objective: identify the best operating point that maximizes classification
accuracy under a constrained QUBO size.

Maximize : QUBO-WiSARD accuracy (deployed metric, kappa = 0.8)
Minimize : QUBO variables, quadratic couplers, optimization time

Reads experiments/encoding/results_summary.csv (and results_detailed.csv) and
writes, under experiments/encoding/:
  pareto_table.md         — full table with Pareto flags
  pareto.json             — machine-readable Pareto sets + recommendation
  figures/encoding_pareto.png
  figures/encoding_accuracy_vs_T.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent.parent
ENC = _ROOT / "experiments" / "encoding"
FIG = ENC / "figures"

ACC = "qubo_acc_k0.8"        # deployed-metric accuracy used as the maximize axis
ACC_STD = "qubo_std_k0.8"
DS_MARK = {"emnist": "o", "mnist": "s"}
RESP_COLOR = {"count": "#1f77b4", "binary": "#d62728"}


def pareto_flags(df: pd.DataFrame) -> np.ndarray:
    """Non-dominated set: maximize acc, minimize (qubo_vars, couplers, opt_time)."""
    acc = df[ACC].values
    cost = df[["qubo_vars_total", "couplers_per_class", "opt_time_per_seed_s"]].values
    n = len(df)
    flags = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j dominates i if j is >= on acc and <= on every cost, strictly better somewhere
            if (acc[j] >= acc[i] and np.all(cost[j] <= cost[i])
                    and (acc[j] > acc[i] or np.any(cost[j] < cost[i]))):
                flags[i] = False
                break
    return flags


def recommend(sub: pd.DataFrame) -> dict:
    """Knee of the Pareto frontier: among Pareto-optimal points, the one whose
    accuracy-per-variable is best, breaking ties toward higher accuracy."""
    p = sub[sub.pareto].copy().sort_values("qubo_vars_total")
    if p.empty:
        return {}
    # marginal accuracy gain per extra variable relative to the cheapest point
    base = p.iloc[0]
    knee, best_score = p.iloc[0], -np.inf
    for _, r in p.iterrows():
        dv = r["qubo_vars_total"] - base["qubo_vars_total"]
        gain = r[ACC] - base[ACC]
        # efficiency: accuracy gained per 100 extra variables (knee favours early gains)
        score = r[ACC] if dv == 0 else gain / (dv / 100.0)
        # prefer the point with the largest accuracy that still lies on the frontier,
        # but penalise diminishing returns: pick max accuracy whose per-cost gain
        # exceeds a small threshold over the previous frontier point
        if r[ACC] > best_score:
            best_score = r[ACC]
            knee = r
    # diminishing-returns knee: walk the frontier, stop when marginal gain/var collapses
    pts = p.reset_index(drop=True)
    chosen = pts.iloc[0]
    for i in range(1, len(pts)):
        dv = pts.iloc[i]["qubo_vars_total"] - pts.iloc[i-1]["qubo_vars_total"]
        dg = pts.iloc[i][ACC] - pts.iloc[i-1][ACC]
        eff = dg / (dv / 100.0) if dv else 0.0   # accuracy per 100 vars
        if dg >= 0.01 and eff >= 0.002:          # worth the cost: >=1 pt acc and decent efficiency
            chosen = pts.iloc[i]
        else:
            break
    return {"knee": dict(T=int(chosen["T"]), response=chosen["response"],
                         acc=float(chosen[ACC]), qubo_vars=int(chosen["qubo_vars_total"]),
                         couplers=int(chosen["couplers_per_class"]),
                         opt_time=float(chosen["opt_time_per_seed_s"]))}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ENC / "results_summary.csv")

    df["pareto"] = False
    for ds, idx in df.groupby("dataset").groups.items():
        sub = df.loc[idx]
        df.loc[idx, "pareto"] = pareto_flags(sub.reset_index(drop=True))

    # ---- table ----
    cols = ["dataset", "T", "response", "n_rams", "qubo_vars_total", "couplers_per_class",
            "baseline_acc", "baseline_std", ACC, ACC_STD, "opt_time_per_seed_s", "pareto"]
    md = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.sort_values(["dataset", "T", "response"]).iterrows():
        md.append("| " + " | ".join(
            ("**"+str(r[c])+"**" if (c == "pareto" and r[c]) else str(r[c])) for c in cols) + " |")
    (ENC / "pareto_table.md").write_text("\n".join(md) + "\n")

    # ---- recommendation per dataset ----
    recs = {}
    for ds in df["dataset"].unique():
        recs[ds] = recommend(df[df.dataset == ds])
    (ENC / "pareto.json").write_text(json.dumps({
        "axes": {"maximize": ACC, "minimize": ["qubo_vars_total", "couplers_per_class", "opt_time_per_seed_s"]},
        "recommendation_per_dataset": recs}, indent=2))

    # ---- figure 1: accuracy vs QUBO variables (Pareto) ----
    plt.figure(figsize=(8, 5.5))
    for ds in df["dataset"].unique():
        sub = df[df.dataset == ds].sort_values("qubo_vars_total")
        for _, r in sub.iterrows():
            plt.errorbar(r["qubo_vars_total"], r[ACC], yerr=r[ACC_STD],
                         marker=DS_MARK.get(ds, "o"), ms=10, color=RESP_COLOR[r["response"]],
                         capsize=3, mec="k", zorder=3)
            plt.annotate(f"{ds[:2].upper()} T{r['T']}/{r['response'][:3]}",
                         (r["qubo_vars_total"], r[ACC]), fontsize=7,
                         textcoords="offset points", xytext=(6, 4))
        pf = sub[sub.pareto].sort_values("qubo_vars_total")
        plt.plot(pf["qubo_vars_total"], pf[ACC], "--", color="gray", alpha=0.7, zorder=2,
                 label=f"{ds} Pareto front")
    plt.xlabel("QUBO variables (total, = couplers grow as $R^2$) — lower is better")
    plt.ylabel("QUBO-WiSARD accuracy ($\\kappa=0.8$) — higher is better")
    plt.title("Accuracy vs QUBO size (address\\_size=28; T$\\in\\{1,2,3\\}$)\n"
              "blue=count, red=binary; circle=EMNIST, square=MNIST")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(FIG / "encoding_pareto.png", dpi=150); plt.close()

    # ---- figure 2: accuracy vs T, by response and dataset ----
    plt.figure(figsize=(8, 5.5))
    for ds in df["dataset"].unique():
        for resp in df["response"].unique():
            sub = df[(df.dataset == ds) & (df.response == resp)].sort_values("T")
            if sub.empty:
                continue
            plt.errorbar(sub["T"], sub[ACC], yerr=sub[ACC_STD],
                         marker=DS_MARK.get(ds, "o"), color=RESP_COLOR[resp],
                         ls="-" if resp == "count" else "--", capsize=3,
                         label=f"{ds} · {resp}")
    plt.xticks([1, 2, 3])
    plt.xlabel("Thermometer resolution $T$ (RAMs $R=28T$, vars $=280T$)")
    plt.ylabel("QUBO-WiSARD accuracy ($\\kappa=0.8$)")
    plt.title("Accuracy vs thermometer resolution (address\\_size=28)")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(FIG / "encoding_accuracy_vs_T.png", dpi=150); plt.close()

    print(open(ENC / "pareto_table.md").read())
    print("\nRecommendation per dataset:")
    print(json.dumps(recs, indent=2))


if __name__ == "__main__":
    main()
