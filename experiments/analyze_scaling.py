"""Figure + numbers for the R-scaling study (classical solvers)."""

import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from experiments.style import COL, setup

setup()
rows = []
for f in glob.glob("results/scaling_*.json"):
    rows += json.load(open(f))
S = pd.DataFrame(rows)
S["g_rand"] = S.acc_qubo - S.acc_rand
S["g_top"] = S.acc_qubo - S.acc_topk
S["g_greedy"] = S.acc_qubo - S.acc_greedy
G = S.groupby(["ds", "kappa", "R"]).agg(full=("acc_full", "mean"), qubo=("acc_qubo", "mean"), rand=("acc_rand", "mean"),
                                         top=("acc_topk", "mean"), greedy=("acc_greedy", "mean"),
                                         g_rand=("g_rand", "mean"), g_top=("g_top", "mean"), g_greedy=("g_greedy", "mean"),
                                         t_pt=("t_pt", "mean"), t_exact=("t_exact", "mean"), opt_rate=("pt_opt_rate", "mean"),
                                         n=("seed", "count"))
pd.set_option("display.width", 250)
print(G.round(4).to_string())
G.to_csv("results/scaling_summary.csv")

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
for ds, mk in [("letter", "o"), ("mnist", "s")]:
    for kappa, c in [(0.6, COL["blue"]), (0.4, COL["orange"])]:
        g = G.loc[(ds, kappa)] if (ds, kappa) in G.index.droplevel(2) else None
        if g is None: continue
        lab = f"{'Letter' if ds == 'letter' else 'MNIST'}, $\\kappa={kappa}$"
        ls = "-" if ds == "letter" else "--"
        axes[0].plot(g.index, 100 * g.g_rand, marker=mk, ls=ls, color=c, ms=3.5, label=lab)
        axes[1].plot(g.index, 100 * g.g_top, marker=mk, ls=ls, color=c, ms=3.5, label=lab)
        if kappa == 0.6:
            axes[2].plot(g.index, g.t_pt, marker=mk, ls=ls, color=COL["blue"], ms=3.5,
                         label=f"PT ({'Letter' if ds == 'letter' else 'MNIST'})")
            ge = g.dropna(subset=["t_exact"])
            if len(ge):
                axes[2].plot(ge.index, ge.t_exact, marker=mk, ls=ls, color=COL["red"], ms=3.5,
                             label=f"exact ({'Letter' if ds == 'letter' else 'MNIST'})")
for ax in axes[:2]:
    ax.axhline(0, color=COL["axis"], lw=0.8)
    ax.set_xlabel("RAM nodes $R$ (= qubits)")
axes[0].set_ylabel("QUBO $-$ random (pp)")
axes[1].set_ylabel("QUBO $-$ top-$k$ (pp)")
axes[2].set_yscale("log"); axes[2].set_xlabel("$R$"); axes[2].set_ylabel("solve time per QUBO (s)")
h0, l0 = axes[0].get_legend_handles_labels(); h2, l2 = axes[2].get_legend_handles_labels()
fig.legend(h0 + h2, l0 + l2, loc="upper center", ncol=4, frameon=False, fontsize=6.5, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.80)); fig.savefig("figures/scaling.pdf"); plt.close(fig)
