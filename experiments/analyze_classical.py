"""Tables, statistics and figures for the classical evaluation."""

import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from experiments.style import COL, setup

setup()
ORDER = ["letter", "pendigits", "satimage", "segment", "vehicle", "optdigits", "spambase", "mnist", "fashion"]
LABEL = dict(letter="Letter", pendigits="Pendigits", satimage="Satimage", segment="Segment", vehicle="Vehicle",
             optdigits="Optdigits", spambase="Spambase", mnist="MNIST", fashion="Fashion-MNIST")

rows = []
for f in sorted(glob.glob("results/classical_*.json")):
    if "summary" in f: continue
    rows += json.load(open(f))
df = pd.DataFrame(rows)
df = df[df.ds.isin(ORDER)]
df["gain"] = df.acc_qubo - df.acc_rand_mean
df["headroom"] = df.acc_full - df.acc_rand_mean


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


cells = []
for (ds, kappa), g in df.groupby(["ds", "kappa"]):
    def w(a, b, alt="greater"):
        d = (g[a] - g[b]).to_numpy()
        return 1.0 if np.allclose(d, 0) else wilcoxon(d, alternative=alt, zero_method="zsplit").pvalue
    cells.append(dict(ds=ds, kappa=kappa, R=int(g.R.iloc[0]), full=g.acc_full.mean(), qubo=g.acc_qubo.mean(),
                      qubo_sd=g.acc_qubo.std(), rand=g.acc_rand_mean.mean(), topk=g.acc_topk.mean(),
                      greedy=g.acc_greedy.mean(), util=g.acc_util.mean(), pearson=g.acc_pearson.mean(),
                      gain=g.gain.mean(), gain_topk=(g.acc_qubo - g.acc_topk).mean(), headroom=g.headroom.mean(),
                      retained=g.retained.mean(), mem=g.mem_frac.mean(), speedup=g.speedup.mean(),
                      ret_util=g.ret_util.mean(), ret_pearson=g.ret_pearson.mean(),
                      p_rand=w("acc_qubo", "acc_rand_mean"), p_topk=w("acc_qubo", "acc_topk", "two-sided"),
                      p_greedy=w("acc_qubo", "acc_greedy", "two-sided"), t_solve=g.t_solve.mean() / g.C.iloc[0],
                      solver=",".join(sorted(set(sum(g.solver, [])))) ))
C = pd.DataFrame(cells)
C["p_rand_holm"] = holm(C.p_rand)
C["sig"] = C.p_rand_holm < 0.05
C["ds"] = pd.Categorical(C.ds, ORDER, ordered=True)
C = C.sort_values(["ds", "kappa"], ascending=[True, False])
C.to_csv("results/classical_cells.csv", index=False)
pd.set_option("display.width", 250)
print(C.round(4).to_string())
n = len(C)
print(f"\ncells={n}  significant vs random (Holm)={C.sig.sum()}  qubo>rand={int((C.gain>0).sum())}")
print(f"mean gain vs random={C.gain.mean():.4f}, vs topk={C.gain_topk.mean():.4f}; topk p<.05 two-sided: "
      f"{int((C.p_topk<0.05).sum())} (qubo better in {int(((C.p_topk<0.05)&(C.gain_topk>0)).sum())})")

# ----- Friedman / mean ranks across cells ----------------------------------- #
meths = ["qubo", "greedy", "topk", "util", "rand"]
ranks = C[meths].rank(axis=1, ascending=False).mean()
print("mean ranks:", ranks.round(2).to_dict(), "Friedman p=", friedmanchisquare(*[C[m] for m in meths]).pvalue)
json.dump(dict(ranks=ranks.to_dict(), friedman_p=friedmanchisquare(*[C[m] for m in meths]).pvalue,
               n_cells=n, n_sig=int(C.sig.sum()), n_pos=int((C.gain > 0).sum()),
               mean_gain=C.gain.mean(), mean_gain_topk=C.gain_topk.mean()),
          open("results/classical_summary.json", "w"), indent=1)

# ----- LaTeX table ---------------------------------------------------------- #
def fmt(x): return f"{100*x:.1f}"
lines = []
for ds in ORDER:
    sub = C[C.ds == ds]
    if sub.empty: continue
    first = True
    for _, r in sub.iterrows():
        if r.kappa not in (0.8, 0.6, 0.4, 0.2): continue
        best = max(r.qubo, r.rand, r.topk, r.greedy)
        cell = lambda v: (r"\textbf{" + fmt(v) + "}") if abs(v - best) < 1e-9 else fmt(v)
        star = r"$^{\ast}$" if r.sig else ""
        lines.append(f"{LABEL[ds] + f' ({r.R})' if first else ''} & {fmt(r.full) if first else ''} & {r.kappa:.1f} & "
                     f"{cell(r.qubo)}{star} & {cell(r.rand)} & {cell(r.topk)} & {cell(r.greedy)} & "
                     f"{100*r.retained:.0f} & {100*r.mem:.0f} & {r.speedup:.2f} \\\\")
        first = False
    lines.append(r"\midrule")
open("paper_qcai2027/tab_classical.tex", "w").write("\n".join(lines[:-1]) + "\n\\bottomrule\n")

# ----- Fig: gain vs headroom ------------------------------------------------- #
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.axhline(0, color=COL["axis"], lw=0.8)
ns = C[~C.sig]; s = C[C.sig]
ax.scatter(s.headroom, s.gain, s=18, color=COL["blue"], label="significant (Holm $p<0.05$)", zorder=3, edgecolor="white", lw=0.5)
ax.scatter(ns.headroom, ns.gain, s=18, facecolor="white", edgecolor=COL["red"], lw=1.0, label="not significant", zorder=3)
ax.set_xscale("log")
ax.set_xlabel(r"headroom $h(\kappa)=\mathrm{Acc_{full}}-\mathrm{Acc_{rand}}$")
ax.set_ylabel(r"gain $\mathrm{Acc_{QUBO}}-\mathrm{Acc_{rand}}$")
ax.legend(frameon=False, loc="upper left", fontsize=7)
fig.tight_layout(); fig.savefig("figures/gain_vs_headroom.pdf"); plt.close(fig)

# ----- Fig: accuracy vs retained fraction, per dataset ---------------------- #
fig, axes = plt.subplots(3, 3, figsize=(7.0, 5.6), sharex=True)
for ax, ds in zip(axes.flat, ORDER):
    g = df[df.ds == ds].groupby("kappa").mean(numeric_only=True).sort_index()
    x = g.retained
    ax.axhline(g.acc_full.iloc[0], color=COL["axis"], ls="--", lw=0.8)
    for col, lab, c, m in [("acc_qubo", "QUBO", COL["blue"], "o"), ("acc_greedy", "greedy mRMR", COL["red"], "^"),
                           ("acc_topk", "top-$k$ utility", COL["orange"], "s"), ("acc_rand_mean", "random", COL["gray"], "v")]:
        ax.plot(x, g[col], marker=m, ms=3.5, lw=1.4, color=c, label=lab)
    ax.set_title(LABEL[ds], fontsize=8)
    ax.tick_params(labelsize=7)
for ax in axes[-1]: ax.set_xlabel("retained RAM fraction", fontsize=8)
for ax in axes[:, 0]: ax.set_ylabel("test accuracy", fontsize=8)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h + [plt.Line2D([], [], color=COL["axis"], ls="--")], l + ["full model"], loc="upper center", ncol=5, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("figures/acc_vs_retention.pdf"); plt.close(fig)

# ----- Fig: ablation (redundancy definition) -------------------------------- #
abl = df.assign(d_cond=df.acc_qubo - df.acc_rand_mean, d_pear=df.acc_pearson - df.acc_rand_mean,
                d_util=df.acc_topk - df.acc_rand_mean)
A = abl.groupby("ds")[["d_cond", "d_pear", "d_util"]].mean().reindex(ORDER).dropna()
fig, ax = plt.subplots(figsize=(7.0, 2.2))
xs = np.arange(len(A)); wdt = 0.36
# Utility-only (beta=0) is the Top-k baseline of Table 1; it is not repeated here.
for i, (col, lab, c) in enumerate([("d_cond", r"QUBO, class-conditional $\rho$", COL["blue"]),
                                   ("d_pear", r"QUBO, Pearson $\rho$", COL["violet"])]):
    ax.bar(xs + (i - 0.5) * wdt, 100 * A[col], wdt - 0.04, color=c, label=lab)
ax.axhline(0, color=COL["axis"], lw=0.8)
ax.set_xticks(xs, [LABEL[d] for d in A.index], fontsize=7.5)
ax.set_ylabel("gain vs random (pp)")
ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig("figures/ablation.pdf"); plt.close(fig)
print(A.round(4)); print(abl.groupby("ds")[["retained","ret_pearson","ret_util"]].mean().round(3))
