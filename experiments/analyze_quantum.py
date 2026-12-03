"""Figures/tables for the QAOA (noiseless) and noisy experiments."""

import glob
import json
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.style import COL, setup

setup()
MIX = {"x": ("X mixer", COL["blue"], "o"), "xy": ("XY mixer (Dicke)", COL["orange"], "s"),
       "xyw": ("XY mixer (warm)", COL["aqua"], "^")}
INST = ["letterA", "letterE", "letterM", "pend0", "pend7"]

# ------------------------------------------------------------------ noiseless
rows, meta = [], []
for f in glob.glob("results/qaoa_*.json"):
    d = json.load(open(f))
    meta.append({k: v for k, v in d.items() if k != "depths"})
    for dep in d["depths"]:
        best = min(dep["runs"], key=lambda r: r["exp_energy"])
        for i, r in enumerate(dep["runs"]):
            rows.append(dict(instance=d["instance"], mixer=d["mixer"], p=dep["p"], best=r is best, run=i,
                             **{k: v for k, v in r.items() if k != "params"}))
Q = pd.DataFrame(rows)
M = pd.DataFrame(meta)
print(M[["instance", "mixer", "k", "card_opt", "n_pairs", "acc_full", "acc_opt", "acc_uniform", "acc_uniform_feasible"]])
B = Q[Q.best]
cols = ["approx_ratio", "p_opt", "p_top10", "p_low1", "enrich_low1", "p_feasible", "approx_ratio_feasible", "exp_acc", "mode_is_opt"]
T = B.groupby(["mixer", "p"])[cols].agg(["mean", "std"])
pd.set_option("display.width", 250)
print(T.round(4).to_string())
B.to_csv("results/qaoa_best.csv", index=False)

# 2x2 grid, drawn close to its printed size (0.85 of the text width)
fig, axes = plt.subplots(2, 2, figsize=(4.7, 3.6))
axes = axes.ravel()
for m, (lab, c, mk) in MIX.items():
    g = B[B.mixer == m].groupby("p")
    if not len(g): continue
    for ax, col, yl, logy in zip(axes, ["approx_ratio", "p_opt", "p_low1", "p_feasible"],
                                 ["approx. ratio $r$", r"$P(\mathrm{optimum})$", r"$P(\mathrm{lowest}\ 1\%)$", r"$P(|w|=k)$"],
                                 [False, True, False, False]):
        mu, sd = g[col].mean(), g[col].std()
        if logy:
            mu = mu.clip(lower=4e-7); sd = sd.where(mu > 4e-7, 0) * 0
        ax.errorbar(mu.index, mu, yerr=sd, color=c, marker=mk, ms=3.5, capsize=2, lw=1.4, label=lab)
        ax.set_ylabel(yl)
        if ax in axes[2:]: ax.set_xlabel("depth $p$")
        if logy:
            ax.set_yscale("log"); ax.set_ylim(3e-7, 6e-2)
        ax.set_xticks([1, 2, 3, 4])
n = 1 << 16
axes[1].axhline(1 / n, color=COL["gray"], ls="--", lw=0.8)
axes[2].axhline(0.01, color=COL["gray"], ls="--", lw=0.8)
axes[3].axhline(comb(16, int(M.k.iloc[0])) / n, color=COL["gray"], ls="--", lw=0.8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h + [plt.Line2D([], [], color=COL["gray"], ls="--")], l + ["uniform sampling"], loc="upper center", ncol=2,
           frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.90), h_pad=0.6); fig.savefig("figures/qaoa_depth.pdf"); plt.close(fig)

# restart sensitivity: spread of P(lowest 1%) over restarts, poster-style enrichment
# drawn at its printed size (0.62 of the acmsmall text width) so text is not shrunk
fig, ax = plt.subplots(figsize=(3.4, 2.3))
offs = {"x": -0.22, "xy": 0.0, "xyw": 0.22}
rng = np.random.default_rng(0)
for m, (lab, c, mk) in MIX.items():
    g = Q[(Q.mixer == m)]
    if g.empty: continue
    for p in sorted(g.p.unique()):
        v = g[g.p == p].enrich_low1.to_numpy().clip(1.5e-3)
        ax.scatter(p + offs[m] + rng.uniform(-0.06, 0.06, len(v)), v, s=6, color=c, alpha=0.45, lw=0)
        ax.scatter(p + offs[m], np.median(v), s=26, color=c, marker=mk, edgecolor="white", lw=0.6, zorder=3,
                   label=lab if p == 1 else None)
ax.axhline(1, color=COL["gray"], ls="--", lw=0.8)
ax.set_yscale("log"); ax.set_ylim(1e-3, 400); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("depth $p$")
ax.set_ylabel("enrichment of lowest 1%\n(vs. uniform sampling)")
ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
          handletextpad=0.2, columnspacing=0.9, borderaxespad=0.2)
fig.tight_layout(); fig.savefig("figures/qaoa_restarts.pdf"); plt.close(fig)

# ------------------------------------------------------------------ noisy
rows = []
for f in glob.glob("results/noise_depol_*.json"):
    rows += json.load(open(f))
if rows:
    N = pd.DataFrame(rows)
    N.to_csv("results/noise_depol.csv", index=False)
    print(N.groupby(["mixer", "p", "noise"])[["approx_ratio", "p_low1", "p_feasible", "ps_p_low1", "ps_approx_ratio", "n_2q"]].mean().round(4).to_string())
    ps_ = sorted(N.p.unique())
    fig, axes = plt.subplots(len(ps_), 3, figsize=(7.0, 1.9 * len(ps_)), squeeze=False)
    for row, p in zip(axes, ps_):
        for m, (lab, c, mk) in MIX.items():
            g = N[(N.mixer == m) & (N.p == p)].groupby("noise")
            if not len(g): continue
            x = np.array(g.size().index, dtype=float); x[x == 0] = 3e-5
            for ax, col, yl in zip(row, ["approx_ratio", "p_low1", "p_feasible"],
                                   ["approx. ratio $r$", r"$P(\mathrm{lowest}\ 1\%)$", r"$P(|w|=k)$"]):
                ax.errorbar(x, g[col].mean(), yerr=g[col].std(), color=c, marker=mk, ms=3.5, capsize=2, label=lab)
                if col in ("p_low1", "approx_ratio") and m != "x":
                    ax.plot(x, g["ps_" + col].mean(), color=c, ls=":", lw=1.2)
                ax.set_xscale("log"); ax.set_ylabel(yl)
        row[0].text(0.02, 0.05, f"$p={p}$", transform=row[0].transAxes)
        row[1].axhline(656 / comb(16, 9), color=COL["gray"], ls="--", lw=0.8)
        row[1].axhline(0.01, color=COL["gray"], ls="-.", lw=0.8)
        row[2].axhline(comb(16, 9) / 2**16, color=COL["gray"], ls="-.", lw=0.8)
        for ax in row:
            ax.set_xticks([3e-5, 1e-4, 1e-3, 1e-2], ["0", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$"])
    for ax in axes[-1]: ax.set_xlabel(r"two-qubit depolarizing rate $p_2$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], color=COL["axis"], ls=":"), plt.Line2D([], [], color=COL["gray"], ls="--"),
                    plt.Line2D([], [], color=COL["gray"], ls="-.", lw=0.8)],
               l + ["post-selected on $|w|=k$", "uniform feasible", "uniform"],
               loc="upper center", ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("figures/noise.pdf"); plt.close(fig)

rows = []
for f in glob.glob("results/noise_fez_*.json"):
    rows += json.load(open(f))
if rows:
    F = pd.DataFrame(rows)
    F.to_csv("results/noise_fez.csv", index=False)
    print(F.groupby(["mixer", "p"])[["approx_ratio", "p_low1", "p_feasible", "ps_p_low1", "exact_p_low1", "n_2q", "depth_2q"]].mean().round(4).to_string())

# ------------------------------------------------------------------ gate cost table
G = json.load(open("results/gate_cost.json"))
NAME = {"x": "X", "xy": "XY (Dicke)", "xyw": "XY (warm)"}
lines = []
for m in ["x", "xy", "xyw"]:
    for p in [1, 2, 4]:
        r = next(g for g in G if g["mixer"] == m and g["p"] == p)
        lines.append(f"{NAME[m] if p == 1 else ''} & {p} & {r['ket_counts'].get('cnot', 0)} & {r['ket_cnot_depth']} & "
                     f"{r['all2all']['n_2q']} & {r['all2all']['depth_2q']} & {r['fez']['n_2q']} & {r['fez']['depth_2q']} \\\\")
    if m != "xyw": lines.append("\\midrule")
open("paper_qcai2027/tab_gates.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")

# ------------------------------------------------------------------ FakeFez table
rows = []
for f in glob.glob("results/noise_fez_*.json"):
    rows += json.load(open(f))
if rows:
    F = pd.DataFrame(rows)
    agg = F.groupby(["mixer", "p"]).agg(n=("instance", "count"), q2=("n_2q", "mean"), d2=("depth_2q", "mean"),
                                         r=("approx_ratio", "mean"), feas=("p_feasible", "mean"),
                                         low=("p_low1", "mean"), pslow=("ps_p_low1", "mean"),
                                         exlow=("exact_p_low1", "mean"))
    print(agg.round(4).to_string())
    lines = []
    for m in ["x", "xy", "xyw"]:
        for p in [1, 2]:
            if (m, p) not in agg.index: continue
            a = agg.loc[(m, p)]
            lines.append(f"{NAME[m] if p == 1 else ''} & {p} & {a.q2:.0f} & {a.d2:.0f} & {a.r:.3f} & {a.feas:.2f} & "
                         f"{a.low:.3f} & {a.pslow:.3f} & {a.exlow:.3f} \\\\")
    open("paper_qcai2027/tab_fez.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")
