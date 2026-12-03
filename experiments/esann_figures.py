"""Compact figures and tables for the 6-page ESANN 2027 version (12.2 cm text width, B/W-safe)."""

import json
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.style import COL, setup

setup()
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "lines.linewidth": 1.2})
OUT = "paper_esann/"
ORDER = ["letter", "pendigits", "satimage", "segment", "vehicle", "optdigits", "spambase", "mnist", "fashion"]
SHORT = dict(letter="Letter", pendigits="Pendig.", satimage="Satim.", segment="Segm.", vehicle="Vehicle",
             optdigits="Optdig.", spambase="Spamb.", mnist="MNIST", fashion="F-MNIST")
LABEL = dict(letter="Letter", pendigits="Pendigits", satimage="Satimage", segment="Segment", vehicle="Vehicle",
             optdigits="Optdigits", spambase="Spambase", mnist="MNIST", fashion="Fashion-MNIST")
C = pd.read_csv("results/classical_cells.csv")

# ---------------- Fig. 1: gain vs headroom + ablation ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 1.75), gridspec_kw=dict(width_ratios=[1, 1.55]))
s = C[C.sig]; n = C[~C.sig]
a.scatter(s.headroom, 100 * s.gain, s=10, color=COL["blue"], marker="o", lw=0, label="significant")
a.scatter(n.headroom, 100 * n.gain, s=12, facecolor="white", edgecolor=COL["red"], marker="o", lw=0.9,
          label="n.s.")
a.set_xscale("log"); a.axhline(0, color=COL["axis"], lw=0.6)
a.set_xlabel(r"headroom $h=\mathrm{Acc_{full}}-\mathrm{Acc_{rand}}$")
a.set_ylabel("QUBO $-$ random (pp)")
a.legend(frameon=False, loc="upper left", handletextpad=0.2)
a.set_title("(a)", loc="left", fontsize=7)

A = C.assign(d_cond=C.qubo - C.rand, d_pear=C.pearson - C.rand, d_util=C.topk - C.rand) \
     .groupby("ds")[["d_cond", "d_pear", "d_util"]].mean().reindex(ORDER)
xs = np.arange(len(A)); w = 0.27
for i, (col, lab, c, h) in enumerate([("d_cond", r"class-cond. $\rho$", COL["blue"], None),
                                      ("d_pear", r"Pearson $\rho$", COL["violet"], "////"),
                                      ("d_util", r"utility only", COL["orange"], "...")]):
    b.bar(xs + (i - 1) * w, 100 * A[col], w - 0.03, color=c if h is None else "white", edgecolor=c,
          hatch=h, lw=0.6, label=lab)
b.axhline(0, color=COL["axis"], lw=0.6)
b.set_xticks(xs, [SHORT[d] for d in A.index], rotation=35, ha="right")
b.set_ylabel("gain vs random (pp)")
b.legend(frameon=False, ncol=3, loc="upper left", handlelength=1.2, columnspacing=0.8)
b.set_ylim(-0.5, 7); b.grid(axis="x", visible=False)
b.set_title("(b)", loc="left", fontsize=7)
fig.tight_layout(w_pad=0.8); fig.savefig(OUT + "fig_classical.pdf"); plt.close(fig)

# ---------------- Table 1: per dataset, kappa = 0.6 and 0.2 ----------------
rows = []
for d in ORDER:
    cells = []
    for kap in (0.6, 0.2):
        r = C[(C.ds == d) & (C.kappa == kap)].iloc[0]
        vals = dict(q=r.qubo, r=r.rand, t=r.topk, g=r.greedy)
        best = max(vals["q"], vals["t"], vals["g"])
        fmt = {k: (f"\\textbf{{{100*v:.1f}}}" if k != "r" and round(100 * v, 1) == round(100 * best, 1)
                   else f"{100*v:.1f}") for k, v in vals.items()}
        star = "$^\\ast$" if r.sig else ""
        cells.append(f"{fmt['q']}{star} & {fmt['r']} & {fmt['t']} & {fmt['g']} & {100*r.mem:.0f}")
    r0 = C[C.ds == d].iloc[0]
    rows.append(f"{LABEL[d]} & {int(r0.R)} & {100*r0.full:.1f} & " + " & ".join(cells) + " \\\\")
open(OUT + "tab_classical.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")

# ---------------- Fig. 2: QAOA X vs XY ----------------
Q = pd.read_csv("results/qaoa_best.csv")
N = pd.read_csv("results/noise_depol.csv")
u_feas = 656 / comb(16, 9)
MX = {"x": ("X mixer", COL["blue"], "o", "-"), "xy": ("XY mixer", COL["orange"], "s", "--")}
fig, axes = plt.subplots(1, 3, figsize=(4.8, 1.65))
ax = axes[0]
for m, (lab, c, mk, ls) in MX.items():
    g = Q[Q.mixer == m].groupby("p").p_low1
    ax.errorbar(g.mean().index, g.mean(), yerr=g.std(), color=c, marker=mk, ls=ls, ms=3.5, capsize=1.5, label=lab + " (raw)")
ax.axhline(u_feas, color=COL["gray"], ls=(0, (5, 2)), lw=0.8)
ax.axhline(0.01, color=COL["gray"], ls="-.", lw=0.8)
ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("depth $p$"); ax.set_ylabel(r"$P(\mathrm{lowest}\ 1\%)$")
ax.set_ylim(0, 0.8); ax.set_title("(a) noiseless", loc="left", fontsize=7)

Np = N[N.p == 1].copy(); Np.loc[Np.noise == 0, "noise"] = 3e-5
for ax, col, yl, ttl in [(axes[1], "p_low1", r"$P(\mathrm{lowest}\ 1\%)$", "(b) depolarizing, $p=1$"),
                         (axes[2], "p_feasible", r"$P(|\mathbf{w}|=k)$", "(c) depolarizing, $p=1$")]:
    for m, (lab, c, mk, ls) in MX.items():
        g = Np[Np.mixer == m].groupby("noise")
        ax.plot(g[col].mean().index, g[col].mean(), color=c, marker=mk, ls=ls, ms=3)
        if col == "p_low1":
            ax.plot(g["ps_p_low1"].mean().index, g["ps_p_low1"].mean(), color=c, marker=mk, ms=3, ls=":",
                    mfc="white", label=f"{lab.split()[0]}, post-sel.")
    ax.set_xscale("log"); ax.set_xticks([3e-5, 1e-4, 1e-3, 1e-2], ["0", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$"])
    ax.minorticks_off(); ax.set_xlabel("two-qubit error $p_2$"); ax.set_ylabel(yl)
    ax.set_title(ttl, loc="left", fontsize=7)
axes[1].axhline(u_feas, color=COL["gray"], ls=(0, (5, 2)), lw=0.8)
axes[2].axhline(comb(16, 9) / 2**16, color=COL["gray"], ls="-.", lw=0.8)
axes[1].set_ylim(0, 0.45); axes[2].set_ylim(0, 1.05)
h0, l0 = axes[0].get_legend_handles_labels(); h1, l1 = axes[1].get_legend_handles_labels()
hu = [plt.Line2D([], [], color=COL["gray"], ls=(0, (5, 2)), lw=0.8), plt.Line2D([], [], color=COL["gray"], ls="-.", lw=0.8)]
fig.legend(h0 + h1 + hu, l0 + l1 + ["uniform feasible", "uniform"], loc="upper center", ncol=6, frameon=False,
           handlelength=2.0, columnspacing=0.9, fontsize=5.6)
fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9)); fig.savefig(OUT + "fig_qaoa.pdf"); plt.close(fig)

# ---------------- Table 2: X vs XY resources and quality ----------------
G = json.load(open("results/gate_cost.json"))
F = pd.read_csv("results/noise_fez.csv")
def sci(v):
    if v < 1e-10: return "$\\approx0$"
    m, e = f"{v:.1e}".split("e"); return f"${m}{{\\cdot}}10^{{{int(e)}}}$"


lines = []
for m, name in [("x", "X"), ("xy", "XY (Dicke)"), ("xyw", "XY (warm)")]:
    for p in (1, 2):
        gc = next(g for g in G if g["mixer"] == m and g["p"] == p)
        q = Q[(Q.mixer == m) & (Q.p == p)]
        f = F[(F.mixer == m) & (F.p == p)]
        lines.append(f"{name if p == 1 else ''} & {p} & {gc['all2all']['n_2q']} & {f.n_2q.mean():.0f} & "
                     f"{q.approx_ratio.mean():.3f} & {sci(q.p_opt.mean())} & {q.p_low1.mean():.2f} & "
                     f"{q.p_feasible.mean():.2f} & {f.p_feasible.mean():.2f} & {f.ps_p_low1.mean():.2f} \\\\")
open(OUT + "tab_qaoa.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")
print(open(OUT + "tab_classical.tex").read()); print(open(OUT + "tab_qaoa.tex").read())
