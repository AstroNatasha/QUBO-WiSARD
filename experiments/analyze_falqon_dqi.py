"""Figures/tables for FALQON (first/second order) and DQI (TELO version)."""

import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.style import COL, setup

setup()
rows = []
for f in glob.glob("results/falqon_*.json"):
    if "noise" in f:
        continue
    for r in json.load(open(f)):
        for L, s in r["snapshots"].items():
            rows.append(dict(instance=r["instance"], mixer=r["mixer"], dt=r["dt"], order=r["order"], L=int(L),
                             so=r["rule"].count("so"), nA=r["n_terms"]["A"], nB=r["n_terms"]["B"],
                             nC=r["n_terms"]["C"], **s))
F = pd.DataFrame(rows)
F.to_csv("results/falqon.csv", index=False)
Q = pd.read_csv("results/qaoa_best.csv")

# ---------------- Fig: FALQON convergence vs layers, QAOA reference ----------------
fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.0), sharey=True)
dts = {"x": [0.01, 0.02, 0.04], "xy": [0.1, 0.2, 0.4]}
cols = [COL["blue"], COL["orange"], COL["aqua"]]
for ax, mixer, ttl in [(axes[0], "x", "X driver (penalty)"), (axes[1], "xy", "XY driver (Dicke start)")]:
    for dt, c in zip(dts[mixer], cols):
        for order, ls in [(1, "--"), (2, "-")]:
            g = F[(F.mixer == mixer) & (F.dt == dt) & (F.order == order)].groupby("L").p_low1.mean()
            ax.plot(g.index, g.values, color=c, ls=ls, lw=1.2,
                    label=f"$\\Delta t={dt}$, {'2nd' if order == 2 else '1st'}")
    q = Q[Q.mixer == mixer].groupby("p").p_low1.mean()
    ax.plot(q.index, q.values, color=COL["axis"], marker="D", ms=3.5, ls=":", lw=0.9, label="QAOA (optimised)")
    ax.set_xscale("log"); ax.set_xlabel("layers"); ax.set_title(ttl, fontsize=8)
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2,
              handlelength=2.0, labelspacing=0.3, columnspacing=1.0)
axes[0].set_ylabel(r"$P(\mathrm{lowest}\ 1\%)$")
axes[0].set_ylim(0, 0.95)
fig.tight_layout(); fig.savefig("figures/falqon.pdf"); plt.close(fig)

# ---------------- Table: FALQON summary ----------------
lines = []
for mixer, name, cnot_layer, cnot0 in [("x", "X", 240, 0), ("xy", "XY", 304, 564)]:
    for dt in sorted(F[F.mixer == mixer].dt.unique()):
        for order in (1, 2):
            g = F[(F.mixer == mixer) & (F.dt == dt) & (F.order == order)]
            a = g[g.L == 200]; b = g[g.L == 50]
            lines.append(f"{name} & {dt:g} & {order} & {b.p_low1.mean():.2f} & {a.p_low1.mean():.2f} & "
                         f"{a.p_opt.mean():.3f} & {a.approx_ratio.mean():.3f} & {a.p_feasible.mean():.2f} & "
                         f"{a.so.mean():.0f} \\\\")
    if mixer == "x":
        lines.append("\\midrule")
open("paper_telo/tab_falqon.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")

# ---------------- Table: DQI ----------------
D = pd.DataFrame(json.load(open("results/dqi.json")))
lines = []
for ell, g in D.groupby("ell"):
    a = g.iloc[0]
    cc = g.ket_stage_counts.dropna().iloc[0] if "ket_stage_counts" in g and g.ket_stage_counts.notna().any() else None
    fmt = lambda v: f"{v / 1e6:.2f}\\,M" if v >= 1e6 else f"{v / 1e3:.0f}\\,k"
    stages = " & ".join(fmt(cc[s]["counts"].get("cnot", 0)) for s in ("prepare", "syndrome", "decode")) if cc else "-- & -- & --"
    lines.append(f"{ell} & {int(a.qubits)} & {g.p_success.mean():.2f} & {g.approx_ratio.mean():.3f} & "
                 f"{g.p_opt.mean() * 1e5:.1f} & {g.p_low1.mean():.3f} & {g.p_feasible.mean():.2f} & {stages} \\\\")
open("paper_telo/tab_dqi.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")
print(open("paper_telo/tab_falqon.tex").read()); print(open("paper_telo/tab_dqi.tex").read())

# ---------------- runtime additions (for analyze_landscape) ----------------
add = []
for inst in F.instance.unique():
    row = dict(instance=inst)
    for mixer, dt in [("x", 0.04), ("xy", 0.1)]:
        a = F[(F.instance == inst) & (F.mixer == mixer) & (F.dt == dt) & (F.order == 2) & (F.L == 200)].iloc[0]
        row[f"falqon_{mixer}_opt"] = 1 / a.p_opt if a.p_opt > 0 else np.inf
        row[f"falqon_{mixer}_low"] = 1 / a.p_low1
    for ell in (1, 2, 3):
        a = D[(D.instance == inst) & (D.ell == ell)].iloc[0]
        row[f"dqi{ell}_opt"] = 1 / (a.p_opt * a.p_success)
        row[f"dqi{ell}_low"] = 1 / (a.p_low1 * a.p_success)
    add.append(row)
json.dump(add, open("results/runtime_quantum_extra.json", "w"), indent=1)

# ---------------- Table: FALQON under depolarizing noise ----------------
rows = []
for f in glob.glob("results/falqon_noise_*_depol*.json"):
    rows += json.load(open(f))
N = pd.DataFrame(rows)
N = N[N.noise.astype(float) > 0]
lines = []
for mixer, name, dt in [("x", "X, 2nd order, $\\Delta t=0.04$", 0.04), ("xy", "XY, 2nd order, $\\Delta t=0.2$", 0.2)]:
    for L in (10, 30):
        g = N[(N.mixer == mixer) & (N.layers == L)]
        base = F[(F.mixer == mixer) & (F.dt == dt) & (F.order == 2) & (F.L == L) &
                 (F.instance.isin(g.instance.unique()))].p_low1.mean()
        cells = []
        for nz in ("0.0001", "0.001"):
            h = g[g.noise == nz]
            cells.append(f"{h.p_low1.mean():.3f} & {h.ps_p_low1.mean():.3f}")
        n2 = f"{g.n_2q.mean():,.0f}".replace(",", "{,}")
        lines.append(f"{name if L == 10 else ''} & {L} & {n2} & {base:.3f} & " + " & ".join(cells) + " \\\\")
open("paper_telo/tab_falqon_noise.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")
print(open("paper_telo/tab_falqon_noise.tex").read())
