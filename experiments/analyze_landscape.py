"""Figure + table for the landscape analysis and the runtime comparison (TELO version)."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.style import COL, setup

setup()
L = pd.DataFrame(json.load(open("results/landscape.json")))
R = pd.DataFrame(json.load(open("results/runtime.json")))
# FALQON / DQI sampling costs (experiments/analyze_falqon_dqi.py), mapped to the enumerable-instance names
QMAP = {"letterA": "letter0", "letterE": "letter4", "letterM": "letter12", "pend0": "pendigits0", "pend7": "pendigits7"}
try:
    X = pd.DataFrame(json.load(open("results/runtime_quantum_extra.json")))
    X["instance"] = X.instance.map(QMAP)
    R = R.merge(X, on="instance", how="left")
except FileNotFoundError:
    pass
R = R.replace([np.inf], np.nan)

# ---------------- table: landscape summary ----------------
def q(s, fmt="{:.0f}"):
    f = lambda v: fmt.format(v).replace(",", "{,}").replace("%", "\\%")
    return f"{f(s.median())} [{f(s.min())}, {f(s.max())}]"
pct = "{:.1%}"
rows = [
    ("Local minima, 1-flip (all $2^{16}$ states)", q(L.flip_local_minima, "{:,.0f}")),
    ("\\quad of which feasible ($|\\mathbf w|=k$)", q(L.flip_local_minima_feasible, "{:,.0f}")),
    ("Local minima, swap (feasible set)", q(L.swap_local_minima)),
    ("Basin of the optimum, 1-flip descent", q(L.basin_flip, pct)),
    ("Basin of the optimum, swap descent", q(L.basin_swap, pct)),
    ("Descents ending feasible, 1-flip", q(L.flip_end_feasible, pct)),
    ("Fitness--distance correlation (feasible set)", q(L.fdc_feasible, "{:.2f}")),
]
open("paper_telo/tab_landscape.tex", "w").write(
    "\n".join(f"{a} & {b} \\\\" for a, b in rows) + "\n\\bottomrule\n")

# ---------------- table: runtime (ERT) ----------------
algs = [("random", "Uniform sampling", "penalty"), ("random_feas", "Uniform feasible sampling", "feasible"),
        ("ea_flip", "(1+1) EA, bit-flip mutation", "penalty"), ("sa_flip", "SA, single flips", "penalty"),
        ("ea_swap", "(1+1) EA, swap mutation", "feasible"), ("sa_swap", "SA, swaps", "feasible")]
num = lambda v: f"{v:,.0f}".replace(",", "{,}")
lines = []
for a, lab, _ in algs:
    so = R.get(f"{a}_succ_opt"); sl = R.get(f"{a}_succ_low")
    succ = "1.00" if so is None else f"{so.mean():.2f}"
    lines.append(f"{lab} & {num(R[a + '_opt'].median())} & {succ} & {R[a + '_low'].median():.1f} \\\\")
lines.append("\\midrule")
Q5 = R.dropna(subset=["qaoa_xy_p1_opt"])
for m, lab in [("x", "QAOA, X mixer"), ("xy", "QAOA, XY mixer (Dicke)")]:
    for p in (1, 2, 4):
        lines.append(f"{lab}, $p={p}$ & {num(Q5[f'qaoa_{m}_p{p}_opt'].median())} & -- & "
                     f"{Q5[f'qaoa_{m}_p{p}_low'].median():.1f} \\\\")
if "falqon_x_opt" in R:
    lines.append("\\midrule")
    for key, lab in [("falqon_x", "FALQON, X driver, 2nd order, 200 layers"),
                     ("falqon_xy", "FALQON, XY driver, 200 layers"),
                     ("dqi1", "DQI, $\\ell=1$"), ("dqi2", "DQI, $\\ell=2$ (post-selected)"),
                     ("dqi3", "DQI, $\\ell=3$ (post-selected)")]:
        lines.append(f"{lab} & {num(R[key + '_opt'].median())} & -- & {R[key + '_low'].median():.1f} \\\\")
open("paper_telo/tab_runtime.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")

# ---------------- figure: ERT to the optimum and to the lowest 1% ----------------
cats = [("random", "unif.", COL["orange"], "o"), ("random_feas", "unif.\nfeas.", COL["blue"], "o"),
        ("ea_flip", "EA\nflip", COL["orange"], "s"), ("sa_flip", "SA\nflip", COL["orange"], "s"),
        ("ea_swap", "EA\nswap", COL["blue"], "s"), ("sa_swap", "SA\nswap", COL["blue"], "s")] + \
       [(f"qaoa_x_p{p}", f"X\np={p}", COL["orange"], "D") for p in (1, 2, 4)] + \
       [(f"qaoa_xy_p{p}", f"XY\np={p}", COL["blue"], "D") for p in (1, 2, 4)] + \
       [("falqon_x", "X\n2nd", COL["orange"], "v"), ("falqon_xy", "XY", COL["blue"], "v")] + \
       [(f"dqi{l}", f"$\\ell$={l}", COL["orange"], "^") for l in (1, 2, 3)]
fig, axes = plt.subplots(2, 1, figsize=(5.6, 4.1), sharex=True)
rng = np.random.default_rng(0)
for ax, tgt, ttl in [(axes[0], "opt", "global optimum"), (axes[1], "low", r"lowest 1%")]:
    for i, (key, lab, c, mk) in enumerate(cats):
        v = R[f"{key}_{tgt}"].dropna().to_numpy()
        if key.startswith("random"):
            ax.scatter([i], [v[0]], color=c, marker=mk, s=28, zorder=3)
            continue
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=6, color=c, alpha=0.5, lw=0, marker=mk)
        ax.scatter([i], [np.median(v)], s=40, color=c, marker="_", lw=2, zorder=3)
    ax.set_yscale("log"); ax.set_xticks(range(len(cats)), [c[1] for c in cats], fontsize=6.5)
    for xv in (5.5, 11.5, 13.5):
        ax.axvline(xv, color=COL["axis"], lw=0.6, ls=":")
    ax.set_ylabel(f"expected evaluations\nto hit the {ttl}", fontsize=7)
    if tgt == "opt":
        for xc, txt in [(2.5, "classical heuristics (evaluations)"), (8.5, "QAOA (shots)"),
                        (12.5, "FALQON"), (15.0, "DQI")]:
            ax.text(xc, 1.03, txt, transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5, color=COL["axis"])
    ax.grid(axis="x", visible=False)
h = [plt.Line2D([], [], color=COL["orange"], marker="s", ls="", ms=4),
     plt.Line2D([], [], color=COL["blue"], marker="s", ls="", ms=4)]
fig.legend(h, ["penalty / full space", "feasibility preserving"], loc="lower center", ncol=2, frameon=False,
           fontsize=7)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig("figures/runtime.pdf"); plt.close(fig)
print(open("paper_telo/tab_landscape.tex").read()); print(open("paper_telo/tab_runtime.tex").read())
