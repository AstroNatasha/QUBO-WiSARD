#!/usr/bin/env python3
"""
The compression view of the same results, and the design-parameter comparison.

The body of the paper measures selection quality: the accuracy gained over random
selection at a matched budget. That is the right quantity for asking whether the
objective works, and the wrong one for asking what the method is for. A
practitioner does not choose a budget and then ask what accuracy falls out; they
choose an accuracy they can afford to lose and ask how small the model can get.
This script restates the measurements that way, and reports what the two
front-end parameters do to the same trade.

Outputs:
    paper_neurocomputing/tables/compression_frontier.tex
    paper_neurocomputing/tables/design_parameters.tex
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper_neurocomputing"
NICE = {"PenDigits": "PenDigits", "LetterRecognition": "Letter Recognition",
        "Satimage": "Satimage"}


def frontier() -> None:
    d = pd.read_csv(Path(__file__).resolve().parent / "aggressive_detailed.csv")
    g = (d.groupby(["dataset", "kappa"])
           .agg(full=("acc_full", "mean"), qubo=("acc_qubo", "mean"),
                rand=("acc_random", "mean"), R=("n_rams", "max"),
                k=("k", "max"), mem=("mem_qubo", "mean")).reset_index())
    g["rm"] = 100 * (1 - g.k / g.R)
    g["mem_rm"] = 100 * (1 - g.mem)

    L = [r"\begin{table}[t]", r"\centering", r"\small",
         (r"\caption{How much of the classifier can be removed at a given accuracy "
          r"cost (Gaussian thermometer, $T=20$, $a=20$, 10 seeds). For each budget of "
          r"compression damage, the table gives the largest tested reduction whose "
          r"damage stays within it, for QUBO-WiSARD and for random selection at the "
          r"same budgets. \emph{Nodes} and \emph{Memory} are the percentages removed; "
          r"they track each other to within $4$ points throughout, which is why a "
          r"cardinality constraint is an adequate stand-in for a memory one. The "
          r"reductions are quantised by the node count, so with $R=16$ they move in "
          r"steps of $6.25$ points.}"),
         r"\label{tab:compression-frontier}",
         r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Damage & Dataset & \multicolumn{2}{c}{QUBO-WiSARD} & Random & Extra\\",
         r"budget & & Nodes & Memory & Nodes & removed\\", r"\midrule"]
    for i, thr in enumerate((0.01, 0.02, 0.05)):
        if i:
            L.append(r"\midrule")
        first = True
        for ds in ["PenDigits", "LetterRecognition", "Satimage"]:
            q = g[g.dataset == ds]
            okq = q[(q.full - q.qubo) <= thr]
            okr = q[(q.full - q.rand) <= thr]
            rq = okq.rm.max() if len(okq) else 0.0
            mq = okq.loc[okq.rm.idxmax(), "mem_rm"] if len(okq) else 0.0
            rr = okr.rm.max() if len(okr) else 0.0
            lab = f"$\\le {thr:.2f}$" if first else ""
            first = False
            L.append(f"{lab} & {NICE[ds]} & {rq:.1f}\\% & {mq:.1f}\\% & {rr:.1f}\\% & "
                     f"${rq - rr:+.1f}$\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "tables" / "compression_frontier.tex").write_text("\n".join(L))


def design() -> None:
    """What the two front-end parameters do to accuracy and to problem size."""
    t = pd.read_csv(ROOT / "experiments" / "tabular_T15_vs_T20" / "comparison_table.csv")
    t = t[t.k_ratio == 0.6]
    b = pd.read_csv(ROOT / "experiments" / "beta_sweep" / "beta_calibrated_detailed.csv")
    b = (b[b.kappa == 0.6].groupby(["dataset", "address_size"])
           .agg(R=("n_rams", "max"), acc=("acc_fixed", "mean")).reset_index())

    rows = []
    for ds in ["PenDigits", "LetterRecognition", "Satimage"]:
        r = t[t.dataset == ds].iloc[0]
        rows.append(("T", NICE[ds], int(r.R_T15), int(r.R_T20),
                     int(r.coup_T15), int(r.coup_T20), float(r.d_qubo)))
        q = b[b.dataset == ds]
        lo = q[q.address_size == 10].iloc[0]
        hi = q[q.address_size == 20].iloc[0]
        rows.append(("a", NICE[ds], int(lo.R), int(hi.R),
                     int(lo.R * (lo.R - 1) // 2), int(hi.R * (hi.R - 1) // 2),
                     float(hi.acc - lo.acc)))

    L = [r"\begin{table}[t]", r"\centering", r"\small",
         (r"\caption{What the two front-end parameters cost and buy, at $\kappa=0.6$ on "
          r"the tabular datasets. Raising the thermometer resolution $T$ from $15$ to "
          r"$20$ at $a=20$, and raising the address size $a$ from $10$ to $20$ at "
          r"$T=20$, both improve accuracy, but they move the size of the optimization "
          r"problem in opposite directions. $\Delta$acc is the change in compressed "
          r"accuracy.}"),
         r"\label{tab:design-parameters}",
         r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Change & Dataset & \multicolumn{2}{c}{$R$} & "
         r"\multicolumn{2}{c}{Couplers} & $\Delta$acc\\",
         r"\midrule"]
    prev = None
    for kind, ds, r0, r1, c0, c1, da in rows:
        if prev is not None and kind != prev:
            L.append(r"\midrule")
        head = (r"$T$: $15\!\to\!20$" if kind == "T" else r"$a$: $10\!\to\!20$") \
            if kind != prev else ""
        prev = kind
        L.append(f"{head} & {ds} & {r0} & {r1} & {c0} & {c1} & ${da:+.4f}$\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "tables" / "design_parameters.tex").write_text("\n".join(L))


if __name__ == "__main__":
    frontier(); design(); print("compression_frontier.tex e design_parameters.tex escritos")
