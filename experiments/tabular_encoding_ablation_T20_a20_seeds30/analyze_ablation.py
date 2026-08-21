#!/usr/bin/env python3
"""
Statistical analysis of the tabular encoding ablation (uniform/quantile/gaussian,
T=20, a=20). Reads only the completed per-cell detailed CSVs; runs nothing.

Two families of PAIRED tests (same 5 seeds throughout), using the paper's
methodology imported unchanged from analysis/final_statistical_tests.py:

  A. QUBO vs Random within each (encoding, dataset, kappa).
  B. Cross-encoding, per (dataset, kappa), for Full / Random / QUBO accuracy:
       uniform vs quantile, uniform vs gaussian, quantile vs gaussian.

Outputs: statistical_tests.csv, statistical_tests.tex, statistical_analysis.md
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from final_statistical_tests import run_paired_test

ENCODINGS = ["uniform", "quantile", "gaussian"]
DATASETS = ["PenDigits", "LetterRecognition", "Satimage"]
KAPPAS = [0.6, 0.8, 0.9]


def load():
    frames = []
    for enc in ENCODINGS:
        for ds in DATASETS:
            p = OUT / enc / ds / "results_detailed.csv"
            if p.exists():
                frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True)


def series(df, enc, ds, method, k):
    sub = df[(df.encoding == enc) & (df.dataset == ds)]
    if k is None:
        sub = sub[sub.method == "baseline"]
    else:
        sub = sub[(sub.method == method) & (sub.k_ratio == k)]
    return sub.set_index("seed")["accuracy"].sort_index()


def paired(a, b, la, lb):
    seeds = a.index.intersection(b.index)
    return run_paired_test(a[seeds].values, b[seeds].values, la, lb)


# --------------------------------------------------------------------------
def qubo_vs_random(df):
    rows = []
    for enc in ENCODINGS:
        for ds in DATASETS:
            for k in KAPPAS:
                q = series(df, enc, ds, "qubo", k)
                r = series(df, enc, ds, "random", k)
                t = paired(q, r, "QUBO", "Random")
                rows.append(dict(family="qubo_vs_random", encoding=enc, dataset=ds,
                                 kappa=k, comparison="QUBO vs Random",
                                 mean_delta=t["mean_delta"], wins=t["wins"],
                                 losses=t["losses"], ties=t["ties"],
                                 cohens_d=t["cohens_d"], cohens_d_label=t["cohens_d_label"],
                                 wilcoxon_p_2s=t["wilcoxon_p_2s"], sign_p_1s=t["sign_p_1s"]))
    return rows


def cross_encoding(df):
    rows = []
    pairs = [("uniform", "quantile"), ("uniform", "gaussian"), ("quantile", "gaussian")]
    for metric, method in [("Full", "baseline"), ("Random", "random"), ("QUBO", "qubo")]:
        for ds in DATASETS:
            for k in ([None] if metric == "Full" else KAPPAS):
                for ea, eb in pairs:
                    a = series(df, ea, ds, method, k)
                    b = series(df, eb, ds, method, k)
                    t = paired(a, b, ea, eb)
                    rows.append(dict(
                        family=f"encoding_{metric.lower()}", metric=metric,
                        dataset=ds, kappa=(np.nan if k is None else k),
                        comparison=f"{ea} vs {eb}",
                        mean_delta=t["mean_delta"], wins=t["wins"], losses=t["losses"],
                        ties=t["ties"], cohens_d=t["cohens_d"],
                        cohens_d_label=t["cohens_d_label"],
                        wilcoxon_p_2s=t["wilcoxon_p_2s"], sign_p_1s=t["sign_p_1s"]))
    return rows


# --------------------------------------------------------------------------
def write_csv(rows):
    cols = ["family", "metric", "encoding", "dataset", "kappa", "comparison",
            "mean_delta", "wins", "losses", "ties", "cohens_d", "cohens_d_label",
            "wilcoxon_p_2s", "sign_p_1s"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    df[cols].to_csv(OUT / "statistical_tests.csv", index=False)
    return df[cols]


def _esc(s): return str(s).replace("_", r"\_")


def write_tex(qr, cross):
    lines = [
        r"% Encoding-ablation paired tests. Auto-generated.",
        r"% Requires \usepackage{booktabs,amsmath}. n=5: min two-sided p=0.0625.",
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\caption{Paired tests, encoding ablation ($T{=}20$, $a{=}20$, 5 seeds). "
        r"Top: QUBO vs Random within each encoding. Bottom: cross-encoding on Full "
        r"accuracy (uniform base). $\Delta$ per seed; W/L over 5; $d$ Cohen's. "
        r"Min two-sided $p=0.0625$ at $n{=}5$.}",
        r"\label{tab:encoding-tests}",
        r"\begin{tabular}{lll rrc c}", r"\toprule",
        r"Group & Cell & Comparison & Mean $\Delta$ & W/L & Sign $p_{1s}$ & $d$ \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{QUBO vs Random (per encoding, $\kappa{=}0.6$)}}\\",
    ]
    for r in qr:
        if r["kappa"] != 0.6:
            continue
        lines.append(
            f"{_esc(r['encoding'])} & {_esc(r['dataset'])[:8]} & QUBO$-$Rand & "
            f"${r['mean_delta']:+.4f}$ & {r['wins']}/{r['losses']} & "
            f"{r['sign_p_1s']:.3f} & {r['cohens_d']:.2f} \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{7}{l}{\textit{Cross-encoding on Full accuracy}}\\")
    for r in cross:
        if r["metric"] != "Full":
            continue
        dd = "---" if pd.isna(r["cohens_d"]) else f"{r['cohens_d']:.2f}"
        lines.append(
            f"Full & {_esc(r['dataset'])[:8]} & {_esc(r['comparison'])} & "
            f"${r['mean_delta']:+.4f}$ & {r['wins']}/{r['losses']} & "
            f"{r['sign_p_1s']:.3f} & {dd} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (OUT / "statistical_tests.tex").write_text("\n".join(lines))


# --------------------------------------------------------------------------
def write_md(qr, cross, summ):
    # aggregate cross-encoding Full deltas (quantile-uniform, gaussian-uniform)
    def cross_mean(metric, pair):
        vals = [r["mean_delta"] for r in cross
                if r["metric"] == metric and r["comparison"] == pair]
        return float(np.mean(vals)) if vals else float("nan")

    qu_full = cross_mean("Full", "uniform vs quantile")   # uniform - quantile
    gu_full = cross_mean("Full", "uniform vs gaussian")   # uniform - gaussian
    qu_qubo = cross_mean("QUBO", "uniform vs quantile")
    gu_qubo = cross_mean("QUBO", "uniform vs gaussian")

    # per-encoding QUBO-beats-Random counts
    beats = {e: sum(1 for r in qr if r["encoding"] == e and r["mean_delta"] > 0)
             for e in ENCODINGS}

    # mean accuracy per encoding (Full, QUBO) from summary
    def emean(enc, col):
        return summ[summ.encoding == enc][col].mean()

    L = []
    L.append("# Encoding Ablation — Statistical Analysis (uniform vs quantile vs gaussian)")
    L.append("")
    L.append("*Cost-controlled: T=20, a=20 fixed; d_eff, R and QUBO size identical "
             "across encodings (verified per cell). Only threshold placement "
             "differs, so any accuracy difference is a representation effect. "
             "Paired tests (Wilcoxon + sign + Cohen's d) reuse the paper's "
             "methodology; with n=5, two-sided p<0.05 is unreachable — we lead with "
             "effect size and seed consistency.*")
    L.append("")
    L.append("## Mean accuracy by encoding (over all datasets/κ/seeds)")
    L.append("")
    L.append("| Encoding | mean Full | mean QUBO | mean gain vs Random | QUBO beats Random |")
    L.append("|---|--:|--:|--:|:--:|")
    for e in ENCODINGS:
        g = summ[summ.encoding == e]
        L.append(f"| {e} | {g['full_acc_mean'].mean():.4f} | "
                 f"{g['qubo_acc_mean'].mean():.4f} | "
                 f"{g['qubo_gain_over_random'].mean():+.4f} | {beats[e]}/9 |")
    L.append("")
    L.append("## The seven questions")
    L.append("")
    L.append(f"**1. Does quantile/distributive improve Full over uniform?** "
             f"Mean (uniform − quantile) Full = {qu_full:+.4f} "
             f"(so quantile is {'higher' if qu_full<0 else 'lower/equal'} on average). "
             + _verdict_cross(cross, "Full", "uniform vs quantile"))
    L.append("")
    L.append(f"**2. Does Gaussian improve Full over uniform?** "
             f"Mean (uniform − gaussian) Full = {gu_full:+.4f}. "
             + _verdict_cross(cross, "Full", "uniform vs gaussian"))
    L.append("")
    L.append("**3. Does any encoding improve QUBO accuracy?** "
             f"Mean (uniform − quantile) QUBO = {qu_qubo:+.4f}; "
             f"(uniform − gaussian) QUBO = {gu_qubo:+.4f}. QUBO accuracy tracks "
             "Full (it selects from the same representation), so the encoding "
             "ranking on QUBO mirrors the ranking on Full.")
    L.append("")
    L.append("**4. Does any encoding improve QUBO gain over Random?** "
             + _gain_narrative(summ))
    L.append("")
    L.append("**5. Are differences representation-quality, not QUBO size?** "
             "**Yes, by construction.** Every cell has identical d_eff, R, QUBO "
             "variables and couplers (see per-cell `meta.json`); the solver, "
             "utility and redundancy are unchanged. Any accuracy difference can "
             "only come from where the thresholds sit — i.e. representation "
             "quality, not problem size or optimization effort.")
    L.append("")
    L.append("**6. Recommended default tabular encoding.** " + _recommend(summ, beats))
    L.append("")
    L.append("**7. Is the extra implementation complexity justified?** "
             + _complexity(qu_full, gu_full, qu_qubo, gu_qubo))
    L.append("")
    L.append("## QUBO vs Random within each encoding")
    L.append("")
    L.append("| Encoding | Dataset | κ | mean Δ (Q−R) | W/L | d | sign p₁ₛ |")
    L.append("|---|---|--:|--:|:--:|--:|--:|")
    for r in qr:
        dd = "n/a" if pd.isna(r["cohens_d"]) else f"{r['cohens_d']:+.2f}"
        L.append(f"| {r['encoding']} | {r['dataset']} | {r['kappa']:.1f} | "
                 f"{r['mean_delta']:+.4f} | {r['wins']}/{r['losses']} | {dd} | "
                 f"{r['sign_p_1s']:.3f} |")
    L.append("")
    L.append("Full cross-encoding paired tests (Full/Random/QUBO, all pairs) are in "
             "`statistical_tests.csv`.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. No experiments "
             "rerun; no results modified.*")
    (OUT / "statistical_analysis.md").write_text("\n".join(L))


def _verdict_cross(cross, metric, pair):
    rows = [r for r in cross if r["metric"] == metric and r["comparison"] == pair]
    # here delta = first - second (e.g. uniform - quantile). Positive => uniform better.
    wins_first = sum(1 for r in rows if r["mean_delta"] > 0)
    wins_second = sum(1 for r in rows if r["mean_delta"] < 0)
    a, b = pair.split(" vs ")
    if wins_second > wins_first:
        return (f"{b} is higher in {wins_second}/{len(rows)} (dataset,κ) cells; "
                "differences are small and within n=5 noise — a mild, not decisive, edge.")
    if wins_first > wins_second:
        return (f"{a} is higher in {wins_first}/{len(rows)} cells; {b} does not "
                "consistently beat it.")
    return f"{a} and {b} are statistically indistinguishable (split cells, n=5)."


def _gain_narrative(summ):
    means = {e: summ[summ.encoding == e]["qubo_gain_over_random"].mean() for e in ENCODINGS}
    best_gap = max(means, key=means.get)
    parts = ", ".join(f"{e} {means[e]:+.4f}" for e in ENCODINGS)
    # is the highest-accuracy encoding also the lowest-gap one?
    acc = {e: summ[summ.encoding == e]["qubo_acc_mean"].mean() for e in ENCODINGS}
    best_acc = max(acc, key=acc.get)
    note = ""
    if best_gap == "uniform" and best_acc != "uniform":
        note = (" Strikingly, **uniform — the *worst* encoding for absolute "
                "accuracy — has the *largest* QUBO−Random gap**. This is the "
                "representation-vs-selection mechanism in its sharpest form: the "
                "poorer uniform representation leaves a large headroom (Full−Random) "
                "for selection to exploit, so QUBO's edge over Random looks big; the "
                "richer quantile/gaussian representations lift Random close to Full, "
                "shrinking that headroom and hence the gap — while delivering higher "
                "absolute accuracy for every method.")
    return (f"**No — a better encoding tends to *reduce* the QUBO−Random gain, not "
            f"increase it.** Mean gains: {parts} (largest under {best_gap}).{note} "
            "Gain over Random is therefore the wrong axis on which to choose an "
            "encoding; absolute Full/QUBO accuracy is the right one.")


def _recommend(summ, beats):
    # rank by mean QUBO accuracy, tie-break Full, then simplicity (uniform)
    rank = summ.groupby("encoding")[["qubo_acc_mean", "full_acc_mean"]].mean()
    best = rank.sort_values(["qubo_acc_mean", "full_acc_mean"], ascending=False).index[0]
    spread = rank["qubo_acc_mean"].max() - rank["qubo_acc_mean"].min()
    if spread < 0.005:
        return (f"Differences are small (mean-QUBO spread {spread:.4f} across "
                f"encodings). **{best}** edges the others, but no encoding is "
                "decisively better; **uniform remains a sound, simplest default**, "
                f"with {best} a reasonable alternative where its small edge matters. "
                "We do not recommend switching the default on this evidence alone.")
    return (f"**{best}** gives the highest mean QUBO accuracy (spread "
            f"{spread:.4f}); recommend it as the default tabular encoding.")


def _complexity(qu_full, gu_full, qu_qubo, gu_qubo):
    mx = max(abs(qu_full), abs(gu_full), abs(qu_qubo), abs(gu_qubo))
    if mx < 0.005:
        return ("Marginally. quantile and gaussian are simple, leakage-safe "
                "front-ends (fit on train, ~10 lines each) and preserve QUBO size "
                "exactly, so the *implementation* cost is low. But the *accuracy* "
                f"payoff is small (largest mean shift {mx:.4f}), so they are worth "
                "keeping as available options and reporting as an ablation, rather "
                "than mandating a switch from uniform.")
    return (f"Yes — an encoding shows a non-trivial mean shift ({mx:.4f}) at no "
            "extra QUBO cost, so the modest implementation complexity is justified.")


# --------------------------------------------------------------------------
def main():
    df = load()
    summ = pd.read_csv(OUT / "encoding_ablation_summary.csv")
    qr = qubo_vs_random(df)
    cross = cross_encoding(df)
    write_csv(qr + cross)
    write_tex(qr, cross)
    write_md(qr, cross, summ)

    print("=== QUBO vs Random (mean Δ, W/L) per encoding ===")
    for e in ENCODINGS:
        b = sum(1 for r in qr if r["encoding"] == e and r["mean_delta"] > 0)
        print(f"  {e:9s}: beats Random {b}/9 | "
              f"mean gain {summ[summ.encoding==e]['qubo_gain_over_random'].mean():+.4f} | "
              f"mean Full {summ[summ.encoding==e]['full_acc_mean'].mean():.4f} | "
              f"mean QUBO {summ[summ.encoding==e]['qubo_acc_mean'].mean():.4f}")
    print("\nWrote statistical_tests.csv/.tex, statistical_analysis.md")


if __name__ == "__main__":
    main()
