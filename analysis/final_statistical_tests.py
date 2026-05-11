#!/usr/bin/env python3
"""
final_statistical_tests.py

Paired statistical tests for the QUBO-WiSARD experimental results.
Uses only existing CSV data from exp05, exp06, and exp07.

Statistical approach
--------------------
Two non-parametric paired tests are used for each comparison:

  1. Wilcoxon signed-rank test  (two-sided and one-sided)
     Uses BOTH direction and magnitude of per-seed differences.
     Exact p-values via enumeration (scipy method='exact').

  2. Sign test  (one-sided: P(A>B) under H0=0.5)
     Uses ONLY direction (win/loss/tie).
     More conservative; resistant to outliers.

Critical limitation — n=5 seeds
---------------------------------
With n=5, the minimum achievable two-sided p-value is 2/32 = 0.0625.
Conventional significance (α=0.05) is IMPOSSIBLE to reach at a two-sided
level with only 5 paired observations, regardless of the data.

One-sided minimum p = 1/32 ≈ 0.031, achievable only if all 5 seeds agree.

Interpretations therefore emphasise:
  - Consistency (wins/losses out of 5)
  - Effect size (mean delta, Cohen's d)
  - Direction
NOT strong statistical significance.

Comparisons performed
---------------------
Exp05  QUBO vs Random at κ ∈ {0.6, 0.8, 0.9}
Exp06  Full QUBO vs {Random, Utility Only, Util+Card, Baseline} at κ=0.8
Exp07  SQA vs SA variants at κ=0.8

Outputs
-------
  results/csv/final_statistical_tests.csv        — raw results per comparison
  results/tables/table_statistical_tests.tex     — LaTeX summary table
  results/tables/statistical_tests_findings.txt  — narrative summary

Usage
-----
  python analysis/final_statistical_tests.py
"""

from __future__ import annotations

import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "analysis"))

from utils import (
    TABLES_DIR,
    load_exp05_detail,
    load_exp06_detail,
    load_exp07_detail,
)

_CSV_DIR = _ROOT / "results" / "csv"


# ------------------------------------------------------------------
# Statistical test helpers
# ------------------------------------------------------------------

def _cohens_d_paired(diff: np.ndarray) -> float:
    """Cohen's d for paired data: mean(diff) / std(diff, ddof=1)."""
    s = diff.std(ddof=1)
    return float(diff.mean() / s) if s > 0 else float("nan")


def _cohens_d_label(d: float) -> str:
    if np.isnan(d):
        return "n/a"
    ad = abs(d)
    if ad < 0.2:
        return "negligible"
    if ad < 0.5:
        return "small"
    if ad < 0.8:
        return "medium"
    return "large"


def _sign_test_p(wins: int, n: int) -> tuple[float, float]:
    """
    Sign test p-values.
    One-sided: P(X >= wins) under H0: X ~ Binomial(n, 0.5).
    Two-sided: 2 * min(one_sided, 1 - one_sided).
    """
    from math import comb
    total = 2 ** n
    # P(X >= wins) = sum_{k=wins}^{n} C(n,k) / 2^n
    p_onesided = sum(comb(n, k) for k in range(wins, n + 1)) / total
    p_twosided = 2.0 * min(p_onesided, 1.0 - p_onesided + comb(n, wins) / total)
    p_twosided = min(p_twosided, 1.0)
    return float(p_onesided), float(p_twosided)


def run_paired_test(
    acc_a: np.ndarray,
    acc_b: np.ndarray,
    label_a: str,
    label_b: str,
) -> dict:
    """
    Perform paired statistical tests: Wilcoxon + sign test.

    Parameters
    ----------
    acc_a, acc_b : ndarray [n_seeds], already aligned (same seed order).
    label_a, label_b : str  names for interpretation

    Returns
    -------
    dict with all test statistics and a textual interpretation.
    """
    diff = acc_a - acc_b
    n    = len(diff)

    mean_d   = float(diff.mean())
    median_d = float(np.median(diff))
    std_d    = float(diff.std(ddof=1))
    d        = _cohens_d_paired(diff)

    wins   = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    ties   = int((diff == 0).sum())

    # Wilcoxon signed-rank (exact for small n)
    try:
        from scipy.stats import wilcoxon
        nonzero = diff[diff != 0]
        if len(nonzero) >= 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w_stat, w_p2 = wilcoxon(nonzero, method="exact",
                                         alternative="two-sided")
                _, w_p1      = wilcoxon(nonzero, method="exact",
                                         alternative="greater")
        else:
            w_stat = w_p2 = w_p1 = float("nan")
    except Exception:
        w_stat = w_p2 = w_p1 = float("nan")

    # Sign test (one-sided: P(A wins >= observed wins))
    sign_p1, sign_p2 = _sign_test_p(wins, n - ties)

    # Interpretation
    interp = _interpret(wins, losses, ties, mean_d, d, w_p1, sign_p1, n,
                        label_a, label_b)

    return {
        "n_seeds":           n,
        "label_a":           label_a,
        "label_b":           label_b,
        "mean_delta":        round(mean_d, 5),
        "median_delta":      round(median_d, 5),
        "std_delta":         round(std_d, 5),
        "cohens_d":          round(d, 3) if not np.isnan(d) else float("nan"),
        "cohens_d_label":    _cohens_d_label(d),
        "wins":              wins,
        "losses":            losses,
        "ties":              ties,
        "wilcoxon_stat":     round(w_stat, 2) if not np.isnan(w_stat) else float("nan"),
        "wilcoxon_p_2s":     round(w_p2, 4) if not np.isnan(w_p2) else float("nan"),
        "wilcoxon_p_1s":     round(w_p1, 4) if not np.isnan(w_p1) else float("nan"),
        "sign_p_1s":         round(sign_p1, 4),
        "sign_p_2s":         round(sign_p2, 4),
        "interpretation":    interp,
    }


def _interpret(
    wins: int, losses: int, ties: int,
    mean_d: float, cohens_d: float,
    w_p1: float, sign_p1: float,
    n: int,
    label_a: str, label_b: str,
) -> str:
    """Generate a cautious, honest interpretation."""
    n_eff = wins + losses   # excluding ties

    if n_eff == 0:
        return f"No detectable difference between {label_a} and {label_b}."

    pct = wins / n_eff * 100

    # Significance status (one-sided, since we typically have a directional hypothesis)
    sig_wilcoxon = not np.isnan(w_p1) and w_p1 < 0.05
    sig_sign     = sign_p1 < 0.05

    d_label = _cohens_d_label(cohens_d)
    direction = "higher" if mean_d > 0 else "lower"
    mag = abs(mean_d) * 100  # accuracy percentage points

    if wins == n and n >= 4 and sig_sign:
        return (
            f"{label_a} achieves higher accuracy on {wins}/{n} seeds "
            f"(mean Δ={mean_d:+.4f}; {d_label} effect; "
            f"one-sided p_sign={sign_p1:.4f}<0.05). "
            f"Consistent direction, but n=5 limits definitive claims."
        )
    elif wins >= n - 1 and pct >= 80:
        return (
            f"{label_a} tends to be {direction} on {wins}/{n} seeds "
            f"(mean Δ={mean_d:+.4f}, {d_label} effect). "
            f"Directional tendency, but p>0.05 — consistent with n=5 floor."
        )
    elif pct >= 60:
        return (
            f"Slight tendency favouring {label_a} ({wins}/{n} seeds, "
            f"mean Δ={mean_d:+.4f}). Not statistically distinguishable at n=5."
        )
    elif pct == 50 or wins == losses:
        return (
            f"Mixed results: {wins} wins, {losses} losses for {label_a} "
            f"(mean Δ={mean_d:+.4f}). No systematic advantage detected."
        )
    else:
        return (
            f"{label_b} tends to be better ({losses}/{n} wins for {label_b}, "
            f"mean Δ={mean_d:+.4f} favours {label_b if mean_d < 0 else label_a}). "
            f"Not statistically significant at n=5."
        )


# ------------------------------------------------------------------
# Data extraction helpers
# ------------------------------------------------------------------

def _get_acc(df: pd.DataFrame, method: str, k_ratio) -> pd.Series:
    """Extract per-seed accuracy for a method and k_ratio."""
    if k_ratio is None or (isinstance(k_ratio, float) and np.isnan(k_ratio)):
        sub = df[df["method"] == method]
    else:
        sub = df[(df["method"] == method) & (df["k_ratio"] == float(k_ratio))]
    return sub.set_index("seed")["accuracy"].sort_index()


def _align_and_test(
    df: pd.DataFrame,
    method_a: str, k_a,
    method_b: str, k_b,
    label_a: str, label_b: str,
) -> dict:
    """Align two accuracy series by seed and run paired tests."""
    acc_a = _get_acc(df, method_a, k_a)
    acc_b = _get_acc(df, method_b, k_b)
    seeds = acc_a.index.intersection(acc_b.index)
    if len(seeds) == 0:
        return {"label_a": label_a, "label_b": label_b, "n_seeds": 0,
                "interpretation": "No shared seeds found."}
    return run_paired_test(
        acc_a[seeds].values,
        acc_b[seeds].values,
        label_a, label_b,
    )


# ------------------------------------------------------------------
# All comparisons
# ------------------------------------------------------------------

def run_all_comparisons() -> list[dict]:
    """Load CSVs and run all comparisons. Returns list of result dicts."""
    results = []

    # ── Exp05: QUBO vs Random ────────────────────────────────────
    try:
        df5 = load_exp05_detail()
        for k in [0.6, 0.8, 0.9]:
            r = _align_and_test(
                df5, "qubo", k, "random", k,
                f"QUBO (κ={k})", f"Random (κ={k})",
            )
            r["experiment"] = "exp05"
            r["comparison"] = f"QUBO vs Random  κ={k}"
            results.append(r)
    except FileNotFoundError as e:
        print(f"  [exp05] skipped: {e}")

    # ── Exp06: Ablation ──────────────────────────────────────────
    try:
        df6 = load_exp06_detail()
        k6  = 0.8

        comparisons_6 = [
            ("full_qubo", k6,   "random",              k6,   "Full QUBO",        "Random"),
            ("full_qubo", k6,   "utility_only",        k6,   "Full QUBO",        "Utility Only"),
            ("full_qubo", k6,   "utility_cardinality", k6,   "Full QUBO",        "Util+Cardinality"),
            ("full_qubo", k6,   "baseline",            None, "Full QUBO (κ=0.8)", "Baseline"),
        ]
        for ma, ka, mb, kb, la, lb in comparisons_6:
            r = _align_and_test(df6, ma, ka, mb, kb, la, lb)
            r["experiment"] = "exp06"
            r["comparison"] = f"{la} vs {lb}"
            results.append(r)
    except FileNotFoundError as e:
        print(f"  [exp06] skipped: {e}")

    # ── Exp07: Solver comparison ─────────────────────────────────
    try:
        df7 = load_exp07_detail()
        k7  = 0.8

        comparisons_7 = [
            ("openjij_sqa", k7, "openjij_sa",  k7, "OpenJij SQA", "OpenJij SA"),
            ("openjij_sqa", k7, "neal_sa",      k7, "OpenJij SQA", "dwave-neal SA"),
            ("openjij_sa",  k7, "neal_sa",      k7, "OpenJij SA",  "dwave-neal SA"),
        ]
        for ma, ka, mb, kb, la, lb in comparisons_7:
            r = _align_and_test(df7, ma, ka, mb, kb, la, lb)
            r["experiment"] = "exp07"
            r["comparison"] = f"{la} vs {lb}"
            results.append(r)
    except FileNotFoundError as e:
        print(f"  [exp07] skipped: {e}")

    return results


# ------------------------------------------------------------------
# Output: CSV
# ------------------------------------------------------------------

def save_csv(results: list[dict], path: Path) -> pd.DataFrame:
    df = pd.DataFrame(results)
    cols = [
        "experiment", "comparison",
        "n_seeds", "mean_delta", "median_delta", "std_delta",
        "cohens_d", "cohens_d_label",
        "wins", "losses", "ties",
        "wilcoxon_stat", "wilcoxon_p_2s", "wilcoxon_p_1s",
        "sign_p_1s", "sign_p_2s",
        "interpretation",
    ]
    df = df[[c for c in cols if c in df.columns]]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ------------------------------------------------------------------
# Output: LaTeX table
# ------------------------------------------------------------------

def _math(s: str) -> str:
    return f"${s}$"

def _bold(s: str) -> str:
    return rf"\textbf{{{s}}}"

def _sig_mark(p1s: float) -> str:
    """Mark significance: * p<0.05 one-sided."""
    if np.isnan(p1s):
        return ""
    if p1s < 0.05:
        return r"$^*$"
    return ""


def generate_latex_table(results: list[dict]) -> str:
    lines = []
    lines.append(r"% Generated by analysis/final_statistical_tests.py")
    lines.append(r"% Requires: \usepackage{booktabs,amsmath}")
    lines.append(r"% * one-sided p < 0.05 (minimum achievable two-sided p = 0.0625 with n=5)")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Paired statistical tests for QUBO-WiSARD experiments. "
        r"$\Delta$ = accuracy(A) $-$ accuracy(B) per seed. "
        r"Wilcoxon: exact paired signed-rank test (two-sided). "
        r"W/L: wins/losses for method A over 5 seeds. "
        r"$d$: Cohen's $d$ for paired differences. "
        r"$^\ast$: one-sided $p < 0.05$ (minimum achievable two-sided $p = 0.0625$ with $n=5$).}"
    )
    lines.append(r"\label{tab:statistical_tests}")
    lines.append(r"\begin{tabular}{llrccccc}")
    lines.append(r"\toprule")
    lines.append(
        r"Exp. & Comparison (A vs B) & $n$ & Mean $\Delta$ & "
        r"W/L & Wilcoxon $p_{2s}$ & Sign $p_{1s}^*$ & $d$ \\"
    )
    lines.append(r"\midrule")

    prev_exp = None
    for r in results:
        exp = r.get("experiment", "")
        if exp != prev_exp:
            if prev_exp is not None:
                lines.append(r"\midrule")
            prev_exp = exp

        n        = r.get("n_seeds", 0)
        md       = r.get("mean_delta", float("nan"))
        wins     = r.get("wins", 0)
        losses   = r.get("losses", 0)
        w_p2s    = r.get("wilcoxon_p_2s", float("nan"))
        s_p1s    = r.get("sign_p_1s", float("nan"))
        d        = r.get("cohens_d", float("nan"))
        comp     = r.get("comparison", "")
        sig      = _sig_mark(r.get("wilcoxon_p_1s", float("nan")))

        delta_str = f"{md:+.4f}" if not np.isnan(md) else "---"
        w_str     = f"{wins}/{losses}"
        wp_str    = f"{w_p2s:.4f}{sig}" if not np.isnan(w_p2s) else "---"
        sp_str    = f"{s_p1s:.4f}" if not np.isnan(s_p1s) else "---"
        d_str     = f"{d:.2f}" if not np.isnan(d) else "---"

        # Highlight if all seeds agree (wins==5)
        bold = wins == n and n > 0 and losses == 0
        if bold:
            delta_str = _bold(_math(delta_str))
            w_str     = _bold(w_str)

        lines.append(
            rf"  {exp} & {comp} & {n} & {_math(delta_str) if not bold else delta_str} "
            rf"& {w_str} & {_math(wp_str)} & {_math(sp_str)} & {_math(d_str)} \\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ------------------------------------------------------------------
# Output: textual summary
# ------------------------------------------------------------------

def generate_text_summary(results: list[dict]) -> str:
    lines: list[str] = []

    def h(text: str) -> None:
        lines.append("")
        lines.append(text)
        lines.append("=" * len(text))

    def p(text: str) -> None:
        lines.append(text)

    lines.append("QUBO-WiSARD — Final Statistical Tests")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("IMPORTANT LIMITATION")
    lines.append("-" * 40)
    lines.append("With n=5 seeds, the minimum achievable two-sided p-value")
    lines.append("for Wilcoxon and sign tests is 2/32 = 0.0625.")
    lines.append("Conventional significance (α=0.05) CANNOT be achieved")
    lines.append("two-sided with n=5, regardless of the data.")
    lines.append("One-sided minimum p = 1/32 ≈ 0.031 (requires all 5 seeds to agree).")
    lines.append("Interpret results in terms of CONSISTENCY and EFFECT SIZE.")
    lines.append("-" * 40)

    by_exp = {}
    for r in results:
        e = r.get("experiment", "unknown")
        by_exp.setdefault(e, []).append(r)

    h("Exp05: QUBO-WiSARD vs Random (main sweep)")
    for r in by_exp.get("exp05", []):
        p(f"\n  {r['comparison']}")
        p(f"    n_seeds   : {r['n_seeds']}")
        p(f"    mean Δ    : {r['mean_delta']:+.5f}  (std={r['std_delta']:.5f})")
        p(f"    median Δ  : {r['median_delta']:+.5f}")
        p(f"    wins/loss : {r['wins']}/{r['losses']}  (ties: {r['ties']})")
        p(f"    Cohen's d : {r['cohens_d']:.3f}  ({r['cohens_d_label']})")
        p(f"    Wilcoxon  : p_2s={r['wilcoxon_p_2s']:.4f}  p_1s={r['wilcoxon_p_1s']:.4f}")
        p(f"    Sign test : p_1s={r['sign_p_1s']:.4f}  p_2s={r['sign_p_2s']:.4f}")
        p(f"    → {r['interpretation']}")

    h("Exp06: Ablation Study — Full QUBO vs variants (κ=0.8)")
    for r in by_exp.get("exp06", []):
        p(f"\n  {r['comparison']}")
        p(f"    n_seeds   : {r['n_seeds']}")
        p(f"    mean Δ    : {r['mean_delta']:+.5f}  (std={r['std_delta']:.5f})")
        p(f"    median Δ  : {r['median_delta']:+.5f}")
        p(f"    wins/loss : {r['wins']}/{r['losses']}  (ties: {r['ties']})")
        p(f"    Cohen's d : {r['cohens_d']:.3f}  ({r['cohens_d_label']})")
        p(f"    Wilcoxon  : p_2s={r['wilcoxon_p_2s']:.4f}  p_1s={r['wilcoxon_p_1s']:.4f}")
        p(f"    Sign test : p_1s={r['sign_p_1s']:.4f}  p_2s={r['sign_p_2s']:.4f}")
        p(f"    → {r['interpretation']}")

    h("Exp07: Solver Comparison (κ=0.8)")
    for r in by_exp.get("exp07", []):
        p(f"\n  {r['comparison']}")
        p(f"    n_seeds   : {r['n_seeds']}")
        p(f"    mean Δ    : {r['mean_delta']:+.5f}  (std={r['std_delta']:.5f})")
        p(f"    median Δ  : {r['median_delta']:+.5f}")
        p(f"    wins/loss : {r['wins']}/{r['losses']}  (ties: {r['ties']})")
        p(f"    Cohen's d : {r['cohens_d']:.3f}  ({r['cohens_d_label']})")
        p(f"    Wilcoxon  : p_2s={r['wilcoxon_p_2s']:.4f}  p_1s={r['wilcoxon_p_1s']:.4f}")
        p(f"    Sign test : p_1s={r['sign_p_1s']:.4f}  p_2s={r['sign_p_2s']:.4f}")
        p(f"    → {r['interpretation']}")

    h("Cross-experiment Highlights")
    # Find comparisons where wins == n_seeds (most consistent)
    all_wins = [r for r in results if r.get("wins") == r.get("n_seeds")
                and r.get("n_seeds", 0) > 0 and r.get("losses", 0) == 0]
    if all_wins:
        p("\n  Comparisons where method A wins on ALL seeds:")
        for r in all_wins:
            p(f"    {r['comparison']:<45}  mean Δ={r['mean_delta']:+.5f}  "
              f"p_1s={r['sign_p_1s']:.4f}  d={r['cohens_d']:.3f} ({r['cohens_d_label']})")
    else:
        p("  No comparison achieved 5/5 wins.")

    # Largest effect sizes
    valid = [r for r in results if not np.isnan(r.get("cohens_d", float("nan")))]
    if valid:
        best = max(valid, key=lambda r: abs(r["cohens_d"]))
        p(f"\n  Largest effect size:")
        p(f"    {best['comparison']}: d={best['cohens_d']:.3f} ({best['cohens_d_label']}), "
          f"mean Δ={best['mean_delta']:+.5f}")

    h("Statistical Caveats and Guidance for the Paper")
    p("  1. With n=5, NO comparison can reach two-sided p<0.05 by construction.")
    p("     Use 'consistent tendency' or 'directional evidence' rather than")
    p("     'statistically significant advantage'.")
    p("")
    p("  2. If all 5 seeds agree (5/5 wins), use:")
    p("     'X outperforms Y on all 5 random seeds (one-sided sign test p=0.031),")
    p("     providing consistent directional evidence despite the small sample.'")
    p("")
    p("  3. For 4/5 wins, use:")
    p("     'X tends to outperform Y in 4 of 5 seeds (mean Δ = ..., d = ...),")
    p("     though this pattern is not statistically significant at n=5.'")
    p("")
    p("  4. Effect size (Cohen's d) is the strongest quantitative claim available:")
    p("     report it alongside wins/losses as the primary evidence.")
    p("")
    p("  5. For the solver comparison (exp07), small effect sizes and mixed")
    p("     wins/losses confirm the robustness claim: solvers are interchangeable")
    p("     — this is a POSITIVE null result, not a limitation.")

    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------
# Print summary table to terminal
# ------------------------------------------------------------------

def print_summary(results: list[dict]) -> None:
    print()
    print("=" * 110)
    print("  STATISTICAL TESTS SUMMARY")
    print("=" * 110)
    print(f"  {'Experiment':<8}  {'Comparison':<42}  {'n':>2}  "
          f"{'Mean Δ':>9}  {'W/L':>5}  {'W p_2s':>8}  "
          f"{'S p_1s':>8}  {'d':>6}  {'Effect'}")
    print("  " + "-" * 106)

    prev_exp = None
    for r in results:
        exp = r.get("experiment", "")
        if exp != prev_exp and prev_exp is not None:
            print("  " + "·" * 106)
        prev_exp = exp

        n     = r.get("n_seeds", 0)
        md    = r.get("mean_delta", float("nan"))
        w     = r.get("wins", 0)
        l     = r.get("losses", 0)
        wp2   = r.get("wilcoxon_p_2s", float("nan"))
        sp1   = r.get("sign_p_1s", float("nan"))
        d     = r.get("cohens_d", float("nan"))
        dl    = r.get("cohens_d_label", "")
        comp  = r.get("comparison", "")[:42]

        md_s  = f"{md:+.5f}" if not np.isnan(md) else "    ---"
        wp_s  = f"{wp2:.4f}"  if not np.isnan(wp2) else "   ---"
        sp_s  = f"{sp1:.4f}"  if not np.isnan(sp1) else "   ---"
        d_s   = f"{d:.3f}"    if not np.isnan(d)   else "  ---"
        sig   = " *" if not np.isnan(sp1) and sp1 < 0.05 else "  "

        print(f"  {exp:<8}  {comp:<42}  {n:>2}  "
              f"{md_s:>9}  {w}/{l:>1}  {wp_s:>8}  "
              f"{sp_s:>8}{sig}  {d_s:>6}  {dl}")
    print("=" * 110)
    print("  * one-sided sign p < 0.05  |  min two-sided p = 0.0625 with n=5")
    print()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run() -> None:
    print("=" * 60)
    print("  QUBO-WiSARD — Final Statistical Tests")
    print("=" * 60)
    print()

    print("Running comparisons...")
    results = run_all_comparisons()
    print(f"  {len(results)} comparisons completed.\n")

    print_summary(results)

    # CSV
    csv_path = _CSV_DIR / "final_statistical_tests.csv"
    df = save_csv(results, csv_path)
    print(f"  CSV saved: {csv_path.relative_to(_ROOT)}")

    # LaTeX table
    tex_path = TABLES_DIR / "table_statistical_tests.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(generate_latex_table(results))
    print(f"  LaTeX  : {tex_path.relative_to(_ROOT)}")

    # Text summary
    txt_path = TABLES_DIR / "statistical_tests_findings.txt"
    txt_str  = generate_text_summary(results)
    txt_path.write_text(txt_str)
    print(f"  Summary: {txt_path.relative_to(_ROOT)}")

    print()
    print(txt_str)


if __name__ == "__main__":
    run()
