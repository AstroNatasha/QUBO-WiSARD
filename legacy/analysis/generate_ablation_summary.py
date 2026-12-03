#!/usr/bin/env python3
"""
Generate a textual summary of the QUBO objective ablation study (exp06).

The summary explicitly answers the three scientific questions posed:

  Q1. Does the redundancy term improve selection over cardinality-only QUBO?
  Q2. Does the full formulation outperform all simplified variants?
  Q3. Is the QUBO gain purely from sparsity or from inter-RAM interactions?

Output: results/tables/ablation_findings.txt

Usage
-----
python analysis/generate_ablation_summary.py
python analysis/generate_ablation_summary.py --out results/tables/my_ablation.txt
python analysis/generate_ablation_summary.py --canonical-k 0.8
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "analysis"))

from utils import (
    ABLATION_LABELS,
    ABLATION_METHODS,
    TABLES_DIR,
    compute_ablation_marginal_gains,
    compute_ablation_summary,
    load_exp06_detail,
)


# ------------------------------------------------------------------
# Narrative generation
# ------------------------------------------------------------------

def _sign(v: float) -> str:
    return "+" if v >= 0 else ""


def generate_ablation_summary(
    detail_df: pd.DataFrame,
    canonical_k: float = 0.8,
) -> str:
    summary    = compute_ablation_summary(detail_df)
    n_seeds    = detail_df[detail_df["method"] == "baseline"]["seed"].nunique()
    k_ratios   = sorted(detail_df["k_ratio"].dropna().unique().tolist())

    baseline   = summary[summary["method"] == "baseline"].iloc[0]
    n_rams     = int(round(baseline["n_rams_mean"]))

    def get_row(method: str, k: float) -> pd.Series | None:
        sub = summary[(summary["method"] == method) & (summary["k_ratio"] == k)]
        return sub.iloc[0] if not sub.empty else None

    lines: list[str] = []

    def h(text: str) -> None:
        lines.append("")
        lines.append(text)
        lines.append("=" * len(text))

    def p(text: str) -> None:
        lines.append(text)

    # ── Header ────────────────────────────────────────────────────
    lines.append("QUBO-WiSARD — Ablation Study: Objective Function Components")
    lines.append(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(
        f"Dataset   : EMNIST Digits | n_seeds={n_seeds} | R={n_rams} RAMs | "
        f"k_ratios={k_ratios} | canonical_k={canonical_k}"
    )
    lines.append("")
    lines.append("Methods (ablation chain):")
    for m in ABLATION_METHODS:
        label = ABLATION_LABELS[m]
        lines.append(f"  {m:<22} → {label}")
    lines.append("")

    # ── 1. WiSARD Baseline ────────────────────────────────────────
    h("1. WiSARD Baseline")
    p(f"Accuracy : {baseline['acc_mean']:.4f} ± {baseline['acc_std']:.4f}")
    p(f"RAMs used: {n_rams} (all RAMs, no selection)")
    p(f"Inference: {baseline['inf_time_mean']:.4f}s mean over {n_seeds} seeds")

    # ── 2. Method comparison at canonical κ ───────────────────────
    h(f"2. All Methods at κ={canonical_k}")
    for method in ABLATION_METHODS:
        if method == "baseline":
            continue
        row = get_row(method, canonical_k)
        if row is None:
            p(f"  {ABLATION_LABELS[method]:<25}  (no data)")
            continue
        p(
            f"  {ABLATION_LABELS[method]:<25}  "
            f"acc={row['acc_mean']:.4f}±{row['acc_std']:.4f}  "
            f"Δbase={_sign(row['delta_mean'])}{row['delta_mean']:.4f}  "
            f"RAMs={row['n_rams_mean']:.1f}/{n_rams} ({row['reduction_pct']:.1f}%)"
        )

    # ── 3. Marginal gains along ablation chain ────────────────────
    h(f"3. Marginal Gain of Each Component (κ={canonical_k})")
    gains = compute_ablation_marginal_gains(detail_df, k_ratio=canonical_k)

    if gains.empty:
        p("  Insufficient data to compute marginal gains.")
    else:
        for _, row in gains.iterrows():
            direction = "gain" if row["delta_mean"] >= 0 else "loss"
            p(
                f"  {row['transition']:<28}"
                f"  Δ={_sign(row['delta_mean'])}{row['delta_mean']:.4f} ± {row['delta_std']:.4f}"
                f"  [{direction}]"
            )
        p("")
        p("  Interpretation of marginal gains:")
        for _, row in gains.iterrows():
            if "Sparsity" in row["transition"]:
                if row["delta_mean"] < 0:
                    p(f"  • Using only {canonical_k*100:.0f}% of RAMs (randomly) costs "
                      f"{abs(row['delta_mean']):.4f} accuracy points vs full WiSARD.")
                else:
                    p(f"  • Surprising: random sub-selection at κ={canonical_k} improves "
                      f"accuracy by {row['delta_mean']:.4f}.")
            elif "Utility" in row["transition"] and "Cardinality" not in row["transition"]:
                if row["delta_mean"] > 0:
                    p(f"  • Discriminative utility selection recovers {row['delta_mean']:.4f} "
                      f"accuracy over random selection, confirming that structural "
                      f"information in U is predictive of RAM quality.")
                else:
                    p(f"  • Utility selection does not improve over random (Δ={row['delta_mean']:.4f}), "
                      f"suggesting utility scores alone are insufficient at κ={canonical_k}.")
            elif "Cardinality" in row["transition"]:
                if row["delta_mean"] > 0:
                    p(f"  • Enforcing cardinality via QUBO (instead of greedy) adds "
                      f"{row['delta_mean']:.4f} accuracy. The combinatorial solver "
                      f"finds better k-subsets than greedy top-k.")
                else:
                    p(f"  • Cardinality enforcement via QUBO does not improve over greedy "
                      f"(Δ={row['delta_mean']:.4f}); greedy top-k is competitive here.")
            elif "Redundancy" in row["transition"]:
                if row["delta_mean"] > 0:
                    p(f"  • Adding the redundancy term (β·R) improves accuracy by "
                      f"{row['delta_mean']:.4f}. Inter-RAM correlation structure helps "
                      f"select a more diverse, complementary subset.")
                else:
                    p(f"  • The redundancy term does not improve accuracy at κ={canonical_k} "
                      f"(Δ={row['delta_mean']:.4f}). The β·R term may need tuning, "
                      f"or redundancy is negligible at this compression level.")

    # ── 4. Scientific answers ─────────────────────────────────────
    h("4. Scientific Questions — Direct Answers")

    # Q1: Redundancy term
    row_uc = get_row("utility_cardinality", canonical_k)
    row_fq = get_row("full_qubo",           canonical_k)

    p("Q1: Does the redundancy term (β·R) improve selection?")
    if row_uc is not None and row_fq is not None:
        diff = row_fq["acc_mean"] - row_uc["acc_mean"]
        if diff > 0:
            p(f"  → YES. Full QUBO outperforms Utility+Cardinality by {diff:.4f} "
              f"(acc {row_fq['acc_mean']:.4f} vs {row_uc['acc_mean']:.4f}) at κ={canonical_k}.")
        elif diff < -0.0001:
            p(f"  → NO. Full QUBO is worse by {abs(diff):.4f} at κ={canonical_k}. "
              f"The redundancy penalty may be over-penalizing diverse pairs.")
        else:
            p(f"  → NEUTRAL. Difference is negligible ({diff:+.4f}). "
              f"Redundancy term has no measurable effect at κ={canonical_k}.")
    else:
        p("  → Insufficient data.")
    p("")

    # Q2: Full QUBO vs all others
    p("Q2: Does the full formulation outperform all simplified variants?")
    if row_fq is not None:
        others = {
            m: get_row(m, canonical_k)
            for m in ["random", "utility_only", "utility_cardinality"]
        }
        all_worse = all(
            v is not None and row_fq["acc_mean"] > v["acc_mean"]
            for v in others.values()
        )
        if all_worse:
            p(f"  → YES. Full QUBO ({row_fq['acc_mean']:.4f}) outperforms all simplified "
              f"variants at κ={canonical_k}.")
        else:
            worse_than = [
                ABLATION_LABELS[m]
                for m, v in others.items()
                if v is not None and row_fq["acc_mean"] <= v["acc_mean"]
            ]
            p(f"  → PARTIAL. Full QUBO does NOT outperform: {worse_than}.")
            p(f"     Full QUBO acc={row_fq['acc_mean']:.4f} at κ={canonical_k}.")
    else:
        p("  → Insufficient data.")
    p("")

    # Q3: Sparsity vs interactions
    row_rand = get_row("random",        canonical_k)
    row_util = get_row("utility_only",  canonical_k)

    p("Q3: Is the QUBO gain purely from sparsity or from inter-RAM interactions?")
    if row_rand is not None and row_util is not None and row_fq is not None:
        gain_utility   = row_util["acc_mean"] - row_rand["acc_mean"]
        gain_qubo_full = row_fq["acc_mean"]   - row_rand["acc_mean"]
        gain_from_interactions = gain_qubo_full - gain_utility

        p(f"  Accuracy above random at κ={canonical_k}:")
        p(f"    Random                : {row_rand['acc_mean']:.4f} (reference)")
        p(f"    Utility Only (greedy) : {row_util['acc_mean']:.4f}  "
          f"(+{gain_utility:.4f} vs random)")
        p(f"    Full QUBO             : {row_fq['acc_mean']:.4f}  "
          f"(+{gain_qubo_full:.4f} vs random)")
        p(f"    Gain from interactions: {gain_from_interactions:+.4f}  "
          f"(full_qubo - utility_only)")

        if gain_qubo_full <= gain_utility + 0.0005:
            p(
                f"  → The QUBO gain is largely explained by utility-based selection alone. "
                f"Inter-RAM interactions (cardinality + redundancy terms) add ≤0.001."
            )
        else:
            interaction_pct = gain_from_interactions / gain_qubo_full * 100 if gain_qubo_full > 0 else 0
            p(
                f"  → QUBO gain is NOT purely from sparsity. "
                f"~{interaction_pct:.0f}% of the total gain over random "
                f"({gain_qubo_full:.4f}) comes from inter-RAM interactions "
                f"(cardinality + redundancy terms)."
            )
    else:
        p("  → Insufficient data.")

    # ── 5. All κ values overview ──────────────────────────────────
    if len(k_ratios) > 1:
        h("5. Cross-κ Overview")
        p(f"  {'κ':>5}  {'method':>22}  {'acc':>8}  {'std':>7}  {'Δbase':>7}")
        p("  " + "-" * 60)
        for k in k_ratios:
            for method in ABLATION_METHODS:
                if method == "baseline":
                    continue
                row = get_row(method, k)
                if row is None:
                    continue
                p(f"  {k:>5.2f}  {ABLATION_LABELS[method]:>22}  "
                  f"{row['acc_mean']:>8.4f}  {row['acc_std']:>7.4f}  "
                  f"{row['delta_mean']:>+7.4f}")

    # ── 6. Solver energy comparison ───────────────────────────────
    h(f"6. Solver Energy Comparison (κ={canonical_k})")
    p("  Note: energies are NOT comparable across methods — each uses a different")
    p("  objective function. Comparison is meaningful only within QUBO variants.")
    p("")

    for method in ABLATION_METHODS:
        if method in ("baseline",):
            continue
        row = get_row(method, canonical_k)
        if row is None or np.isnan(row.get("energy_mean", float("nan"))):
            p(f"  {ABLATION_LABELS[method]:<25}  energy=---")
            continue
        p(f"  {ABLATION_LABELS[method]:<25}  "
          f"energy={row['energy_mean']:.2f} ± {row['energy_std']:.2f}  "
          f"solve_time={row['solve_time_mean']:.2f}s")

    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    df   = load_exp06_detail()
    text = generate_ablation_summary(df, canonical_k=args.canonical_k)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)

    print(text)
    print(f"\nSummary written to: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate textual ablation summary for QUBO-WiSARD (exp06)"
    )
    p.add_argument("--out", default=str(TABLES_DIR / "ablation_findings.txt"))
    p.add_argument("--canonical-k", type=float, default=0.8,
                   help="Canonical κ for single-k analysis (default: 0.8).")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
