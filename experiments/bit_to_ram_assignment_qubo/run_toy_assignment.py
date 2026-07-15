#!/usr/bin/env python3
"""
Toy driver for the bit-to-RAM assignment QUBO (structural sanity check only).

Toy setting: d_eff = 20 encoded bits, address size a = 5, R = 4 RAMs (R*a = d_eff).
Variables x_{i,r}: 20 * 4 = 80.

Pipeline:
  1. synthetic symmetric redundancy matrix C (seed=1);
  2. build the assignment QUBO;
  3. solve it (simulated annealing via dwave-neal if available, else local search);
  4. draw 100 random feasible assignments as a baseline;
  5. compare QUBO energy / within-RAM redundancy / feasibility / RAM groups against
     the random baseline;
  6. write results/toy_assignment_report.md.

This does NOT train a WiSARD, use real datasets, or touch src/qubo_wizard/. No accuracy
claim is made — the objective here is purely the within-RAM redundancy of the assignment.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from assignment_qubo import build_assignment_qubo
from solve_assignment import (
    HAS_NEAL, assignment_energy, check_constraints, decode_solution,
    random_feasible_assignment, solve_local_search, solve_sa, within_ram_redundancy,
    x_to_sample,
)

# ---- toy configuration ----
D_EFF = 20
A = 5
R = 4
LAMBDA_BIT = 10.0
LAMBDA_RAM = 10.0
C_SEED = 1
BASELINE_SEED = 2
N_RANDOM = 100
NUM_READS, NUM_SWEEPS, SA_SEED = 200, 1000, 42


def synthetic_redundancy(d_eff: int, seed: int) -> np.ndarray:
    """Symmetric, non-negative redundancy matrix in [0,1] with zero diagonal."""
    rng = np.random.default_rng(seed)
    M = rng.random((d_eff, d_eff))
    C = (M + M.T) / 2.0
    np.fill_diagonal(C, 0.0)
    return C


def groups_from_assign(assign: np.ndarray, R: int) -> list[list[int]]:
    return [sorted(int(b) for b in np.where(assign == r)[0]) for r in range(R)]


def main() -> None:
    assert D_EFF == R * A, "toy requires d_eff == R*a"
    n_vars = D_EFF * R

    # 1. synthetic redundancy
    C = synthetic_redundancy(D_EFF, C_SEED)

    # 2. build QUBO
    Q = build_assignment_qubo(C, D_EFF, R, A, lambda_bit=LAMBDA_BIT, lambda_ram=LAMBDA_RAM)
    n_terms = len(Q)
    # constant dropped in the QUBO expansion (see assignment_qubo docstring); adding it back
    # makes a feasible QUBO energy equal to the within-RAM redundancy.
    penalty_const = LAMBDA_BIT * D_EFF + LAMBDA_RAM * R * (A ** 2)

    # 3. solve
    if HAS_NEAL:
        solver_used = "simulated annealing (dwave-neal)"
        sample, q_energy = solve_sa(Q, n_vars, num_reads=NUM_READS,
                                    num_sweeps=NUM_SWEEPS, seed=SA_SEED)
    else:
        solver_used = "feasible-space local search (fallback; dwave-neal unavailable)"
        rng_ls = np.random.default_rng(SA_SEED)
        assign_ls, _ = solve_local_search(C, D_EFF, R, A, rng_ls)
        sample = x_to_sample(np.asarray(
            [[1 if assign_ls[i] == r else 0 for r in range(R)] for i in range(D_EFF)],
            dtype=np.uint8))
        q_energy = assignment_energy(Q, sample)

    x, assigned = decode_solution(sample, D_EFF, R)
    cons = check_constraints(x, A)
    q_feasible = cons["feasible"]
    if q_feasible:
        assign_q = x.argmax(axis=1)
        q_red = within_ram_redundancy(assign_q, C, R)
        q_groups = groups_from_assign(assign_q, R)
    else:
        assign_q, q_red, q_groups = None, None, None

    # Also run the feasible-space local search as a feasible reference (informative).
    rng_ref = np.random.default_rng(SA_SEED + 100)
    assign_best_ls, red_best_ls = solve_local_search(C, D_EFF, R, A, rng_ref)

    # 4. random feasible baseline
    rng_b = np.random.default_rng(BASELINE_SEED)
    rand_reds = np.array([
        within_ram_redundancy(random_feasible_assignment(D_EFF, R, A, rng_b), C, R)
        for _ in range(N_RANDOM)
    ])
    rand_mean, rand_std, rand_best = float(rand_reds.mean()), float(rand_reds.std()), float(rand_reds.min())

    # ---- console summary ----
    print("=" * 64)
    print("  Bit-to-RAM assignment QUBO — toy prototype")
    print("=" * 64)
    print(f"  d_eff={D_EFF} a={A} R={R} | variables={n_vars} | QUBO terms={n_terms}")
    print(f"  penalties: lambda_bit={LAMBDA_BIT} lambda_ram={LAMBDA_RAM} "
          f"(dropped constant offset={penalty_const:.0f})")
    print(f"  solver: {solver_used}")
    print(f"  QUBO solution feasible: {q_feasible} (violations={cons['violations']})")
    print(f"  QUBO raw energy = {q_energy:.4f}  (+offset -> {q_energy + penalty_const:.4f})")
    if q_feasible:
        print(f"  QUBO within-RAM redundancy = {q_red:.4f}")
    print(f"  local-search (feasible ref) within-RAM redundancy = {red_best_ls:.4f}")
    print(f"  random baseline (n={N_RANDOM}): mean={rand_mean:.4f} std={rand_std:.4f} best={rand_best:.4f}")
    if q_feasible:
        improved = q_red < rand_mean
        print(f"  QUBO better than random mean? {improved}  "
              f"(gap={rand_mean - q_red:+.4f})")

    # ---- write report ----
    write_report(
        n_vars=n_vars, n_terms=n_terms, penalty_const=penalty_const,
        solver_used=solver_used, cons=cons, q_feasible=q_feasible,
        q_energy=q_energy, q_red=q_red, q_groups=q_groups,
        red_best_ls=red_best_ls, ls_groups=groups_from_assign(assign_best_ls, R),
        rand_mean=rand_mean, rand_std=rand_std, rand_best=rand_best,
    )


def write_report(**kw) -> None:
    out = HERE / "results" / "toy_assignment_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    q_feasible = kw["q_feasible"]
    q_red = kw["q_red"]
    rand_mean = kw["rand_mean"]
    L = []
    L.append("# Bit-to-RAM Assignment QUBO — Toy Prototype Report")
    L.append("")
    L.append("*Structural sanity check only. No WiSARD is trained, no real dataset is used, "
             "and no accuracy claim is made. The objective is purely the within-RAM "
             "redundancy of the bit-to-RAM assignment.*")
    L.append("")
    L.append("## Toy configuration")
    L.append("")
    L.append(f"- encoded bits `d_eff` = {D_EFF}")
    L.append(f"- address size `a` = {A}")
    L.append(f"- RAM nodes `R` = {R}  (`R*a = {R*A} = d_eff`, so a full partition exists)")
    L.append(f"- redundancy matrix `C`: synthetic, symmetric, non-negative, seed = {C_SEED}")
    L.append(f"- penalty weights: `lambda_bit` = {LAMBDA_BIT}, `lambda_ram` = {LAMBDA_RAM}")
    L.append("")
    L.append("## QUBO size")
    L.append("")
    L.append(f"- variables (x_{{i,r}}) = d_eff * R = **{kw['n_vars']}**")
    L.append(f"- nonzero QUBO terms (dict entries) = **{kw['n_terms']}**")
    L.append(f"- dropped constant offset (from penalty expansion) = {kw['penalty_const']:.0f} "
             "(a feasible QUBO energy + this offset equals the within-RAM redundancy)")
    L.append("")
    L.append("## Solver")
    L.append("")
    L.append(f"- **{kw['solver_used']}**")
    L.append(f"- QUBO solution feasible: **{q_feasible}** "
             f"(constraint violations = {kw['cons']['violations']}; "
             f"one-hot-per-bit ok = {kw['cons']['bit_onehot_ok']}, "
             f"per-RAM-capacity ok = {kw['cons']['ram_capacity_ok']})")
    L.append(f"- QUBO raw energy = {kw['q_energy']:.4f} "
             f"(+offset -> {kw['q_energy'] + kw['penalty_const']:.4f})")
    L.append(f"- per-RAM bit counts (should all be {A}): {kw['cons']['col_sums']}")
    L.append("")
    L.append("## RAM groups selected by the QUBO")
    L.append("")
    if q_feasible:
        for r, g in enumerate(kw["q_groups"]):
            L.append(f"- RAM {r}: bits {g}")
    else:
        L.append("- (QUBO solution infeasible — no clean partition to report; see violations above)")
    L.append("")
    L.append("## Within-RAM redundancy (the objective; lower is better)")
    L.append("")
    if q_feasible:
        L.append(f"- **QUBO assignment: {q_red:.4f}**")
    else:
        L.append("- QUBO assignment: n/a (infeasible)")
    L.append(f"- feasible-space local search (reference): {kw['red_best_ls']:.4f}")
    L.append(f"- random feasible baseline (n = {N_RANDOM}): "
             f"mean = {rand_mean:.4f}, std = {kw['rand_std']:.4f}, best = {kw['rand_best']:.4f}")
    L.append("")
    L.append("## Interpretation")
    L.append("")
    if q_feasible:
        gap = rand_mean - q_red
        verdict = ("below the random mean" if q_red < rand_mean else
                   "not below the random mean")
        L.append(f"The QUBO produced a **feasible** partition (each bit in exactly one RAM, "
                 f"each RAM holding exactly {A} bits). Its within-RAM redundancy "
                 f"({q_red:.4f}) is {verdict} ({rand_mean:.4f}), a gap of {gap:+.4f}; "
                 f"the feasible-space local search reaches {kw['red_best_ls']:.4f}. This "
                 "confirms the QUBO encodes the intended objective and constraints: the "
                 "solver finds valid assignments that group mutually diverse (low-redundancy) "
                 "bits into the same RAM.")
    else:
        L.append("The QUBO solution was infeasible under the current penalty weights, so the "
                 "constraints were not fully enforced. Increase `lambda_bit`/`lambda_ram` "
                 "and/or the annealing budget. The feasible-space local search and the random "
                 "baseline provide valid reference points in the meantime.")
    L.append("")
    L.append("This is a **structural** result only: it shows the assignment problem can be "
             "posed and solved as a QUBO on a tiny instance. It says nothing yet about WiSARD "
             "classification accuracy.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- Synthetic redundancy matrix — not derived from any dataset.")
    L.append("- Tiny instance (80 variables); does not test scaling.")
    L.append("- The objective optimizes bit statistics (redundancy), a proxy for, not a "
             "measure of, downstream WiSARD accuracy.")
    L.append("- Penalty weights are fixed, not tuned; feasibility depends on them.")
    L.append("- No relevance term (constant under full-use constraints); no subset selection.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("Replace the synthetic `C` with a redundancy matrix estimated on a small real "
             "tabular instance (e.g. a reduced PenDigits with a small thermometer `T`), then "
             "train a WiSARD under the QUBO mapping vs. random mappings at the same `R`, `a` "
             "and compare test accuracy — the first test of whether better bit grouping "
             "translates into better classification. Keep instances small enough for SA and "
             "exact verification.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Toy prototype; no dataset, "
             "no WiSARD training, `src/qubo_wizard/` untouched.*")
    out.write_text("\n".join(L))
    print(f"\n  wrote {out.relative_to(HERE.parents[1])}")


if __name__ == "__main__":
    main()
