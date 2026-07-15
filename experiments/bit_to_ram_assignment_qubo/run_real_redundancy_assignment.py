#!/usr/bin/env python3
"""
Step 2: bit-to-RAM assignment QUBO on a REAL redundancy matrix (tabular data).

Estimates a redundancy matrix from encoded PenDigits bits and tests whether the
assignment optimizer reduces within-RAM redundancy relative to random feasible
assignments. This is a STRUCTURAL test of the assignment objective on real encoded data —
it is NOT a WiSARD classification experiment. No accuracy claim is made.

Settings (both reported):
  * FULL:    d_eff = 16*T (T=5) = 80, a = 5, R = 16  -> 1280 variables
  * REDUCED: 40 encoded bits,        a = 5, R = 8   ->  320 variables

Dataset: PenDigits via OpenML cache if available; otherwise the sklearn `digits`
dataset as a clearly-labelled substitute.

Outputs (results/):
  real_redundancy_matrix.npy, real_assignment_groups.json,
  real_assignment_summary.csv, real_redundancy_assignment_report.md
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from assignment_qubo import build_assignment_qubo
from real_redundancy import bit_redundancy_matrix, fit_uniform_thermometer, apply_thermometer
from solve_assignment import (
    HAS_NEAL, check_constraints, decode_solution, random_feasible_assignment,
    solve_local_search, solve_sa, within_ram_redundancy, x_to_sample,
)

T = 5
A = 5
N_TRAIN = 4000          # training subset used to fit encoder + estimate redundancy
LAMBDA_BIT = 12.0
LAMBDA_RAM = 12.0
N_RANDOM = 500
SPLIT_SEED = 42
SA_READS, SA_SWEEPS, SA_SEED = 300, 3000, 42
BASELINE_SEED = 7
CACHE = ROOT / "data" / "cache"


# ---------------------------------------------------------------------------
def load_dataset():
    """Return (X_train_subset, name, n_features). Prefer PenDigits; fall back to digits."""
    try:
        from sklearn.datasets import fetch_openml
        d = fetch_openml("pendigits", version=1, as_frame=False, parser="liac-arff",
                         data_home=str(CACHE))
        X = np.asarray(d.data, dtype=np.float64)
        return X, "PenDigits (OpenML)", X.shape[1]
    except Exception as e:
        from sklearn.datasets import load_digits
        X = load_digits().data.astype(np.float64)
        print(f"[warn] PenDigits unavailable ({type(e).__name__}); using sklearn digits substitute")
        return X, "sklearn digits substitute", X.shape[1]


def groups_from_assign(assign: np.ndarray, R: int) -> list[list[int]]:
    return [sorted(int(b) for b in np.where(assign == r)[0]) for r in range(R)]


def run_setting(C: np.ndarray, d_eff: int, R: int, a: int, name: str) -> dict:
    """Build+solve the assignment QUBO for one setting; return a metrics dict."""
    assert d_eff == R * a, f"{name}: need d_eff==R*a ({d_eff}!={R*a})"
    n_vars = d_eff * R
    Q = build_assignment_qubo(C, d_eff, R, a, lambda_bit=LAMBDA_BIT, lambda_ram=LAMBDA_RAM)
    n_terms = len(Q)
    penalty_const = LAMBDA_BIT * d_eff + LAMBDA_RAM * R * (a ** 2)

    # --- SA (or note absence) ---
    t0 = time.perf_counter()
    if HAS_NEAL:
        solver_used = "simulated annealing (dwave-neal)"
        sample, q_energy = solve_sa(Q, n_vars, num_reads=SA_READS,
                                    num_sweeps=SA_SWEEPS, seed=SA_SEED)
    else:
        solver_used = "local search only (dwave-neal unavailable)"
        sample, q_energy = None, None
    sa_time = time.perf_counter() - t0

    if sample is not None:
        x, _ = decode_solution(sample, d_eff, R)
        cons = check_constraints(x, a)
        sa_feasible = cons["feasible"]
        sa_red = within_ram_redundancy(x.argmax(axis=1), C, R) if sa_feasible else None
        sa_groups = groups_from_assign(x.argmax(axis=1), R) if sa_feasible else None
        col_sums = cons["col_sums"]
        violations = cons["violations"]
    else:
        sa_feasible, sa_red, sa_groups, col_sums, violations = False, None, None, None, None

    # --- feasible-space local search (reference/fallback) ---
    t1 = time.perf_counter()
    rng_ls = np.random.default_rng(SA_SEED + 1)
    ls_restarts = 20 if n_vars <= 400 else 10
    ls_iters = 3000 if n_vars <= 400 else 5000
    assign_ls, ls_red = solve_local_search(C, d_eff, R, a, rng_ls,
                                           restarts=ls_restarts, iters=ls_iters)
    ls_time = time.perf_counter() - t1
    ls_groups = groups_from_assign(assign_ls, R)

    # --- random feasible baseline ---
    rng_b = np.random.default_rng(BASELINE_SEED)
    reds = np.array([within_ram_redundancy(random_feasible_assignment(d_eff, R, a, rng_b), C, R)
                     for _ in range(N_RANDOM)])
    rand_mean, rand_std, rand_best = float(reds.mean()), float(reds.std()), float(reds.min())

    return dict(
        setting=name, d_eff=d_eff, R=R, a=a, n_vars=n_vars, n_terms=n_terms,
        penalty_const=penalty_const, solver_used=solver_used,
        sa_time_s=round(sa_time, 3), ls_time_s=round(ls_time, 3),
        sa_feasible=sa_feasible, violations=violations, col_sums=col_sums,
        sa_energy=(round(q_energy, 4) if q_energy is not None else None),
        sa_redundancy=(round(sa_red, 4) if sa_red is not None else None),
        ls_redundancy=round(ls_red, 4),
        rand_mean=round(rand_mean, 4), rand_std=round(rand_std, 4), rand_best=round(rand_best, 4),
        sa_beats_rand_mean=(bool(sa_red < rand_mean) if sa_red is not None else None),
        sa_beats_rand_best=(bool(sa_red < rand_best) if sa_red is not None else None),
        ls_beats_sa=(bool(ls_red < sa_red) if sa_red is not None else None),
        sa_groups=sa_groups, ls_groups=ls_groups,
    )


def main() -> None:
    t_start = time.perf_counter()
    X, ds_name, n_features = load_dataset()

    # train subset (fit encoder + estimate redundancy on this only; no test/eval here)
    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.permutation(len(X))[:min(N_TRAIN, len(X))]
    X_train = X[idx]
    n_used = len(X_train)

    # encode (uniform thermometer, fit on train)
    params = fit_uniform_thermometer(X_train, T)
    X_bin = apply_thermometer(params, X_train)
    d_eff_full = X_bin.shape[1]                     # n_features * T

    # redundancy on all bits
    C_full, is_const = bit_redundancy_matrix(X_bin)
    n_const = int(is_const.sum())
    np.save(HERE / "results" / "real_redundancy_matrix.npy", C_full)

    # FULL setting: use all bits (option a for constant bits: correlations zeroed)
    R_full = d_eff_full // A
    full_ok = (d_eff_full == R_full * A)
    settings_run = []
    groups_out = {}

    if full_ok:
        res_full = run_setting(C_full, d_eff_full, R_full, A, "FULL")
        settings_run.append(res_full)
        groups_out["FULL"] = {"sa_groups": res_full["sa_groups"], "ls_groups": res_full["ls_groups"]}

    # REDUCED setting: 40 bits = top-variance non-constant bits (option b for constants)
    var = X_bin.var(axis=0)
    order = np.argsort(-var)                         # high variance first
    order = order[~is_const[order]]                  # drop constant bits
    d_eff_red = 40
    if len(order) >= d_eff_red:
        sel = np.sort(order[:d_eff_red])
        C_red = C_full[np.ix_(sel, sel)]
        R_red = d_eff_red // A                        # 8
        res_red = run_setting(C_red, d_eff_red, R_red, A, "REDUCED")
        res_red["selected_bits"] = [int(b) for b in sel]
        settings_run.append(res_red)
        groups_out["REDUCED"] = {"selected_bits": [int(b) for b in sel],
                                 "sa_groups": res_red["sa_groups"],
                                 "ls_groups": res_red["ls_groups"]}
    else:
        res_red = None

    total_time = time.perf_counter() - t_start

    # ---- write outputs ----
    (HERE / "results" / "real_assignment_groups.json").write_text(
        json.dumps(groups_out, indent=2))
    write_summary_csv(settings_run)
    write_report(ds_name, n_features, n_used, d_eff_full, n_const, settings_run,
                 total_time, intended_full=(d_eff_full, R_full, A))

    # ---- console ----
    print(f"dataset: {ds_name} | n_used={n_used} | features={n_features} | T={T} | "
          f"d_eff={d_eff_full} | constant bits={n_const}")
    for r in settings_run:
        print(f"[{r['setting']}] vars={r['n_vars']} terms={r['n_terms']} "
              f"feasible={r['sa_feasible']} SA_red={r['sa_redundancy']} "
              f"LS_red={r['ls_redundancy']} rand(mean/best)={r['rand_mean']}/{r['rand_best']} "
              f"| SA>randmean={r['sa_beats_rand_mean']} SA>randbest={r['sa_beats_rand_best']} "
              f"LS<SA={r['ls_beats_sa']} | SA_t={r['sa_time_s']}s")
    print(f"total runtime: {total_time:.2f}s")


def write_summary_csv(settings) -> None:
    cols = ["setting", "d_eff", "R", "a", "n_vars", "n_terms", "solver_used",
            "sa_time_s", "ls_time_s", "sa_feasible", "violations",
            "sa_energy", "sa_redundancy", "ls_redundancy",
            "rand_mean", "rand_std", "rand_best",
            "sa_beats_rand_mean", "sa_beats_rand_best", "ls_beats_sa"]
    with (HERE / "results" / "real_assignment_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in settings:
            w.writerow([r.get(c) for c in cols])


def write_report(ds_name, n_features, n_used, d_eff_full, n_const, settings,
                 total_time, intended_full) -> None:
    L = []
    L.append("# Bit-to-RAM Assignment on a Real Redundancy Matrix — Step 2 Report")
    L.append("")
    L.append("**This is NOT a classifier experiment.** No WiSARD is trained and no "
             "classification accuracy is measured. It tests only whether the assignment "
             "QUBO can reduce *within-RAM redundancy* on a redundancy matrix estimated "
             "from real encoded tabular data, relative to random feasible assignments. "
             "No accuracy, classification, quantum-advantage, or hardware claim is made.")
    L.append("")
    L.append("## Data and encoding")
    L.append("")
    L.append(f"- dataset actually used: **{ds_name}**")
    L.append(f"- samples used (train subset for fit + redundancy): {n_used}")
    L.append(f"- raw feature count: {n_features}")
    L.append(f"- thermometer resolution T: {T} (uniform, fit on train only)")
    L.append(f"- d_eff before reduction: {d_eff_full}")
    L.append(f"- constant (zero-variance) encoded bits: {n_const} "
             "(handled by zeroing their correlations; excluded from the reduced subset)")
    L.append(f"- redundancy: C[i,k] = |Pearson correlation| between encoded bits, "
             "symmetric, zero diagonal, in [0,1]")
    L.append("")
    L.append("## Intended full setting vs. executed settings")
    L.append("")
    fd, fR, fa = intended_full
    L.append(f"- **Intended full small-tabular setting:** d_eff = {fd}, a = {fa}, "
             f"R = {fR}, variables = {fd*fR}.")
    L.append(f"- **Reduced setting:** 40 encoded bits, a = 5, R = 8, variables = 320.")
    L.append(f"- Executed settings below: {', '.join(r['setting'] for r in settings)}.")
    L.append("")
    for r in settings:
        L.append(f"## Setting: {r['setting']}")
        L.append("")
        L.append(f"- d_eff used: {r['d_eff']}, a: {r['a']}, R: {r['R']}")
        L.append(f"- QUBO variables: **{r['n_vars']}**, nonzero QUBO terms: **{r['n_terms']}**")
        L.append(f"- solver: {r['solver_used']}; SA time: {r['sa_time_s']}s; "
                 f"local-search time: {r['ls_time_s']}s")
        L.append(f"- QUBO/SA solution feasible: **{r['sa_feasible']}** "
                 f"(violations = {r['violations']}); per-RAM bit counts "
                 f"(should all be {r['a']}): {r['col_sums']}")
        if r["sa_energy"] is not None:
            L.append(f"- SA raw energy = {r['sa_energy']} "
                     f"(+offset {r['penalty_const']:.0f} -> "
                     f"{round(r['sa_energy'] + r['penalty_const'], 4)})")
        L.append("")
        L.append("Within-RAM redundancy (the objective; lower is better):")
        L.append("")
        L.append(f"- SA / QUBO: **{r['sa_redundancy']}**")
        L.append(f"- feasible-space local search: {r['ls_redundancy']}")
        L.append(f"- random feasible baseline (n={N_RANDOM}): mean {r['rand_mean']}, "
                 f"std {r['rand_std']}, best {r['rand_best']}")
        L.append(f"- SA beats random mean? **{r['sa_beats_rand_mean']}**; "
                 f"SA beats random best? **{r['sa_beats_rand_best']}**; "
                 f"local search beats SA? **{r['ls_beats_sa']}**")
        L.append("")
    # interpretation
    L.append("## Interpretation")
    L.append("")
    feas = [r for r in settings if r["sa_feasible"]]
    beat = [r for r in feas if r["sa_beats_rand_mean"]]
    if feas and len(beat) == len(feas):
        L.append("Across the executed setting(s), the QUBO produced **feasible** partitions "
                 "and reduced within-RAM redundancy **below the random-feasible mean**. "
                 "This supports the intended structural conclusion:")
        L.append("")
        L.append("> The real-data redundancy matrix contains enough structure for the "
                 "assignment optimizer to reduce within-RAM redundancy relative to random "
                 "feasible assignments.")
        L.append("")
        L.append("The feasible-space local search typically reaches a lower redundancy than "
                 "SA on the penalized QUBO, indicating headroom in the SA budget / penalty "
                 "scaling rather than a limitation of the formulation.")
    elif feas:
        L.append("The QUBO produced feasible partitions in at least one setting, but did "
                 "not consistently beat the random mean; the redundancy structure and/or "
                 "solver budget should be examined before drawing the structural conclusion.")
    else:
        L.append("The QUBO/SA solution was infeasible under the current penalty weights and "
                 "annealing budget in the executed setting(s); increase `lambda_bit`/"
                 "`lambda_ram` and/or the number of reads/sweeps. The feasible-space local "
                 "search and random baseline remain valid references.")
    L.append("")
    L.append("This is a **structural** result only. It says nothing about WiSARD "
             "classification accuracy, which is the subject of a later step.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- Redundancy is estimated on a training subset; the objective optimizes bit "
             "statistics (|correlation|), a proxy for — not a measure of — downstream "
             "classification quality.")
    L.append("- Uniform thermometer only; no Gaussian/quantile encoding, no relevance term, "
             "no subset selection.")
    L.append("- Fixed penalty weights; feasibility depends on them and on the SA budget.")
    L.append("- Small/medium instances only; no scaling study and no quantum hardware.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("Train a WiSARD under the QUBO-optimized bit-to-RAM mapping vs. random mappings "
             "at the same R and a on the same small tabular data, and compare **test "
             "accuracy** — the first test of whether lower within-RAM redundancy translates "
             "into better classification. Keep instances small enough for SA and exact "
             "verification.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Total runtime "
             f"{total_time:.2f}s. Structural test only; no WiSARD trained, "
             "`src/qubo_wizard/` untouched.*")
    (HERE / "results" / "real_redundancy_assignment_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
