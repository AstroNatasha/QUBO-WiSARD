#!/usr/bin/env python3
"""
Step 6: SOLVER DIAGNOSTIC — penalty/budget tuning for the Candidate B ClassRewardOnly QUBO.

This is a solver diagnostic, NOT a final benchmark and NOT a hyperparameter-selection
protocol. Step 5 found SA-QUBO underperformed feasible-space local search on the Candidate
B objective. Here we ask: can SA on the penalized QUBO recover mappings competitive with
local search and high-percentile vs random, by tuning the penalty weight (lambda) and the
annealing budget (num_reads, num_sweeps)?

Objective: CandidateB ClassRewardOnly, i.e. minimize within-RAM (-S_B) subject to the two
assignment constraints (each bit once; each RAM exactly a bits). Higher within-RAM S_B =
better (more class-discriminative pairs grouped together).

Setup (same as Steps 3-5): PenDigits, uniform thermometer T=5 -> d_eff=80, a=5, R=16;
binary WiSARD response; train-only encoder + Candidate B score fitting; test accuracy.
Splits [0, 1]. Reuses existing modules (no edits). src/qubo_wizard/ untouched.

Grid (pruned from the full request using calibration timings; see config json):
  * lambda sweep: lambda in {10,20,50,100} at (num_reads=300, num_sweeps=3000);
  * budget sweep: at lambda=50, (num_reads,num_sweeps) in {(1000,3000),(300,10000)}.
  reads=3000 and the (1000,10000) corner were pruned (~7-22 min each) for runtime.

Selection: "best by Candidate B score" is the FAIR, objective-based solver selection.
"best by test accuracy" is DIAGNOSTIC ONLY (test set must not drive solver choice).

Outputs (results/): solver_tuning_candidateB_report.md, _summary.csv, _details.csv, _config.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from assignment_qubo import build_assignment_qubo
from class_aware_scores import label_separation_pair_score
from real_redundancy import bit_redundancy_matrix, fit_uniform_thermometer, apply_thermometer
from solve_assignment import (
    check_constraints, decode_solution, random_feasible_assignment,
    solve_local_search, solve_sa, within_ram_redundancy,
)
from wisard_assignment_eval import MinimalWiSARD, assign_to_mapping

T, A, R, D_EFF = 5, 5, 16, 80
SPLIT_SEEDS = [0, 1]
TEST_SIZE = 0.25
N_RANDOM = 50
SA_SEED = 42
CACHE = ROOT / "data" / "cache"

# pruned grid (lambda, num_reads, num_sweeps)
LAMBDAS = [10, 20, 50, 100]
BASE_READS, BASE_SWEEPS = 300, 3000
BUDGET_LAMBDA = 50
BUDGETS_EXTRA = [(1000, 3000), (300, 10000)]


def load():
    from sklearn.datasets import fetch_openml
    d = fetch_openml("pendigits", version=1, as_frame=False, parser="liac-arff", data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))
    return X, y


def grid_settings():
    settings = [(lam, BASE_READS, BASE_SWEEPS) for lam in LAMBDAS]
    settings += [(BUDGET_LAMBDA, r, s) for (r, s) in BUDGETS_EXTRA]
    return settings


def main() -> None:
    t0 = time.perf_counter()
    X, y = load()
    n_classes = int(len(np.unique(y)))
    details, split_blocks = [], []

    for sseed in SPLIT_SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=sseed, stratify=y)
        params = fit_uniform_thermometer(Xtr, T)             # train-only
        Xtr_b, Xte_b = apply_thermometer(params, Xtr), apply_thermometer(params, Xte)
        C_red, _ = bit_redundancy_matrix(Xtr_b)              # train-only
        S_B = label_separation_pair_score(Xtr_b, ytr)        # train-only
        Cp = -1.0 * S_B                                      # ClassRewardOnly pair-cost

        def evalacc(assign):
            return float(accuracy_score(yte, MinimalWiSARD(assign_to_mapping(assign, R, A),
                                                           n_classes).fit(Xtr_b, ytr).predict(Xte_b)))

        def cB(assign):  # within-RAM Candidate B score (higher = better objective)
            return round(within_ram_redundancy(assign, S_B, R), 4)

        def red(assign):
            return round(within_ram_redundancy(assign, C_red, R), 4)

        # --- random baseline ---
        rand_acc, rand_cB = [], []
        for s in range(N_RANDOM):
            a = random_feasible_assignment(D_EFF, R, A, np.random.default_rng(4000 + s))
            rand_acc.append(evalacc(a)); rand_cB.append(cB(a))
        rand_acc = np.array(rand_acc); rand_cB = np.array(rand_cB)

        # --- local-search reference (same objective) ---
        a_ls, _ = solve_local_search(Cp, D_EFF, R, A, np.random.default_rng(SA_SEED + 1),
                                     restarts=10, iters=2500)
        ls = dict(split=sseed, kind="LocalSearch", lam=None, reads=None, sweeps=None,
                  feasible=True, violations=0, cB=cB(a_ls), redundancy=red(a_ls),
                  energy=None, accuracy=round(evalacc(a_ls), 4), time_s=None,
                  pct_rank=round(100.0 * float(np.mean(rand_acc < evalacc(a_ls))), 1))
        details.append(ls)

        # --- SA grid ---
        sa_rows = []
        for (lam, reads, sweeps) in grid_settings():
            Q = build_assignment_qubo(Cp, D_EFF, R, A, lambda_bit=lam, lambda_ram=lam)
            t = time.perf_counter()
            sample, energy = solve_sa(Q, D_EFF * R, num_reads=reads, num_sweeps=sweeps, seed=SA_SEED)
            dt = time.perf_counter() - t
            x, _ = decode_solution(sample, D_EFF, R)
            cons = check_constraints(x, A)
            feas = cons["feasible"]
            if feas:
                assign = x.argmax(axis=1)
                acc = round(evalacc(assign), 4)
                row = dict(split=sseed, kind="SA", lam=lam, reads=reads, sweeps=sweeps,
                           feasible=True, violations=0, cB=cB(assign), redundancy=red(assign),
                           energy=round(energy, 2), accuracy=acc, time_s=round(dt, 1),
                           pct_rank=round(100.0 * float(np.mean(rand_acc < acc)), 1),
                           col_sums=cons["col_sums"])
            else:
                row = dict(split=sseed, kind="SA", lam=lam, reads=reads, sweeps=sweeps,
                           feasible=False, violations=cons["violations"], cB=None,
                           redundancy=None, energy=round(energy, 2), accuracy=None,
                           time_s=round(dt, 1), pct_rank=None, col_sums=cons["col_sums"])
            sa_rows.append(row); details.append(row)
            print(f"[split{sseed}] lam={lam} reads={reads} sweeps={sweeps}: feas={feas} "
                  f"cB={row['cB']} acc={row['accuracy']} t={dt:.1f}s")

        # per-split analysis
        feas_sa = [r for r in sa_rows if r["feasible"]]
        best_by_cB = max(feas_sa, key=lambda r: r["cB"]) if feas_sa else None
        best_by_acc = max(feas_sa, key=lambda r: r["accuracy"]) if feas_sa else None
        split_blocks.append(dict(
            split=sseed, rand_acc=rand_acc, rand_cB=rand_cB, ls=ls,
            best_by_cB=best_by_cB, best_by_acc=best_by_acc,
            n_feasible=len(feas_sa), n_sa=len(sa_rows)))

    total_time = time.perf_counter() - t0
    write_outputs(details, split_blocks, total_time)

    print(f"\ntotal runtime {total_time:.1f}s")


def write_outputs(details, split_blocks, total_time):
    res = HERE / "results"
    # details csv
    cols = ["split", "kind", "lam", "reads", "sweeps", "feasible", "violations",
            "cB", "redundancy", "energy", "accuracy", "time_s", "pct_rank"]
    with (res / "solver_tuning_candidateB_details.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(details)
    # summary csv: per split, the reference + best-by-cB + best-by-acc
    srows = []
    for b in split_blocks:
        ra = b["rand_acc"]
        srows.append(dict(split=b["split"], row="random", detail=f"n={N_RANDOM}",
                          cB=round(b["rand_cB"].mean(), 4), accuracy=round(ra.mean(), 4),
                          acc_best=round(ra.max(), 4), acc_worst=round(ra.min(), 4), pct_rank=""))
        srows.append(dict(split=b["split"], row="LocalSearch", detail="ref",
                          cB=b["ls"]["cB"], accuracy=b["ls"]["accuracy"], acc_best="",
                          acc_worst="", pct_rank=b["ls"]["pct_rank"]))
        for tag, r in [("best_by_cB", b["best_by_cB"]), ("best_by_acc(diagnostic)", b["best_by_acc"])]:
            if r:
                srows.append(dict(split=b["split"], row=tag,
                                  detail=f"lam={r['lam']},reads={r['reads']},sweeps={r['sweeps']}",
                                  cB=r["cB"], accuracy=r["accuracy"], acc_best="", acc_worst="",
                                  pct_rank=r["pct_rank"]))
    with (res / "solver_tuning_candidateB_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0].keys()))
        w.writeheader(); w.writerows(srows)
    # config
    cfg = dict(dataset="PenDigits (OpenML)", split_seeds=SPLIT_SEEDS, T=T, a=A, R=R, d_eff=D_EFF,
               objective="CandidateB ClassRewardOnly (minimize within-RAM -S_B)",
               grid_lambdas=LAMBDAS, base_budget=[BASE_READS, BASE_SWEEPS],
               budget_sweep_lambda=BUDGET_LAMBDA, budgets_extra=BUDGETS_EXTRA,
               pruned=["reads=3000 (all)", "(reads=1000,sweeps=10000)"],
               n_random=N_RANDOM, binary_response=True, count_response=False, bleaching=False,
               train_only_fitting=True, note="solver diagnostic, not a final benchmark; "
               "'best by accuracy' is diagnostic only.",
               total_runtime_s=round(total_time, 1))
    (res / "solver_tuning_candidateB_config.json").write_text(json.dumps(cfg, indent=2))

    write_report(details, split_blocks, total_time)


def write_report(details, split_blocks, total_time):
    L = []
    L.append("# Candidate B QUBO — Solver/Penalty Tuning (Step 6)")
    L.append("")
    L.append("**This is a solver diagnostic, not a final benchmark and not a "
             "hyperparameter-selection protocol.** Step 5 found that SA on the penalized "
             "assignment QUBO underperformed feasible-space local search for the Candidate B "
             "(class-aware MI) objective. Here we sweep the penalty weight `lambda` and the "
             "annealing budget (`num_reads`, `num_sweeps`) to see whether SA can recover "
             "mappings competitive with local search and high-percentile versus random. "
             "**'Best by Candidate B score' is the fair, objective-based solver selection; "
             "'best by test accuracy' is DIAGNOSTIC ONLY** — the test set must not choose "
             "solver settings. No quantum-advantage or general-improvement claim.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- dataset: PenDigits; splits {SPLIT_SEEDS} (stratified, train-only encoder + "
             "Candidate B fitting; test accuracy)")
    L.append(f"- uniform thermometer T={T}; d_eff={D_EFF}; a={A}; R={R}; binary WiSARD response")
    L.append("- objective: **CandidateB ClassRewardOnly** — minimize within-RAM `-S_B` "
             "(equivalently maximize within-RAM Candidate B score); higher within-RAM S_B is "
             "better")
    L.append(f"- grid: lambda in {LAMBDAS} at (reads={BASE_READS}, sweeps={BASE_SWEEPS}); "
             f"budget sweep at lambda={BUDGET_LAMBDA}: (reads,sweeps) in {BUDGETS_EXTRA}. "
             "reads=3000 and the (1000,10000) corner were **pruned** for runtime "
             "(calibration: ~40s at 300x3000, ~145s at 1000x3000 or 300x10000).")
    L.append(f"- baselines per split: {N_RANDOM} random mappings; local-search ClassRewardOnly. "
             "The lambda=10, (300,3000) SA point serves as the default-SA reference.")
    L.append("")
    L.append("## Results per split")
    L.append("")
    for b in split_blocks:
        sp = b["split"]; ra = b["rand_acc"]; ls = b["ls"]
        L.append(f"### Split {sp}")
        L.append("")
        L.append(f"- Random (n={N_RANDOM}): accuracy mean **{ra.mean():.4f}**, best "
                 f"{ra.max():.4f}, worst {ra.min():.4f}; mean Candidate B score {b['rand_cB'].mean():.2f}.")
        L.append(f"- LocalSearch (reference): Candidate B score **{ls['cB']}**, accuracy "
                 f"**{ls['accuracy']}**, percentile-rank {ls['pct_rank']} within random.")
        L.append(f"- SA feasible in **{b['n_feasible']}/{b['n_sa']}** grid settings.")
        L.append("")
        L.append("| lambda | reads | sweeps | feasible | Candidate B | redundancy | accuracy | pct-rank | time (s) |")
        L.append("|--:|--:|--:|:--:|--:|--:|--:|--:|--:|")
        for r in [d for d in details if d.get("kind") == "SA" and d["split"] == sp]:
            acc = "INFEAS" if r["accuracy"] is None else f"{r['accuracy']:.4f}"
            cb = "" if r["cB"] is None else f"{r['cB']:.2f}"
            rd = "" if r["redundancy"] is None else f"{r['redundancy']:.2f}"
            pr = "" if r["pct_rank"] is None else f"{r['pct_rank']}"
            L.append(f"| {r['lam']} | {r['reads']} | {r['sweeps']} | {r['feasible']} | {cb} | "
                     f"{rd} | {acc} | {pr} | {r['time_s']} |")
        L.append("")
        bcB, bacc = b["best_by_cB"], b["best_by_acc"]
        if bcB:
            L.append(f"- **Best SA by Candidate B score (fair):** lambda={bcB['lam']}, "
                     f"reads={bcB['reads']}, sweeps={bcB['sweeps']} -> Candidate B "
                     f"{bcB['cB']}, accuracy {bcB['accuracy']}, percentile-rank "
                     f"{bcB['pct_rank']}. (vs LocalSearch Candidate B {ls['cB']}.)")
            L.append(f"- Best SA by test accuracy (**diagnostic only**): lambda={bacc['lam']}, "
                     f"reads={bacc['reads']}, sweeps={bacc['sweeps']} -> accuracy "
                     f"{bacc['accuracy']}, percentile-rank {bacc['pct_rank']}.")
            # comparisons
            L.append(f"- Best-by-cB SA vs random: mean {ra.mean():.4f}, best {ra.max():.4f} "
                     f"-> {'beats' if bcB['accuracy'] > ra.mean() else 'does not beat'} mean, "
                     f"{'beats' if bcB['accuracy'] > ra.max() else 'does not beat'} best.")
            L.append(f"- Best-by-cB SA vs LocalSearch: Candidate B {bcB['cB']} vs {ls['cB']} "
                     f"({'>=' if bcB['cB'] >= ls['cB'] else '<'} LS); accuracy "
                     f"{bcB['accuracy']} vs {ls['accuracy']}.")
        L.append("")
    # cross-split solver observations
    L.append("## Solver observations")
    L.append("")
    L.append(_lambda_effect(details))
    L.append(_budget_effect(details))
    L.append(_competitive(split_blocks))
    L.append("")
    L.append("## Interpretation (cautious)")
    L.append("")
    L.append("- All numbers are diagnostic of the *solver*, on 2 PenDigits splits. Solver "
             "settings are compared by the **Candidate B objective** (leakage-free); "
             "accuracy is reported only to see whether a better-optimized objective "
             "coincides with higher accuracy.")
    L.append("- No solver setting is 'selected' for downstream use here; picking `lambda`/"
             "budget by test accuracy would be leakage and is explicitly avoided.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- 2 splits, 1 dataset, 1 objective (ClassRewardOnly); pruned grid "
             "(no reads=3000, no (1000,10000)).")
    L.append("- Classical SA only; no quantum hardware; local search remains a strong "
             "feasible-space reference.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("If a feasible SA setting matches local search on the Candidate B objective, the "
             "QUBO route is viable and can be scaled (more splits/datasets) at that setting; "
             "if SA still trails local search even at higher budget, prefer local search for "
             "the objective study, or reconsider the QUBO encoding (e.g. constraint handling) "
             "before investing more in SA. Keep instances small enough for SA and exact "
             "verification.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Total runtime {total_time:.1f}s. "
             "Solver diagnostic; classical SA only; `src/qubo_wizard/` untouched; no "
             "quantum-advantage claim.*")
    (HERE / "results" / "solver_tuning_candidateB_report.md").write_text("\n".join(L))


def _lambda_effect(details):
    rows = [d for d in details if d.get("kind") == "SA" and d["reads"] == BASE_READS
            and d["sweeps"] == BASE_SWEEPS]
    infeas = [r for r in rows if not r["feasible"]]
    by_lam = {}
    for r in rows:
        if r["feasible"]:
            by_lam.setdefault(r["lam"], []).append(r["cB"])
    trend = ", ".join(f"lam{lam}: cB~{np.mean(v):.2f}" for lam, v in sorted(by_lam.items()))
    msg = (f"- **Penalty (lambda) effect** at (reads={BASE_READS}, sweeps={BASE_SWEEPS}): "
           f"{len(rows)-len(infeas)}/{len(rows)} feasible; ")
    msg += ("all lambda values feasible" if not infeas
            else f"{len(infeas)} infeasible at low lambda") + f". Objective by lambda: {trend}."
    return msg


def _budget_effect(details):
    rows = [d for d in details if d.get("kind") == "SA" and d["feasible"]
            and d["lam"] == BUDGET_LAMBDA]
    parts = [f"(reads={r['reads']},sweeps={r['sweeps']}): cB~{r['cB']}" for r in rows]
    return ("- **Budget effect** at lambda=" + str(BUDGET_LAMBDA) + " (across splits): "
            + "; ".join(parts) + ". Larger reads/sweeps "
            + "increase the objective if cB rises with budget; otherwise the base budget "
            "already suffices.")


def _competitive(split_blocks):
    comp = []
    for b in split_blocks:
        if b["best_by_cB"]:
            comp.append(b["best_by_cB"]["cB"] >= b["ls"]["cB"])
    n = sum(comp)
    return (f"- **Did SA become competitive with local search on the objective?** In "
            f"{n}/{len(split_blocks)} split(s), the best SA (by Candidate B score) matched or "
            "exceeded the local-search Candidate B score. "
            + ("SA is competitive on the objective." if n == len(split_blocks)
               else "SA still trails local search on the objective in at least one split."))


if __name__ == "__main__":
    main()
