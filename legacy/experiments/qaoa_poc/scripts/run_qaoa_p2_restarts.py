#!/usr/bin/env python3
"""
p=2 QAOA multi-restart robustness experiment.

Scientific question: is the low-energy probability concentration observed in
the single p=2 smoke run (gamma0=[0.1,0.1], beta0=[0.2,0.2]) robust across
several deterministic initializations, analogous to the completed p=1
five-restart characterization?

This does NOT rebuild WiSARD, does NOT reconstruct the QUBO, and does NOT
change the Hamiltonian. It reuses run_qaoa_smoke.py's load_instance(),
evaluate_params_multi(), and compute_distribution_metrics() and
run_qaoa_p2_smoke.py's run_single_restart_p2() (which itself only calls those
same functions) UNCHANGED; no second QAOA implementation. This is an IDEAL
STATEVECTOR SIMULATION, not execution on quantum hardware, and no quantum
advantage is claimed or implied.

--------------------------------------------------------------------------
Important interpretation rule (carried through to every output file)
--------------------------------------------------------------------------
The exact optimum for this instance was already obtained classically by
exhaustive enumeration, and simulated annealing already reaches it (see
experiments/qaoa_poc/results/exact_summary.json). This experiment does not
present QAOA as outperforming that classical solver. Its purpose is only to
demonstrate valid QUBO->Ising execution, QAOA feasibility on a real
QUBO-WiSARD instance, low-energy probability concentration relative to
uniform sampling, and how that concentration behaves going from p=1 to p=2.

--------------------------------------------------------------------------
Choice of the five deterministic p=2 initializations
--------------------------------------------------------------------------
    ([0.1,0.1],[0.2,0.2]), ([0.3,0.3],[0.2,0.2]), ([0.5,0.5],[0.4,0.4]),
    ([1.0,1.0],[0.5,0.5]), ([1.5,1.5],[1.0,1.0])

Periodicity check (same reasoning as run_qaoa_restarts.py, extended per layer):
RX(theta) is exactly 2*pi periodic up to a global phase, independent of what
other gates precede or follow it in the circuit (a global phase commutes
through every subsequent linear unitary, so it stays a global phase on the
FINAL state). The mixer angle for layer l is theta = 2*beta_l, so EACH of
beta_1 and beta_2 independently has an exact, Hamiltonian-independent period
of pi (~3.14159), regardless of its position (first or second layer). All
five (beta_1, beta_2) pairs here use values in {0.2, 0.4, 0.5, 1.0}, all
within a single period [0, pi), so none of the five restarts is a redundant
copy of another under this symmetry. gamma_1 and gamma_2 have no analogous
common period (same reasoning as p=1: 16 distinct h_r and 120 distinct J_rs
coefficients, no shared period across a real-valued, non-commensurate set),
so no gamma value is dropped on periodicity grounds either. No adjustment to
the suggested set was necessary.

Usage
-----
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_p2_restarts.py
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_p2_restarts.py --maxiter 150
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_p2_restarts.py --resume
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_p2_restarts.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is a project dependency
    tqdm = None

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_qaoa_smoke as smoke  # noqa: E402  (reused unchanged)
import run_qaoa_p2_smoke as p2smoke  # noqa: E402  (reused unchanged; no second implementation)

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = smoke.DEFAULT_RESULTS_DIR
DEFAULT_RESTARTS_DIR = DEFAULT_RESULTS_DIR / "qaoa_p2_restarts"
DEFAULT_P1_SUMMARY = DEFAULT_RESULTS_DIR / "qaoa_p1_restarts_summary.json"

# Each entry: (gamma1_0, gamma2_0, beta1_0, beta2_0)
INITIALIZATIONS = [
    (0.1, 0.1, 0.2, 0.2),
    (0.3, 0.3, 0.2, 0.2),
    (0.5, 0.5, 0.4, 0.4),
    (1.0, 1.0, 0.5, 0.5),
    (1.5, 1.5, 1.0, 1.0),
]


def _restart_path(restarts_dir: Path, i: int) -> Path:
    return restarts_dir / f"restart_{i:02d}.json"


def _load_saved_restart(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None  # treat as not-yet-completed; will be recomputed


def run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    instance = smoke.load_instance(args.results_dir, args.expected_R, args.energy_tol)
    R = instance["R"]

    print("mandatory correctness checks (before any optimization):")
    p1_check = p2smoke.p1_regression_check(instance, args.regression_tol)
    p2_check = p2smoke.p2_reduction_check(instance, args.reduction_tol)
    print(f"p1_regression passed (max_abs_error={p1_check['max_abs_error']:.3e})  "
         f"p2_reduction passed (max_discrepancy={p2_check['max_discrepancy']:.3e})")

    args.restarts_dir.mkdir(parents=True, exist_ok=True)
    n = len(INITIALIZATIONS)
    outer = tqdm(total=n, desc="p=2 restarts", unit="restart") if tqdm else None

    records: list[dict] = []
    for i, (g1_0, g2_0, b1_0, b2_0) in enumerate(INITIALIZATIONS):
        rpath = _restart_path(args.restarts_dir, i)
        cached = _load_saved_restart(rpath) if args.resume else None

        if cached is not None:
            record = cached
            print(f"restart {i}/{n - 1}: resumed from {rpath.relative_to(_ROOT)}")
        else:
            metrics, probs = p2smoke.run_single_restart_p2(
                instance, g1_0, g2_0, b1_0, b2_0, args.maxiter,
                args.prob_threshold, args.energy_tol, args.prob_tol,
                pbar_desc=f"restart {i + 1}/{n} optimizer evals",
                show_pbar=True, pbar_leave=False)
            record = dict(restart_index=i, **metrics)
            # save immediately: a crash on a later restart must not lose this one
            rpath.write_text(json.dumps(smoke._json_safe(record), indent=2))
            del probs  # per-restart probability vectors are not persisted

        records.append(record)
        if outer is not None:
            outer.set_postfix(
                final_E=f"{record['final_expected_energy']:.4f}",
                P_opt=f"{record['P_opt']:.2e}",
                P_low1pct=f"{record['P_lowest_1pct']:.3e}")
            outer.update(1)
        else:
            print(f"restart {i}/{n - 1}: final_E={record['final_expected_energy']:.4f}  "
                 f"P_opt={record['P_opt']:.4e}  P_lowest_1pct={record['P_lowest_1pct']:.4e}")

    if outer is not None:
        outer.close()

    # ------------------------------------------------------------------
    # Aggregate summary. All five restarts are included unconditionally.
    # ------------------------------------------------------------------
    n_states = 1 << R
    uniform_P_opt = 1.0 / n_states
    uniform_P_top10 = 10.0 / n_states
    uniform_P_lowest_1pct = instance["n_states_1pct"] / n_states

    final_energies = np.array([r["final_expected_energy"] for r in records])
    P_opts = np.array([r["P_opt"] for r in records])
    P_top10s = np.array([r["P_top10"] for r in records])
    P_lowest_1pcts = np.array([r["P_lowest_1pct"] for r in records])
    successes = [bool(r["optimizer_status"]["success"]) for r in records]

    idx_best_energy = int(np.argmin(final_energies))
    idx_best_P_opt = int(np.argmax(P_opts))
    idx_best_P_lowest_1pct = int(np.argmax(P_lowest_1pcts))
    n_optimum_supported = int(sum(1 for r in records if r["P_opt"] > args.prob_threshold))

    per_restart_rows = []
    for r in records:
        per_restart_rows.append(dict(
            restart_index=r["restart_index"],
            initial_gamma_1=r["initial_gamma_1"], initial_gamma_2=r["initial_gamma_2"],
            initial_beta_1=r["initial_beta_1"], initial_beta_2=r["initial_beta_2"],
            optimized_gamma_1=r["optimized_gamma_1"], optimized_gamma_2=r["optimized_gamma_2"],
            optimized_beta_1=r["optimized_beta_1"], optimized_beta_2=r["optimized_beta_2"],
            optimizer_success=r["optimizer_status"]["success"],
            optimizer_status=r["optimizer_status"]["status"],
            optimizer_message=r["optimizer_status"]["message"],
            nfev=r["optimizer_status"]["nfev"],
            initial_expected_energy=r["initial_expected_energy"],
            final_expected_energy=r["final_expected_energy"],
            improvement=r["improvement"],
            expectation_gap=r["expectation_gap"],
            table_vs_spin_expectation_agreement_error=
                r["final_checks"]["expectation_agreement_error"],
            most_probable_bitstring=r["most_probable_state"]["bitstring"],
            most_probable_probability=r["most_probable_state"]["probability"],
            most_probable_energy=r["most_probable_state"]["energy"],
            most_probable_cardinality=r["most_probable_state"]["cardinality"],
            best_supported_bitstring=(r["best_supported_state"]["bitstring"]
                                      if r["best_supported_state"] else None),
            best_supported_probability=(r["best_supported_state"]["probability"]
                                        if r["best_supported_state"] else None),
            best_supported_gap=(r["best_supported_state"]["gap_to_exact"]
                                if r["best_supported_state"] else None),
            best_supported_cardinality=(r["best_supported_state"]["cardinality"]
                                        if r["best_supported_state"] else None),
            P_opt=r["P_opt"], P_cardinality_9=r["P_cardinality_9"],
            P_cardinality_10=r["P_cardinality_10"], P_top10=r["P_top10"],
            P_lowest_1pct=r["P_lowest_1pct"],
            P_opt_enrichment=r["P_opt"] / uniform_P_opt,
            P_top10_enrichment=r["P_top10"] / uniform_P_top10,
            P_lowest_1pct_enrichment=r["P_lowest_1pct"] / uniform_P_lowest_1pct,
        ))

    # ------------------------------------------------------------------
    # Descriptive p=1 vs p=2 comparison (no significance testing, n=5 each)
    # ------------------------------------------------------------------
    p1_vs_p2 = None
    if args.p1_summary.exists():
        p1_summary = json.loads(args.p1_summary.read_text())
        p1_vs_p2 = dict(
            note="Descriptive comparison only. n=5 restarts per depth; no significance "
                "test is performed or implied. QAOA is not presented as outperforming "
                "the classical solver, which already reaches the exact optimum.",
            source_p1=str(args.p1_summary.relative_to(_ROOT)),
            final_expected_energy=dict(
                p1_mean=p1_summary["final_expected_energy"]["mean"],
                p2_mean=float(final_energies.mean()),
                p1_median=p1_summary["final_expected_energy"]["median"],
                p2_median=float(np.median(final_energies)),
                p1_best=p1_summary["final_expected_energy"]["best"],
                p2_best=float(final_energies.min()),
            ),
            P_opt=dict(
                p1_mean=p1_summary["P_opt"]["mean"], p2_mean=float(P_opts.mean()),
                p1_median=p1_summary["P_opt"]["median"], p2_median=float(np.median(P_opts)),
                p1_best=p1_summary["P_opt"]["best"], p2_best=float(P_opts.max()),
            ),
            P_top10=dict(
                p1_mean=p1_summary["P_top10"]["mean"], p2_mean=float(P_top10s.mean()),
                p1_median=p1_summary["P_top10"]["median"], p2_median=float(np.median(P_top10s)),
            ),
            P_lowest_1pct=dict(
                p1_mean=p1_summary["P_lowest_1pct"]["mean"], p2_mean=float(P_lowest_1pcts.mean()),
                p1_median=p1_summary["P_lowest_1pct"]["median"],
                p2_median=float(np.median(P_lowest_1pcts)),
            ),
        )
    else:
        print(f"NOTE: {args.p1_summary} not found; skipping p1-vs-p2 comparison.")

    summary = dict(
        p=2,
        n_qubits=R,
        n_restarts=n,
        initializations=[dict(gamma1_0=a, gamma2_0=b, beta1_0=c, beta2_0=d)
                         for a, b, c, d in INITIALIZATIONS],
        maxiter=args.maxiter,
        simulation="ideal statevector (qiskit.quantum_info.Statevector); not quantum hardware",
        interpretation_note=(
            "The exact optimum was already obtained classically by exhaustive enumeration "
            "and SA already reaches it. This experiment demonstrates valid QUBO->Ising "
            "execution, QAOA feasibility, and low-energy probability concentration -- it "
            "does not claim QAOA outperforms the classical solver, and enrichment ratios "
            "below are descriptive, not a speedup or quantum-advantage claim."
        ),
        p1_regression_check=p1_check,
        p2_to_p1_reduction_check=p2_check,
        final_expected_energy=dict(
            mean=float(final_energies.mean()), std=float(final_energies.std(ddof=1)),
            median=float(np.median(final_energies)), best=float(final_energies.min()),
            restart_with_best=idx_best_energy,
        ),
        P_opt=dict(
            mean=float(P_opts.mean()), std=float(P_opts.std(ddof=1)),
            median=float(np.median(P_opts)), best=float(P_opts.max()),
            restart_with_best=idx_best_P_opt,
        ),
        P_top10=dict(mean=float(P_top10s.mean()), median=float(np.median(P_top10s)),
                     best=float(P_top10s.max())),
        P_lowest_1pct=dict(mean=float(P_lowest_1pcts.mean()), median=float(np.median(P_lowest_1pcts)),
                           best=float(P_lowest_1pcts.max()), restart_with_best=idx_best_P_lowest_1pct),
        n_restarts_optimizer_success=int(sum(successes)),
        n_restarts_optimum_above_prob_threshold=n_optimum_supported,
        prob_threshold=args.prob_threshold,
        best_energy_restart=dict(index=idx_best_energy,
                                 initial=INITIALIZATIONS[idx_best_energy],
                                 final_expected_energy=records[idx_best_energy]["final_expected_energy"]),
        best_P_opt_restart=dict(index=idx_best_P_opt,
                                initial=INITIALIZATIONS[idx_best_P_opt],
                                P_opt=records[idx_best_P_opt]["P_opt"]),
        best_P_lowest_1pct_restart=dict(index=idx_best_P_lowest_1pct,
                                        initial=INITIALIZATIONS[idx_best_P_lowest_1pct],
                                        P_lowest_1pct=records[idx_best_P_lowest_1pct]["P_lowest_1pct"]),
        same_restart_best_energy_and_best_P_opt=(idx_best_energy == idx_best_P_opt),
        same_restart_best_energy_and_best_P_lowest_1pct=(idx_best_energy == idx_best_P_lowest_1pct),
        uniform_baselines=dict(
            P_opt=uniform_P_opt, P_top10=uniform_P_top10, P_lowest_1pct=uniform_P_lowest_1pct,
            n_states=n_states, n_states_lowest_1pct=instance["n_states_1pct"],
        ),
        p1_vs_p2_comparison=p1_vs_p2,
        per_restart=per_restart_rows,
        source_files=dict(
            ising_coefficients_npz=str(instance["coeff_path"].relative_to(_ROOT)),
            exact_state_space_npz=str(instance["state_space_path"].relative_to(_ROOT)),
            exact_summary_json=str(instance["exact_summary_path"].relative_to(_ROOT)),
        ),
        restarts_dir=str(args.restarts_dir.relative_to(_ROOT)),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_time_s=round(time.perf_counter() - t0, 3),
    )

    summary_path = args.results_dir / "qaoa_p2_restarts_summary.json"
    summary_path.write_text(json.dumps(smoke._json_safe(summary), indent=2))

    csv_path = args.results_dir / "qaoa_p2_restarts_summary.csv"
    pd.DataFrame(per_restart_rows).to_csv(csv_path, index=False)

    # ---- concise terminal summary, no per-state dump ----
    print("\n=== p=2 restarts: all 5 included, none excluded ===")
    for r in records:
        print(f"  restart {r['restart_index']}  "
             f"(g1={r['initial_gamma_1']:.2f},g2={r['initial_gamma_2']:.2f}, "
             f"b1={r['initial_beta_1']:.2f},b2={r['initial_beta_2']:.2f}) "
             f"-> E={r['final_expected_energy']:.6f}  P_opt={r['P_opt']:.4e}  "
             f"P_lowest_1pct={r['P_lowest_1pct']:.4e}  "
             f"success={r['optimizer_status']['success']}")
    print(f"final_expected_energy: mean={summary['final_expected_energy']['mean']:.6f}  "
         f"std={summary['final_expected_energy']['std']:.6f}  "
         f"median={summary['final_expected_energy']['median']:.6f}  "
         f"best={summary['final_expected_energy']['best']:.6f} (restart {idx_best_energy})")
    print(f"P_opt: mean={summary['P_opt']['mean']:.4e}  median={summary['P_opt']['median']:.4e}  "
         f"best={summary['P_opt']['best']:.4e} (restart {idx_best_P_opt})")
    print(f"P_top10: mean={summary['P_top10']['mean']:.4e}  median={summary['P_top10']['median']:.4e}")
    print(f"P_lowest_1pct: mean={summary['P_lowest_1pct']['mean']:.4e}  "
         f"median={summary['P_lowest_1pct']['median']:.4e}  "
         f"best={summary['P_lowest_1pct']['best']:.4e} (restart {idx_best_P_lowest_1pct})")
    print(f"optimizer_success: {summary['n_restarts_optimizer_success']}/{n}   "
         f"P_opt above prob_threshold: {n_optimum_supported}/{n}")
    if p1_vs_p2:
        fe = p1_vs_p2["final_expected_energy"]
        po = p1_vs_p2["P_opt"]
        print(f"p1 vs p2 (descriptive only): mean_E {fe['p1_mean']:.4f} -> {fe['p2_mean']:.4f}   "
             f"best_E {fe['p1_best']:.4f} -> {fe['p2_best']:.4f}   "
             f"mean_P_opt {po['p1_mean']:.4e} -> {po['p2_mean']:.4e}   "
             f"best_P_opt {po['p1_best']:.4e} -> {po['p2_best']:.4e}")
    print(f"wrote: {summary_path.relative_to(_ROOT)}")
    print(f"wrote: {csv_path.relative_to(_ROOT)}")
    print(f"per-restart files under: {args.restarts_dir.relative_to(_ROOT)}/")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="p=2 QAOA robustness-to-initialization experiment: 5 deterministic "
                    "(gamma1_0,gamma2_0,beta1_0,beta2_0) restarts, reusing the validated "
                    "p=1/p=2 smoke implementations unchanged. No quantum hardware, no "
                    "quantum advantage claim.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, dest="results_dir",
                   help="Directory containing ising_coefficients.npz, exact_state_space.npz, "
                        "exact_summary.json, and where the aggregate summary is written.")
    p.add_argument("--restarts-dir", type=Path, default=DEFAULT_RESTARTS_DIR, dest="restarts_dir",
                   help="Directory for one JSON file per restart (checkpointed immediately "
                        "after each restart completes).")
    p.add_argument("--p1-summary", type=Path, default=DEFAULT_P1_SUMMARY, dest="p1_summary",
                   help="Path to qaoa_p1_restarts_summary.json, for the descriptive p=1-vs-p=2 "
                        "comparison. Skipped with a note if not found.")
    p.add_argument("--expected-R", type=int, default=16, dest="expected_R",
                   help="Abort if the loaded Hamiltonian's qubit count does not match this.")
    p.add_argument("--maxiter", type=int, default=150,
                   help="Max COBYLA function evaluations per restart. The p=2 smoke test "
                        "still had optimizer_success=False at maxiter=100, hence 150 here.")
    p.add_argument("--resume", action="store_true",
                   help="Skip restarts whose result file already exists under --restarts-dir "
                        "and load their saved metrics instead of recomputing.")
    p.add_argument("--prob-threshold", type=float, default=1e-4, dest="prob_threshold",
                   help="Minimum probability for a state to count as 'supported', and for "
                        "counting how many restarts give the exact optimum itself that much "
                        "support.")
    p.add_argument("--energy-tol", type=float, default=1e-6, dest="energy_tol",
                   help="Tolerance for energy-based sanity checks (shared with the smoke tests).")
    p.add_argument("--prob-tol", type=float, default=1e-8, dest="prob_tol",
                   help="Tolerance for the probabilities-sum-to-one sanity check.")
    p.add_argument("--regression-tol", type=float, default=1e-9, dest="regression_tol",
                   help="Tolerance for the mandatory p=1 regression check.")
    p.add_argument("--reduction-tol", type=float, default=1e-9, dest="reduction_tol",
                   help="Tolerance for the mandatory p=2->p=1 reduction check.")
    return p.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
