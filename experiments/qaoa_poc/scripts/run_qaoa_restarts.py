#!/usr/bin/env python3
"""
p=1 QAOA multi-restart robustness experiment.

Scientific question: does p=1 QAOA consistently concentrate probability toward
low-energy QUBO-WiSARD states across several deterministic initial parameter
choices, or was the single smoke-test result (gamma0=0.1, beta0=0.2) an
accident of that one starting point?

This does NOT rebuild WiSARD, does NOT reconstruct the QUBO, and does NOT
change the Hamiltonian, alpha/beta/lambda, or coefficients. It reuses the
already-validated instance loader, circuit builder, and single-restart
optimizer from run_qaoa_smoke.py unchanged (imported, not reimplemented) and
simply calls run_single_restart() five times from five deterministic starting
points, p=1 fixed. This is an IDEAL STATEVECTOR SIMULATION, not execution on
quantum hardware, and no quantum advantage is claimed or implied.

--------------------------------------------------------------------------
Choice of the five deterministic initializations
--------------------------------------------------------------------------
    (0.1, 0.2), (0.3, 0.2), (0.5, 0.4), (1.0, 0.5), (1.5, 1.0)

Periodicity considerations (checked, not assumed):
  - RX(theta) is exactly 2*pi periodic in theta up to a global phase (verified
    for this qiskit installation in run_qaoa_smoke.py), and the mixer angle is
    theta = 2*beta, so beta has an EXACT, Hamiltonian-independent physical
    period of pi (~3.14159). All five beta0 values (0.2, 0.2, 0.4, 0.5, 1.0)
    lie within a single period [0, pi), so none of them are redundant restarts
    of one another under this symmetry.
  - RZ/RZZ are likewise 2*pi periodic in their own angle, but that angle is
    theta = 2*gamma*h_r (or 2*gamma*J_rs), which is DIFFERENT for every one of
    the 16 h_r and 120 J_rs coefficients (this instance's h ranges ~1.36-2.92,
    J ~0.75-0.78; see ising_coefficients.npz). There is therefore no single
    common period in gamma shared by every term, unlike the textbook unweighted
    MaxCut case where all edge weights are equal. No gamma value is discarded
    as redundant on periodicity grounds.
  - The chosen gamma0 range (0.1 to 1.5) keeps every individual RZ/RZZ angle
    within a few multiples of 2*pi given the coefficient magnitudes above, so
    the probes explore materially different regions of the landscape without
    aliasing back onto each other by construction. This is the same set
    suggested when this experiment was requested; it is kept as-is (spanning
    gamma and beta jointly, already respecting the one exact periodicity that
    applies here) rather than replaced with an arbitrary alternative.

Usage
-----
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_restarts.py
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_restarts.py --maxiter 100
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_restarts.py --resume
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_restarts.py --help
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

import run_qaoa_smoke as smoke  # noqa: E402  (the validated p=1 implementation, reused unchanged)

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = _ROOT / "experiments" / "qaoa_poc" / "results"
DEFAULT_RESTARTS_DIR = DEFAULT_RESULTS_DIR / "qaoa_p1_restarts"

INITIALIZATIONS = [(0.1, 0.2), (0.3, 0.2), (0.5, 0.4), (1.0, 0.5), (1.5, 1.0)]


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
    args.restarts_dir.mkdir(parents=True, exist_ok=True)

    n = len(INITIALIZATIONS)
    outer = tqdm(total=n, desc="p=1 restarts", unit="restart") if tqdm else None

    records: list[dict] = []
    for i, (gamma0, beta0) in enumerate(INITIALIZATIONS):
        rpath = _restart_path(args.restarts_dir, i)
        cached = _load_saved_restart(rpath) if args.resume else None

        if cached is not None:
            record = cached
            print(f"restart {i}/{n - 1}: resumed from {rpath.relative_to(_ROOT)}")
        else:
            metrics, probs = smoke.run_single_restart(
                instance, gamma0, beta0, args.maxiter,
                args.prob_threshold, args.energy_tol, args.landscape_tol, args.prob_tol,
                pbar_desc=f"restart {i + 1}/{n} optimizer evals",
                show_pbar=True, pbar_leave=False)
            record = dict(restart_index=i, **metrics)
            # save immediately: a crash on a later restart must not lose this one
            rpath.write_text(json.dumps(smoke._json_safe(record), indent=2))
            del probs  # per-restart probability vectors are not persisted (65536 x 5 floats, unused downstream)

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
    n_optimum_supported = int(sum(1 for r in records if r["P_opt"] > args.prob_threshold))

    per_restart_rows = []
    for r in records:
        per_restart_rows.append(dict(
            restart_index=r["restart_index"],
            initial_gamma=r["initial_gamma"], initial_beta=r["initial_beta"],
            optimized_gamma=r["optimized_gamma"], optimized_beta=r["optimized_beta"],
            optimizer_success=r["optimizer_status"]["success"],
            optimizer_status=r["optimizer_status"]["status"],
            optimizer_message=r["optimizer_status"]["message"],
            nfev=r["optimizer_status"]["nfev"],
            initial_expected_energy=r["initial_expected_energy"],
            final_expected_energy=r["final_expected_energy"],
            improvement=r["improvement"],
            expectation_gap=r["expectation_gap"],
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

    summary = dict(
        p=1,
        n_qubits=R,
        n_restarts=n,
        initializations=[dict(gamma0=g, beta0=b) for g, b in INITIALIZATIONS],
        maxiter=args.maxiter,
        simulation="ideal statevector (qiskit.quantum_info.Statevector); not quantum hardware",
        note="Descriptive concentration ratios only; no quantum advantage is claimed.",
        final_expected_energy=dict(
            mean=float(final_energies.mean()), std=float(final_energies.std(ddof=1)),
            median=float(np.median(final_energies)), best=float(final_energies.min()),
            restart_with_best=idx_best_energy,
        ),
        P_opt=dict(
            mean=float(P_opts.mean()), median=float(np.median(P_opts)),
            best=float(P_opts.max()), restart_with_best=idx_best_P_opt,
        ),
        P_top10=dict(mean=float(P_top10s.mean()), median=float(np.median(P_top10s))),
        P_lowest_1pct=dict(mean=float(P_lowest_1pcts.mean()), median=float(np.median(P_lowest_1pcts))),
        n_restarts_optimizer_success=int(sum(successes)),
        n_restarts_optimum_above_prob_threshold=n_optimum_supported,
        prob_threshold=args.prob_threshold,
        best_energy_restart=dict(index=idx_best_energy,
                                 initial_gamma=records[idx_best_energy]["initial_gamma"],
                                 initial_beta=records[idx_best_energy]["initial_beta"],
                                 final_expected_energy=records[idx_best_energy]["final_expected_energy"]),
        best_P_opt_restart=dict(index=idx_best_P_opt,
                                initial_gamma=records[idx_best_P_opt]["initial_gamma"],
                                initial_beta=records[idx_best_P_opt]["initial_beta"],
                                P_opt=records[idx_best_P_opt]["P_opt"]),
        same_restart_best_energy_and_best_P_opt=(idx_best_energy == idx_best_P_opt),
        uniform_baselines=dict(
            P_opt=uniform_P_opt, P_top10=uniform_P_top10, P_lowest_1pct=uniform_P_lowest_1pct,
            n_states=n_states, n_states_lowest_1pct=instance["n_states_1pct"],
        ),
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

    summary_path = args.results_dir / "qaoa_p1_restarts_summary.json"
    summary_path.write_text(json.dumps(smoke._json_safe(summary), indent=2))

    csv_path = args.results_dir / "qaoa_p1_restarts_summary.csv"
    pd.DataFrame(per_restart_rows).to_csv(csv_path, index=False)

    # ---- concise terminal summary, no per-state dump ----
    print("\n=== p=1 restarts: all 5 included, none excluded ===")
    for r in records:
        print(f"  restart {r['restart_index']}  (g0={r['initial_gamma']:.2f}, "
             f"b0={r['initial_beta']:.2f}) -> E={r['final_expected_energy']:.6f}  "
             f"P_opt={r['P_opt']:.4e}  P_lowest_1pct={r['P_lowest_1pct']:.4e}  "
             f"success={r['optimizer_status']['success']}")
    print(f"final_expected_energy: mean={summary['final_expected_energy']['mean']:.6f}  "
         f"std={summary['final_expected_energy']['std']:.6f}  "
         f"median={summary['final_expected_energy']['median']:.6f}  "
         f"best={summary['final_expected_energy']['best']:.6f} (restart {idx_best_energy})")
    print(f"P_opt: mean={summary['P_opt']['mean']:.4e}  median={summary['P_opt']['median']:.4e}  "
         f"best={summary['P_opt']['best']:.4e} (restart {idx_best_P_opt})")
    print(f"P_top10: mean={summary['P_top10']['mean']:.4e}  median={summary['P_top10']['median']:.4e}")
    print(f"P_lowest_1pct: mean={summary['P_lowest_1pct']['mean']:.4e}  "
         f"median={summary['P_lowest_1pct']['median']:.4e}")
    print(f"optimizer_success: {summary['n_restarts_optimizer_success']}/{n}   "
         f"P_opt above prob_threshold: {n_optimum_supported}/{n}   "
         f"same restart best-energy & best-P_opt: {summary['same_restart_best_energy_and_best_P_opt']}")
    print(f"wrote: {summary_path.relative_to(_ROOT)}")
    print(f"wrote: {csv_path.relative_to(_ROOT)}")
    print(f"per-restart files under: {args.restarts_dir.relative_to(_ROOT)}/")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="p=1 QAOA robustness-to-initialization experiment: 5 deterministic "
                    "(gamma0, beta0) restarts, reusing the validated smoke-test "
                    "implementation unchanged. No quantum hardware, no quantum advantage "
                    "claim.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, dest="results_dir",
                   help="Directory containing ising_coefficients.npz, exact_state_space.npz, "
                        "exact_summary.json, and where the aggregate summary is written.")
    p.add_argument("--restarts-dir", type=Path, default=DEFAULT_RESTARTS_DIR, dest="restarts_dir",
                   help="Directory for one JSON file per restart (checkpointed immediately "
                        "after each restart completes).")
    p.add_argument("--expected-R", type=int, default=16, dest="expected_R",
                   help="Abort if the loaded Hamiltonian's qubit count does not match this.")
    p.add_argument("--maxiter", type=int, default=100,
                   help="Max COBYLA function evaluations per restart.")
    p.add_argument("--resume", action="store_true",
                   help="Skip restarts whose result file already exists under --restarts-dir "
                        "and load their saved metrics instead of recomputing.")
    p.add_argument("--prob-threshold", type=float, default=1e-4, dest="prob_threshold",
                   help="Minimum probability for a state to count as 'supported', and for "
                        "counting how many restarts give the exact optimum itself that much "
                        "support.")
    p.add_argument("--energy-tol", type=float, default=1e-6, dest="energy_tol",
                   help="Tolerance for energy-based sanity checks (shared with the smoke test).")
    p.add_argument("--landscape-tol", type=float, default=1e-8, dest="landscape_tol",
                   help="Tolerance for the pre-optimization flatness check on each restart.")
    p.add_argument("--prob-tol", type=float, default=1e-8, dest="prob_tol",
                   help="Tolerance for the probabilities-sum-to-one sanity check.")
    return p.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
