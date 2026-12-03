#!/usr/bin/env python3
"""
Minimal depth-p=2 QAOA smoke test: validates that the generalized (arbitrary-p)
circuit/evaluation logic in run_qaoa_smoke.py behaves correctly before it is
used for a real p=2 experiment. This is a correctness/plumbing test, not the
final p=2 experiment: one deterministic initialization, a single optimizer
run, p=2 only.

It does NOT rebuild or retrain WiSARD, does NOT reconstruct the QUBO, and does
NOT change the Hamiltonian, alpha/beta/lambda, or coefficient scaling. It
reuses run_qaoa_smoke.py's load_instance(), build_qaoa_circuit(),
evaluate_params_multi(), and compute_distribution_metrics() UNCHANGED; no
second, independent QAOA implementation is built here.

This is an IDEAL STATEVECTOR SIMULATION (qiskit.quantum_info.Statevector), not
execution on quantum hardware, and no quantum advantage is claimed or implied.

--------------------------------------------------------------------------
Parameter convention (explicit, per run_qaoa_smoke.build_qaoa_circuit)
--------------------------------------------------------------------------
    gammas = [gamma_1, gamma_2], betas = [beta_1, beta_2]

State preparation |+>^R, then layer 1 (U_C(gamma_1), U_M(beta_1)), then layer 2
(U_C(gamma_2), U_M(beta_2)), so the final state is

    U_M(beta_2) U_C(gamma_2) U_M(beta_1) U_C(gamma_1) |+>^R

i.e. layer 1 acts first (closest to the initial state), layer 2 acts last.

--------------------------------------------------------------------------
Two mandatory correctness checks, run automatically BEFORE optimization
--------------------------------------------------------------------------
1. p=1 regression: the generalized evaluator, called with a single layer,
   must reproduce fixed reference energies captured from the SMOKE-TESTED
   p=1 implementation before it was generalized to depth p (see
   P1_REGRESSION_REFERENCE below; these are not recomputed by the current
   code, so this is a real regression check, not a tautology).
2. p=2 -> p=1 reduction: p=2 with (gamma_2, beta_2) = (0, 0) must reproduce
   the p=1 probability vector, expected energy, and P_opt exactly (RZ(0),
   RZZ(0), RX(0) are all the identity, so the second layer is a true no-op;
   this is an algebraic identity, not an approximation).

Both raise SystemExit (nonzero exit, nothing written) if they fail.

Usage
-----
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_p2_smoke.py
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_p2_smoke.py --maxiter 100
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_p2_smoke.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is a project dependency
    tqdm = None

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_qaoa_smoke as smoke  # noqa: E402  (reused unchanged; no second implementation)

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = smoke.DEFAULT_RESULTS_DIR
DEFAULT_P1_SUMMARY = DEFAULT_RESULTS_DIR / "qaoa_p1_restarts_summary.json"

# Captured from the validated p=1 implementation BEFORE it was generalized to
# depth p (see the conversation history / earlier landscape_probe output).
# Comparing against these fixed literals, not against a freshly recomputed
# value, is what makes this a genuine regression check.
P1_REGRESSION_REFERENCE = {
    (0.0, 0.0): dict(e_table=-129.57602041246847, e_spin=-129.57602041246867),
    (0.1, 0.2): dict(e_table=-111.35195984686527, e_spin=-111.35195984686575),
    (0.2, 0.3): dict(e_table=-98.76205843926691, e_spin=-98.76205843926765),
    (0.4, 0.2): dict(e_table=-123.47653438372848, e_spin=-123.47653438372876),
}

# (gamma_1, beta_1) points for the p=2-with-zero-second-layer reduction check.
P2_REDUCTION_TEST_POINTS = [(0.1, 0.2), (1.5, 1.0)]


def p1_regression_check(instance: dict, tol: float) -> dict:
    R, h, Jut, constant = instance["R"], instance["h"], instance["Jut"], instance["constant"]
    energy_table, z = instance["energy_table"], instance["z"]

    rows = []
    max_err = 0.0
    for (gamma, beta), ref in P1_REGRESSION_REFERENCE.items():
        probs, e_table, e_spin = smoke.evaluate_params(R, h, Jut, constant, energy_table, z,
                                                        gamma, beta)
        err = max(abs(e_table - ref["e_table"]), abs(e_spin - ref["e_spin"]))
        max_err = max(max_err, err)
        rows.append(dict(gamma=gamma, beta=beta, e_table=e_table, e_table_ref=ref["e_table"],
                         e_spin=e_spin, e_spin_ref=ref["e_spin"], abs_error=err))
        print(f"  p1 regression  gamma={gamma:.3f} beta={beta:.3f}  "
             f"E={e_table:.8f}  ref={ref['e_table']:.8f}  |diff|={err:.3e}")

    if max_err > tol:
        raise SystemExit(
            f"FATAL: p=1 regression check failed. max_abs_error={max_err:.3e} exceeds "
            f"tolerance {tol:.1e} against the pre-generalization reference values. The "
            f"depth-p refactor changed p=1 behavior. Aborting before any optimization.")
    return dict(rows=rows, max_abs_error=max_err, tolerance=tol, passed=True)


def p2_reduction_check(instance: dict, tol: float) -> dict:
    R, h, Jut, constant = instance["R"], instance["h"], instance["Jut"], instance["constant"]
    energy_table, z = instance["energy_table"], instance["z"]
    exact_idx = instance["exact_idx"]

    rows = []
    max_err = 0.0
    for gamma1, beta1 in P2_REDUCTION_TEST_POINTS:
        probs_p1, e_table_p1, _ = smoke.evaluate_params(R, h, Jut, constant, energy_table, z,
                                                        gamma1, beta1)
        probs_p2, e_table_p2, _ = smoke.evaluate_params_multi(
            R, h, Jut, constant, energy_table, z, [gamma1, 0.0], [beta1, 0.0])

        max_prob_diff = float(np.max(np.abs(probs_p1 - probs_p2)))
        e_diff = abs(e_table_p1 - e_table_p2)
        P_opt_p1 = float(probs_p1[exact_idx])
        P_opt_p2 = float(probs_p2[exact_idx])
        p_opt_diff = abs(P_opt_p1 - P_opt_p2)

        err = max(max_prob_diff, e_diff, p_opt_diff)
        max_err = max(max_err, err)
        rows.append(dict(gamma1=gamma1, beta1=beta1, max_prob_vector_abs_diff=max_prob_diff,
                         energy_abs_diff=e_diff, P_opt_p1=P_opt_p1, P_opt_p2=P_opt_p2,
                         P_opt_abs_diff=p_opt_diff))
        print(f"  p2->p1 reduction  gamma1={gamma1:.3f} beta1={beta1:.3f}  "
             f"max|dprob|={max_prob_diff:.3e}  dE={e_diff:.3e}  dP_opt={p_opt_diff:.3e}")

    if max_err > tol:
        raise SystemExit(
            f"FATAL: p=2 -> p=1 reduction check failed. max discrepancy={max_err:.3e} "
            f"exceeds tolerance {tol:.1e}. With (gamma_2, beta_2)=(0,0) the second layer "
            f"must be an exact no-op (RZ(0)=RZZ(0)=RX(0)=identity); a failure here means "
            f"the depth-p circuit/layer ordering is wrong. Aborting before any optimization.")
    return dict(rows=rows, max_discrepancy=max_err, tolerance=tol, passed=True)


def run_single_restart_p2(instance: dict, gamma1_0: float, gamma2_0: float,
                          beta1_0: float, beta2_0: float, maxiter: int,
                          prob_threshold: float, energy_tol: float, prob_tol: float,
                          pbar_desc: str = "QAOA p=2 optimization",
                          show_pbar: bool = True, pbar_leave: bool = True):
    """One p=2 restart: COBYLA optimization over 4 parameters + metrics.

    Mirrors run_qaoa_smoke.run_single_restart's p=1 structure and return
    convention: (metrics: dict-of-JSON-safe-values, probs: ndarray[2**R]),
    with probs kept OUT of metrics so callers never accidentally serialize a
    65536-entry array into a per-restart JSON. Reuses evaluate_params_multi
    and compute_distribution_metrics unchanged; no separate implementation.
    """
    t0 = time.perf_counter()
    R, h, Jut, constant = instance["R"], instance["h"], instance["Jut"], instance["constant"]
    energy_table, z = instance["energy_table"], instance["z"]
    E_exact_ref = instance["E_exact_ref"]

    gammas0 = [gamma1_0, gamma2_0]
    betas0 = [beta1_0, beta2_0]
    _, initial_energy, _ = smoke.evaluate_params_multi(R, h, Jut, constant, energy_table, z,
                                                       gammas0, betas0)

    n_eval = {"n": 0}
    best = {"energy": None}
    pbar = (tqdm(total=maxiter, desc=pbar_desc, unit="eval", leave=pbar_leave)
           if (tqdm and show_pbar) else None)

    def objective(params):
        g1, g2, b1, b2 = params
        _, exp_qubo, _ = smoke.evaluate_params_multi(R, h, Jut, constant, energy_table, z,
                                                      [g1, g2], [b1, b2])
        n_eval["n"] += 1
        if best["energy"] is None or exp_qubo < best["energy"]:
            best["energy"] = exp_qubo
        if pbar is not None:
            pbar.set_postfix(energy=f"{exp_qubo:.4f}", best=f"{best['energy']:.4f}")
            pbar.update(1)
        return exp_qubo

    x0 = [gamma1_0, gamma2_0, beta1_0, beta2_0]
    res = minimize(objective, x0=x0, method="COBYLA", options={"maxiter": maxiter})
    if pbar is not None:
        pbar.close()

    gamma1_opt, gamma2_opt, beta1_opt, beta2_opt = (float(v) for v in res.x)
    probs, exp_qubo_final, exp_ising_final = smoke.evaluate_params_multi(
        R, h, Jut, constant, energy_table, z,
        [gamma1_opt, gamma2_opt], [beta1_opt, beta2_opt])
    improvement = initial_energy - exp_qubo_final

    # ---- final sanity checks: genuine numerical inconsistencies abort (these
    # are correctness guards, not performance judgments); COBYLA
    # non-convergence ("success": False) is recorded as ordinary data ----
    prob_sum_err = abs(float(probs.sum()) - 1.0)
    expectation_agreement_err = abs(exp_qubo_final - exp_ising_final)
    final_checks = dict(
        probabilities_sum_to_one=(prob_sum_err <= prob_tol),
        table_vs_spin_expectation_agree=(expectation_agreement_err <= energy_tol),
    )
    if not all(final_checks.values()):
        raise SystemExit(
            f"FATAL: post-optimization sanity checks failed: {final_checks} "
            f"(prob_sum_err={prob_sum_err:.3e}, expectation_agreement_err="
            f"{expectation_agreement_err:.3e})")

    dist_metrics = smoke.compute_distribution_metrics(instance, probs, prob_threshold)

    metrics = dict(
        p=2, n_qubits=R,
        simulation="ideal statevector (qiskit.quantum_info.Statevector); not quantum hardware",
        parameter_convention="gammas=[gamma_1,gamma_2], betas=[beta_1,beta_2]; layer 1 "
                             "(U_C(gamma_1),U_M(beta_1)) acts first, layer 2 acts last: "
                             "U_M(beta_2) U_C(gamma_2) U_M(beta_1) U_C(gamma_1) |+>^R",
        initial_gamma_1=gamma1_0, initial_gamma_2=gamma2_0,
        initial_beta_1=beta1_0, initial_beta_2=beta2_0,
        optimized_gamma_1=gamma1_opt, optimized_gamma_2=gamma2_opt,
        optimized_beta_1=beta1_opt, optimized_beta_2=beta2_opt,
        n_optimizer_evaluations=n_eval["n"],
        optimizer_status=dict(success=bool(res.success), status=int(getattr(res, "status", -1)),
                              message=str(res.message), nfev=int(getattr(res, "nfev", n_eval["n"]))),
        initial_expected_energy=initial_energy,
        final_expected_energy=exp_qubo_final,
        improvement=improvement,
        expected_qubo_energy=exp_qubo_final,
        expected_ising_energy_spin_crosscheck=exp_ising_final,
        exact_optimum_energy=E_exact_ref,
        expectation_gap=exp_qubo_final - E_exact_ref,
        **dist_metrics,
        final_checks=dict(prob_sum_error=prob_sum_err,
                          expectation_agreement_error=expectation_agreement_err, **final_checks),
        wall_time_s=round(time.perf_counter() - t0, 3),
    )
    return metrics, probs


def run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    instance = smoke.load_instance(args.results_dir, args.expected_R, args.energy_tol)
    R = instance["R"]

    print("mandatory correctness checks (before any optimization):")
    p1_check = p1_regression_check(instance, args.regression_tol)
    p2_check = p2_reduction_check(instance, args.reduction_tol)
    print(f"p1_regression passed (max_abs_error={p1_check['max_abs_error']:.3e})  "
         f"p2_reduction passed (max_discrepancy={p2_check['max_discrepancy']:.3e})")

    metrics, probs = run_single_restart_p2(
        instance, args.gamma1, args.gamma2, args.beta1, args.beta2, args.maxiter,
        args.prob_threshold, args.energy_tol, args.prob_tol,
        pbar_desc="QAOA p=2 optimization", show_pbar=True, pbar_leave=True)

    # ---- descriptive comparison with the p=1 restarts (diagnostics only) ----
    p1_comparison = None
    if args.p1_summary.exists():
        p1_summary = json.loads(args.p1_summary.read_text())
        best_p1_energy = float(p1_summary["final_expected_energy"]["best"])
        best_p1_P_opt = float(p1_summary["P_opt"]["best"])
        p1_comparison = dict(
            source=str(args.p1_summary.relative_to(_ROOT)),
            best_p1_final_expected_energy=best_p1_energy,
            best_p1_P_opt=best_p1_P_opt,
            p2_lower_energy_than_best_p1=bool(metrics["final_expected_energy"] < best_p1_energy),
            p2_higher_P_opt_than_best_p1=bool(metrics["P_opt"] > best_p1_P_opt),
            note="Descriptive only, from a single p=2 initialization; not a claim that "
                "p=2 is better or worse than p=1 in general.",
        )
    else:
        print(f"NOTE: {args.p1_summary} not found; skipping p1 comparison.")

    result = dict(
        **metrics,
        p1_regression_check=p1_check,
        p2_to_p1_reduction_check=p2_check,
        p1_comparison=p1_comparison,
        gate_angle_conventions=dict(
            RZ="exp(-i theta/2 Z), theta = 2*gamma_l*h_r",
            RZZ="exp(-i theta/2 Z(x)Z), theta = 2*gamma_l*J_rs",
            RX="exp(-i theta/2 X), theta = 2*beta_l",
        ),
        source_files=dict(
            ising_coefficients_npz=str(instance["coeff_path"].relative_to(_ROOT)),
            exact_state_space_npz=str(instance["state_space_path"].relative_to(_ROOT)),
            exact_summary_json=str(instance["exact_summary_path"].relative_to(_ROOT)),
        ),
        tolerances=dict(energy_tol=args.energy_tol, prob_tol=args.prob_tol,
                       regression_tol=args.regression_tol, reduction_tol=args.reduction_tol),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_time_s=round(time.perf_counter() - t0, 3),
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.results_dir / "qaoa_smoke_p2.json"
    result_path.write_text(json.dumps(smoke._json_safe(result), indent=2))

    probs_path = None
    if not args.no_probabilities_npz:
        probs_path = args.results_dir / "qaoa_smoke_p2_probabilities.npz"
        np.savez_compressed(probs_path, state_index=instance["state_index"], probabilities=probs)

    # ---- concise terminal summary, no per-state dump ----
    mp = metrics["most_probable_state"]
    bs = metrics["best_supported_state"]
    print(f"\np=2  n_qubits={R}  evaluations={metrics['n_optimizer_evaluations']}  "
         f"optimizer_success={metrics['optimizer_status']['success']}")
    print(f"gamma_1: init={args.gamma1:.4f} -> opt={metrics['optimized_gamma_1']:.4f}   "
         f"gamma_2: init={args.gamma2:.4f} -> opt={metrics['optimized_gamma_2']:.4f}")
    print(f"beta_1:  init={args.beta1:.4f} -> opt={metrics['optimized_beta_1']:.4f}   "
         f"beta_2:  init={args.beta2:.4f} -> opt={metrics['optimized_beta_2']:.4f}")
    print(f"initial_energy={metrics['initial_expected_energy']:.6f}  "
         f"final_energy={metrics['final_expected_energy']:.6f}  "
         f"improvement={metrics['improvement']:+.6f}")
    print(f"E_exact={metrics['exact_optimum_energy']:.6f}  gap={metrics['expectation_gap']:+.6f}  "
         f"(table/spin cross-check |diff|="
         f"{metrics['final_checks']['expectation_agreement_error']:.3e})")
    print(f"most probable: {mp['bitstring']}  p={mp['probability']:.4e}  "
         f"E={mp['energy']:.6f}  card={mp['cardinality']}")
    if bs:
        print(f"best supported (p>{args.prob_threshold:.0e}): {bs['bitstring']}  "
             f"p={bs['probability']:.4e}  gap={bs['gap_to_exact']:+.6f}  card={bs['cardinality']}")
    print(f"P_opt={metrics['P_opt']:.4e}  P_top10={metrics['P_top10']:.4e}  "
         f"P_lowest_1pct={metrics['P_lowest_1pct']:.4e}")
    if p1_comparison:
        print(f"vs best p=1 (E={p1_comparison['best_p1_final_expected_energy']:.6f}, "
             f"P_opt={p1_comparison['best_p1_P_opt']:.4e}): "
             f"lower_energy={p1_comparison['p2_lower_energy_than_best_p1']}  "
             f"higher_P_opt={p1_comparison['p2_higher_P_opt_than_best_p1']}  "
             f"(diagnostic only, single p=2 init)")
    print(f"wrote: {result_path.relative_to(_ROOT)}")
    if probs_path:
        print(f"wrote: {probs_path.relative_to(_ROOT)}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Minimal p=2 QAOA smoke test (ideal statevector simulation): validates "
                    "the depth-p generalization (p=1 regression + p=2->p=1 reduction) then "
                    "runs one deterministic-initialization COBYLA optimization. No quantum "
                    "hardware, no quantum advantage claim.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, dest="results_dir",
                   help="Directory containing ising_coefficients.npz, exact_state_space.npz, "
                        "exact_summary.json, and where qaoa_smoke_p2.json is written.")
    p.add_argument("--p1-summary", type=Path, default=DEFAULT_P1_SUMMARY, dest="p1_summary",
                   help="Path to qaoa_p1_restarts_summary.json, for the descriptive p=1 "
                        "comparison. Skipped with a note if not found.")
    p.add_argument("--expected-R", type=int, default=16, dest="expected_R",
                   help="Abort if the loaded Hamiltonian's qubit count does not match this.")
    p.add_argument("--maxiter", type=int, default=100,
                   help="Max COBYLA function evaluations.")
    p.add_argument("--gamma1", type=float, default=0.1, help="Initial value of gamma_1.")
    p.add_argument("--gamma2", type=float, default=0.1, help="Initial value of gamma_2.")
    p.add_argument("--beta1", type=float, default=0.2, help="Initial value of beta_1.")
    p.add_argument("--beta2", type=float, default=0.2, help="Initial value of beta_2.")
    p.add_argument("--prob-threshold", type=float, default=1e-4, dest="prob_threshold",
                   help="Minimum probability for a state to count as 'supported'.")
    p.add_argument("--energy-tol", type=float, default=1e-6, dest="energy_tol",
                   help="Tolerance for the table-vs-spin expectation agreement check.")
    p.add_argument("--prob-tol", type=float, default=1e-8, dest="prob_tol",
                   help="Tolerance for the probabilities-sum-to-one sanity check.")
    p.add_argument("--regression-tol", type=float, default=1e-9, dest="regression_tol",
                   help="Tolerance for the mandatory p=1 regression check.")
    p.add_argument("--reduction-tol", type=float, default=1e-9, dest="reduction_tol",
                   help="Tolerance for the mandatory p=2->p=1 reduction check.")
    p.add_argument("--no-probabilities-npz", action="store_true", dest="no_probabilities_npz",
                   help="Skip saving the full 65536-entry probability vector.")
    return p.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
