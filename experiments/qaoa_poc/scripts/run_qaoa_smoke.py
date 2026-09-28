#!/usr/bin/env python3
"""
Minimal depth-p=1 QAOA smoke test on the validated Ising Hamiltonian.

This is a plumbing test, not a real QAOA experiment: one deterministic
initialization, a handful of COBYLA iterations, p=1 only. It does NOT rebuild
or retrain WiSARD, does NOT reconstruct the QUBO, and does NOT change the
Hamiltonian. It loads the already-validated coefficients from
experiments/qaoa_poc/results/ising_coefficients.npz and the exact ground
truth from exact_summary.json / exact_state_space.npz.

This is an IDEAL STATEVECTOR SIMULATION (qiskit.quantum_info.Statevector), not
execution on quantum hardware, and no quantum advantage is claimed or implied.

Dependencies actually used: qiskit (base, for QuantumCircuit + Statevector),
numpy, scipy.optimize, tqdm. qiskit-aer, qiskit-algorithms and
qiskit-optimization are NOT installed in this environment and are not
required by this script.

--------------------------------------------------------------------------
Gate-angle conventions (verified against this qiskit installation, not assumed)
--------------------------------------------------------------------------
    RZ(theta)  = exp(-i theta/2 * Z)
    RZZ(theta) = exp(-i theta/2 * Z⊗Z)
    RX(theta)  = exp(-i theta/2 * X)

Cost unitary U_C(gamma) = exp(-i gamma * H_C), H_C = sum_r h_r Z_r + sum_{r<s} J_rs Z_r Z_s:
    per-qubit term  exp(-i gamma h_r Z_r)      ->  RZ(2 * gamma * h_r)      on qubit r
    per-pair term   exp(-i gamma J_rs Z_r Z_s) ->  RZZ(2 * gamma * J_rs)    on qubits (r, s)

Mixer unitary U_M(beta) = exp(-i beta * sum_r X_r):
    per-qubit term  exp(-i beta X_r)            ->  RX(2 * beta)            on qubit r

The constant offset is not implemented as a gate (global phase only); it is
added back in whenever a physical/QUBO energy is reported.

--------------------------------------------------------------------------
Bit order (uses the already-validated convention, not re-derived here)
--------------------------------------------------------------------------
qiskit qubit index == QUBO/RAM variable index r (identity mapping, no
permutation) -- established and verified in validate_ising_mapping.py.
Qiskit's *displayed strings* (Pauli labels, probabilities_dict() keys) list
qubit R-1 leftmost and qubit 0 rightmost, the reverse of this pipeline's
internal bitstring convention (r=0 leftmost). All reversal logic lives in
exactly two functions: qubo_bits_to_qiskit_string() and
qiskit_string_to_qubo_bits().

Statevector.probabilities() (the plain float array, not the dict) is,
however, already indexed by the SAME integer convention used everywhere else
in this pipeline (state_index with bit r = (state_index >> r) & 1) -- verified
empirically below and cross-checked at runtime. This lets <E_QUBO> be computed
as a direct dot product against the validated exact_state_space.npz energy
table, with no string handling in the hot path.

Usage
-----
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_smoke.py
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_smoke.py --maxiter 25 --gamma0 0.1 --beta0 0.2
    .venv/bin/python experiments/qaoa_poc/scripts/run_qaoa_smoke.py --help
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is a project dependency
    tqdm = None

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = _ROOT / "experiments" / "qaoa_poc" / "results"
EXACT_OPTIMUM_BITSTRING = "1101011010110011"  # internal convention, r=0 leftmost
EXACT_OPTIMUM_ENERGY = -144.025076


# --------------------------------------------------------------------------
# JSON-safe recursive conversion (numpy scalars/arrays, Path, nested containers)
# --------------------------------------------------------------------------
def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):  # covers np.bool_, np.integer, np.floating, ...
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


# --------------------------------------------------------------------------
# Bit-order helpers (the ONLY place string reversal logic lives)
# --------------------------------------------------------------------------
def bitstring_of(bits_row) -> str:
    """Internal pipeline convention: r=0 leftmost, r=R-1 rightmost."""
    return "".join(str(int(b)) for b in bits_row)


def qubo_bits_to_qiskit_string(bits_row) -> str:
    """Internal r-indexed bits -> Qiskit-displayed string (qubit R-1 leftmost)."""
    return bitstring_of(bits_row)[::-1]


def qiskit_string_to_qubo_bits(s: str) -> np.ndarray:
    """Qiskit-displayed string (qubit R-1 leftmost) -> internal r-indexed bits array."""
    return np.array([int(c) for c in s[::-1]], dtype=np.uint8)


def qubo_bitstring_to_bits(s: str) -> np.ndarray:
    """Parse an internal-convention bitstring (r=0 leftmost) into a bits array."""
    return np.array([int(c) for c in s], dtype=np.uint8)


def state_index_of_bits(bits_row) -> int:
    """Internal r-indexed bits -> integer state_index (bit r = (idx>>r)&1)."""
    return int(sum(int(b) << r for r, b in enumerate(bits_row)))


def enumerate_bits(R: int):
    n_states = 1 << R
    state_index = np.arange(n_states, dtype=np.uint32)
    shifts = np.arange(R, dtype=np.uint32)
    bits = ((state_index[:, None] >> shifts) & 1).astype(np.uint8)
    return state_index, bits


# --------------------------------------------------------------------------
# QAOA circuit, general depth p (p=1 kept as an exact-behavior thin wrapper)
# --------------------------------------------------------------------------
def build_qaoa_circuit(R: int, h: np.ndarray, Jut: np.ndarray, gammas, betas) -> QuantumCircuit:
    """General depth-p QAOA circuit.

    gammas = [gamma_1, ..., gamma_p], betas = [beta_1, ..., beta_p] (equal length, p).

    State preparation: |+>^R. Then for layer l = 1..p, IN ORDER: U_C(gamma_l)
    followed by U_M(beta_l). Circuit gates are appended in that same order
    (qiskit circuit composition order == operator application order, i.e. a
    gate appended later acts AFTER the gates already in the circuit, exactly
    matching state evolution left-to-right through the layers). For p=2 this
    produces the state
        U_M(beta_2) U_C(gamma_2) U_M(beta_1) U_C(gamma_1) |+>^R
    i.e. layer 1's cost+mixer act first, then layer 2's.
    """
    gammas = list(gammas)
    betas = list(betas)
    if len(gammas) != len(betas):
        raise ValueError(f"gammas and betas must have equal length (p), got "
                         f"{len(gammas)} and {len(betas)}")
    qc = QuantumCircuit(R)
    qc.h(range(R))
    for gamma, beta in zip(gammas, betas):
        for r in range(R):
            qc.rz(2.0 * gamma * float(h[r]), r)
        for r in range(R):
            for s in range(r + 1, R):
                j = float(Jut[r, s])
                if j != 0.0:
                    qc.rzz(2.0 * gamma * j, r, s)
        qc.rx(2.0 * beta, range(R))
    return qc


def build_qaoa_p1_circuit(R: int, h: np.ndarray, Jut: np.ndarray,
                          gamma: float, beta: float) -> QuantumCircuit:
    """p=1 special case of build_qaoa_circuit; same gate sequence as before the
    depth-p generalization (verified by the p=1 regression check)."""
    return build_qaoa_circuit(R, h, Jut, [gamma], [beta])


def evaluate_params_multi(R: int, h: np.ndarray, Jut: np.ndarray, constant: float,
                          energy_table: np.ndarray, z: np.ndarray, gammas, betas):
    """Depth-p version of evaluate_params. Returns (probs, exp_qubo_from_table,
    exp_ising_from_spins), identical semantics to evaluate_params but for a
    length-p (gammas, betas) pair."""
    qc = build_qaoa_circuit(R, h, Jut, gammas, betas)
    probs = Statevector(qc).probabilities()  # aligned with state_index, verified at runtime

    exp_qubo_table = float(np.dot(probs, energy_table))  # includes constant automatically

    exp_z = probs @ z                       # (R,)  <Z_r>
    zw = z * probs[:, None]
    exp_zz = z.T @ zw                       # (R,R) <Z_r Z_s>
    exp_ising_spin = (constant + float(exp_z @ h)
                     + float(np.sum(np.triu(exp_zz, k=1) * Jut)))

    return probs, exp_qubo_table, exp_ising_spin


def evaluate_params(R: int, h: np.ndarray, Jut: np.ndarray, constant: float,
                    energy_table: np.ndarray, z: np.ndarray,
                    gamma: float, beta: float):
    """p=1 special case of evaluate_params_multi; same semantics as before the
    depth-p generalization (verified by the p=1 regression check)."""
    return evaluate_params_multi(R, h, Jut, constant, energy_table, z, [gamma], [beta])


# --------------------------------------------------------------------------
# Circuit-construction sanity check (a few parameter values, not a full run)
# --------------------------------------------------------------------------
def circuit_sanity_check(R, h, Jut, constant, energy_table, z, tol: float) -> dict:
    rows = []

    # (0,0): gamma=0 -> U_C = identity, state is exactly |+>^R -> uniform distribution.
    probs0, exp_table0, exp_spin0 = evaluate_params(R, h, Jut, constant, energy_table, z, 0.0, 0.0)
    uniform_err = float(np.max(np.abs(probs0 - 1.0 / len(probs0))))
    mean_energy = float(energy_table.mean())
    analytic_err = abs(exp_table0 - mean_energy)
    rows.append(dict(gamma=0.0, beta=0.0, check="uniform superposition (analytic)",
                     max_prob_deviation_from_uniform=uniform_err,
                     exp_qubo_table=exp_table0, mean_energy_analytic=mean_energy,
                     abs_error_vs_analytic=analytic_err,
                     table_vs_spin_abs_error=abs(exp_table0 - exp_spin0)))

    for gamma, beta in ((0.05, 0.0), (0.1, 0.15)):
        probs_i, exp_table_i, exp_spin_i = evaluate_params(
            R, h, Jut, constant, energy_table, z, gamma, beta)
        rows.append(dict(gamma=gamma, beta=beta, check="table-vs-spin expectation agreement",
                         max_prob_deviation_from_uniform=None,
                         exp_qubo_table=exp_table_i, mean_energy_analytic=None,
                         abs_error_vs_analytic=None,
                         table_vs_spin_abs_error=abs(exp_table_i - exp_spin_i)))

    max_err = max(
        uniform_err,
        analytic_err,
        *(r["table_vs_spin_abs_error"] for r in rows),
    )
    if max_err > tol:
        raise SystemExit(
            f"FATAL: circuit-construction sanity check failed, max error {max_err:.3e} "
            f"exceeds tolerance {tol:.1e}. Inspect RZ/RZZ/RX angle factors before proceeding.")
    return dict(rows=rows, max_error=max_err, tolerance=tol, passed=True)


# --------------------------------------------------------------------------
# Pre-optimization landscape probe (distinct from circuit_sanity_check above:
# that one checks gate-angle correctness: this one checks that the objective
# actually depends on (gamma, beta) before COBYLA is ever invoked)
# --------------------------------------------------------------------------
def landscape_probe(R, h, Jut, constant, energy_table, z, gamma0: float, beta0: float,
                    agreement_tol: float, flatness_tol: float) -> dict:
    points = [(0.0, 0.0), (gamma0, beta0), (0.2, 0.3), (0.4, 0.2)]
    rows = []
    print("pre-optimization probes:")
    for gamma, beta in points:
        _, e_table, e_spin = evaluate_params(R, h, Jut, constant, energy_table, z, gamma, beta)
        agree_err = abs(e_table - e_spin)
        rows.append(dict(gamma=gamma, beta=beta, expected_energy=e_table,
                         table_vs_spin_abs_error=agree_err))
        print(f"  gamma={gamma:.3f} beta={beta:.3f}  E={e_table:.6f}  "
             f"(table/spin |diff|={agree_err:.3e})")

    max_agree_err = max(r["table_vs_spin_abs_error"] for r in rows)
    if max_agree_err > agreement_tol:
        raise SystemExit(
            f"FATAL: table-vs-spin expectation disagreement at a probe point exceeds "
            f"tolerance {agreement_tol:.1e} (max {max_agree_err:.3e}). Aborting before "
            f"invoking the optimizer.")

    e00 = rows[0]["expected_energy"]
    nonflat = any(abs(r["expected_energy"] - e00) > flatness_tol for r in rows[1:])
    print(f"energy_landscape_nonflat = {nonflat}")
    if not nonflat:
        raise SystemExit(
            f"FATAL: all nontrivial probes match E(0,0)={e00:.6f} within tolerance "
            f"{flatness_tol:.1e}. This indicates a circuit/objective bug (e.g. gamma "
            f"pinned at 0, where the mixer alone cannot move the state away from the "
            f"uniform superposition), not a valid optimization landscape. Aborting "
            f"before invoking the optimizer.")
    return dict(probes=rows, energy_landscape_nonflat=nonflat,
               flatness_tolerance=flatness_tol, agreement_tolerance=agreement_tol)


# --------------------------------------------------------------------------
# Instance loading (shared by the smoke runner and the multi-restart runner)
# --------------------------------------------------------------------------
def load_instance(results_dir: Path, expected_R: int, energy_tol: float) -> dict:
    """Load + validate the Ising instance once. Raises SystemExit on any failure."""
    coeff_path = results_dir / "ising_coefficients.npz"
    state_space_path = results_dir / "exact_state_space.npz"
    exact_summary_path = results_dir / "exact_summary.json"
    for p in (coeff_path, state_space_path, exact_summary_path):
        if not p.exists():
            raise SystemExit(f"FATAL: expected input not found: {p}. Run build_instance.py, "
                             f"exact_enumerate.py, and validate_ising_mapping.py first.")

    coeffs = np.load(coeff_path)
    constant = float(coeffs["constant"])
    h = coeffs["h"].astype(np.float64)
    Jut = coeffs["Jut"].astype(np.float64)
    R = h.shape[0]
    if R != expected_R:
        raise SystemExit(f"FATAL: loaded Hamiltonian has R={R}, expected {expected_R}.")

    space = np.load(state_space_path)
    energy_table = space["energy"].astype(np.float64)
    cardinality_table = space["cardinality"]
    rank_table = space["rank"]
    if energy_table.shape[0] != (1 << R):
        raise SystemExit("FATAL: exact_state_space.npz state count does not match R.")

    exact_summary = json.loads(exact_summary_path.read_text())
    E_exact_ref = float(exact_summary["E_exact"])
    sa_bitstring_ref = exact_summary["sa"]["bitstring"]
    threshold_1pct = float(exact_summary["lowest_energy_window"]["energy_threshold"])
    n_states_1pct = int(exact_summary["lowest_energy_window"]["n_states_at_or_below_threshold"])

    state_index, bits = enumerate_bits(R)
    z = 1.0 - 2.0 * bits.astype(np.float64)

    # ---- runtime verification that Statevector.probabilities() indexing matches
    # our state_index convention (this is load-bearing for the dot-product approach) ----
    probe = QuantumCircuit(R)
    probe.x(3)
    probe_probs = Statevector(probe).probabilities()
    expected_idx = 1 << 3  # bit 3 set, our convention
    if not (probe_probs[expected_idx] > 0.999 and np.argmax(probe_probs) == expected_idx):
        raise SystemExit(
            "FATAL: Statevector.probabilities() indexing does not match this pipeline's "
            "state_index convention. Aborting before any optimization.")

    # ---- pre-flight data sanity checks (independent of gamma/beta) ----
    exact_idx = int(np.argmin(energy_table))
    exact_bits = bits[exact_idx]
    exact_bitstring_found = bitstring_of(exact_bits)
    checks = dict(
        exact_bitstring_matches_expected=(exact_bitstring_found == EXACT_OPTIMUM_BITSTRING),
        exact_bitstring_matches_sa_reference=(exact_bitstring_found == sa_bitstring_ref),
        exact_energy_matches_expected=(abs(energy_table[exact_idx] - EXACT_OPTIMUM_ENERGY)
                                       <= energy_tol * 1e6),  # rounded reference, loose
        exact_energy_matches_summary=(abs(energy_table[exact_idx] - E_exact_ref) <= energy_tol),
        exact_cardinality_is_10=(int(cardinality_table[exact_idx]) == 10),
    )
    if not all(checks.values()):
        raise SystemExit(f"FATAL: pre-flight data sanity checks failed: {checks}")

    # ---- circuit-construction sanity check (a few parameter values) ----
    sanity = circuit_sanity_check(R, h, Jut, constant, energy_table, z, tol=energy_tol)

    return dict(
        R=R, h=h, Jut=Jut, constant=constant,
        energy_table=energy_table, cardinality_table=cardinality_table, rank_table=rank_table,
        state_index=state_index, bits=bits, z=z,
        E_exact_ref=E_exact_ref, sa_bitstring_ref=sa_bitstring_ref,
        threshold_1pct=threshold_1pct, n_states_1pct=n_states_1pct, exact_idx=exact_idx,
        preflight_checks=checks, circuit_sanity_check=sanity,
        coeff_path=coeff_path, state_space_path=state_space_path,
        exact_summary_path=exact_summary_path,
    )


# --------------------------------------------------------------------------
# Distribution metrics from a probability vector. Depth-independent: any
# caller (p=1 restarts, p=2 smoke, future p>2) computes these the same way
# from (instance, probs), so this logic is never duplicated per depth.
# --------------------------------------------------------------------------
def compute_distribution_metrics(instance: dict, probs: np.ndarray, prob_threshold: float) -> dict:
    bits = instance["bits"]
    energy_table = instance["energy_table"]
    cardinality_table = instance["cardinality_table"]
    rank_table = instance["rank_table"]
    E_exact_ref = instance["E_exact_ref"]
    threshold_1pct = instance["threshold_1pct"]
    exact_idx = instance["exact_idx"]

    argmax_idx = int(np.argmax(probs))
    most_probable = dict(
        state_index=argmax_idx, bitstring=bitstring_of(bits[argmax_idx]),
        probability=float(probs[argmax_idx]), energy=float(energy_table[argmax_idx]),
        cardinality=int(cardinality_table[argmax_idx]),
    )

    support_mask = probs > prob_threshold
    if support_mask.any():
        candidate_idx = np.nonzero(support_mask)[0]
        best_supported_idx = int(candidate_idx[np.argmin(energy_table[candidate_idx])])
        best_supported = dict(
            state_index=best_supported_idx, bitstring=bitstring_of(bits[best_supported_idx]),
            probability=float(probs[best_supported_idx]),
            energy=float(energy_table[best_supported_idx]),
            gap_to_exact=float(energy_table[best_supported_idx] - E_exact_ref),
            cardinality=int(cardinality_table[best_supported_idx]),
        )
    else:
        best_supported = None

    return dict(
        most_probable_state=most_probable,
        best_supported_state=best_supported,
        prob_threshold_for_best_supported=prob_threshold,
        P_opt=float(probs[exact_idx]),
        P_cardinality_9=float(probs[cardinality_table == 9].sum()),
        P_cardinality_10=float(probs[cardinality_table == 10].sum()),
        P_top10=float(probs[rank_table <= 10].sum()),
        P_lowest_1pct=float(probs[energy_table <= threshold_1pct].sum()),
        lowest_1pct_energy_threshold=threshold_1pct,
    )


# --------------------------------------------------------------------------
# One p=1 restart: landscape probe + COBYLA optimization + metrics.
# Returns (metrics: dict-of-JSON-safe-values, probs: ndarray[2**R]).
# The probability vector is kept OUT of the metrics dict on purpose, so callers
# never accidentally serialize a 65536-entry array into a per-restart JSON.
# --------------------------------------------------------------------------
def run_single_restart(instance: dict, gamma0: float, beta0: float, maxiter: int,
                       prob_threshold: float, energy_tol: float, landscape_tol: float,
                       prob_tol: float, pbar_desc: str = "QAOA p=1 optimization",
                       show_pbar: bool = True, pbar_leave: bool = True):
    t0 = time.perf_counter()
    R, h, Jut, constant = instance["R"], instance["h"], instance["Jut"], instance["constant"]
    energy_table = instance["energy_table"]
    z = instance["z"]
    E_exact_ref = instance["E_exact_ref"]

    # ---- pre-optimization landscape probe: confirm the objective genuinely
    # depends on (gamma, beta) BEFORE invoking the optimizer at all ----
    landscape = landscape_probe(R, h, Jut, constant, energy_table, z, gamma0, beta0,
                                agreement_tol=energy_tol, flatness_tol=landscape_tol)
    initial_energy = landscape["probes"][1]["expected_energy"]  # E at (gamma0, beta0)

    # ---- classical optimization: p=1, one deterministic init, few iterations ----
    n_eval = {"n": 0}
    best = {"energy": None}
    pbar = (tqdm(total=maxiter, desc=pbar_desc, unit="eval", leave=pbar_leave)
           if (tqdm and show_pbar) else None)

    def objective(params):
        gamma, beta = params
        _, exp_qubo, _ = evaluate_params(R, h, Jut, constant, energy_table, z, gamma, beta)
        n_eval["n"] += 1
        if best["energy"] is None or exp_qubo < best["energy"]:
            best["energy"] = exp_qubo
        if pbar is not None:
            pbar.set_postfix(energy=f"{exp_qubo:.4f}", best=f"{best['energy']:.4f}")
            pbar.update(1)
        return exp_qubo

    x0 = [gamma0, beta0]
    res = minimize(objective, x0=x0, method="COBYLA", options={"maxiter": maxiter})
    if pbar is not None:
        pbar.close()

    gamma_opt, beta_opt = float(res.x[0]), float(res.x[1])
    probs, exp_qubo_final, exp_ising_final = evaluate_params(
        R, h, Jut, constant, energy_table, z, gamma_opt, beta_opt)
    improvement = initial_energy - exp_qubo_final

    # ---- final sanity checks before accepting the run: a genuine numerical
    # inconsistency aborts (these are correctness guards, not performance
    # judgments); COBYLA non-convergence ("success": False) is NOT one of
    # these and is recorded as ordinary data, never discarded ----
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

    # ---- result metrics (shared with any other-depth caller via instance dict) ----
    dist_metrics = compute_distribution_metrics(instance, probs, prob_threshold)

    metrics = dict(
        p=1, n_qubits=R,
        simulation="ideal statevector (qiskit.quantum_info.Statevector); not quantum hardware",
        initial_gamma=gamma0, initial_beta=beta0,
        optimized_gamma=gamma_opt, optimized_beta=beta_opt,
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
        landscape_probe=landscape,
        **dist_metrics,
        final_checks=dict(prob_sum_error=prob_sum_err,
                          expectation_agreement_error=expectation_agreement_err, **final_checks),
        wall_time_s=round(time.perf_counter() - t0, 3),
    )
    return metrics, probs


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    instance = load_instance(args.results_dir, args.expected_R, args.energy_tol)
    R = instance["R"]

    metrics, probs = run_single_restart(
        instance, args.gamma0, args.beta0, args.maxiter,
        args.prob_threshold, args.energy_tol, args.landscape_tol, args.prob_tol,
        pbar_desc="QAOA p=1 optimization", show_pbar=True, pbar_leave=True)

    result = dict(
        **metrics,
        preflight_checks=instance["preflight_checks"],
        circuit_sanity_check=instance["circuit_sanity_check"],
        gate_angle_conventions=dict(
            RZ="exp(-i theta/2 Z), theta = 2*gamma*h_r",
            RZZ="exp(-i theta/2 Z(x)Z), theta = 2*gamma*J_rs",
            RX="exp(-i theta/2 X), theta = 2*beta",
        ),
        bit_order_note=(
            "qiskit qubit index == QUBO/RAM variable r; Statevector.probabilities() array "
            "is indexed by state_index with bit r = (state_index>>r)&1, verified at runtime "
            "against exact_state_space.npz's own indexing; qubo_bits_to_qiskit_string()/"
            "qiskit_string_to_qubo_bits() handle the separate, reversed DISPLAY-STRING "
            "convention wherever a human-readable Qiskit string is needed."
        ),
        source_files=dict(
            ising_coefficients_npz=str(instance["coeff_path"].relative_to(_ROOT)),
            exact_state_space_npz=str(instance["state_space_path"].relative_to(_ROOT)),
            exact_summary_json=str(instance["exact_summary_path"].relative_to(_ROOT)),
        ),
        tolerances=dict(energy_tol=args.energy_tol, prob_tol=args.prob_tol,
                       landscape_tol=args.landscape_tol),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_time_s=round(time.perf_counter() - t0, 3),  # overrides metrics' own (instance load + restart)
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.results_dir / "qaoa_smoke_p1.json"
    result_path.write_text(json.dumps(_json_safe(result), indent=2))

    probs_path = None
    if not args.no_probabilities_npz:
        probs_path = args.results_dir / "qaoa_smoke_p1_probabilities.npz"
        np.savez_compressed(probs_path, state_index=instance["state_index"], probabilities=probs)

    # ---- concise terminal summary, no per-state dump ----
    mp = metrics["most_probable_state"]
    bs = metrics["best_supported_state"]
    print(f"p=1  n_qubits={R}  evaluations={metrics['n_optimizer_evaluations']}  "
         f"optimizer_success={metrics['optimizer_status']['success']}")
    print(f"gamma: init={args.gamma0:.4f} -> opt={metrics['optimized_gamma']:.4f}   "
         f"beta: init={args.beta0:.4f} -> opt={metrics['optimized_beta']:.4f}")
    print(f"initial_energy(gamma0,beta0)={metrics['initial_expected_energy']:.6f}  "
         f"final_energy={metrics['final_expected_energy']:.6f}  "
         f"improvement={metrics['improvement']:+.6f}")
    print(f"<E_QUBO>={metrics['final_expected_energy']:.6f}  "
         f"E_exact={metrics['exact_optimum_energy']:.6f}  "
         f"gap={metrics['expectation_gap']:+.6f}  (table/spin cross-check |diff|="
         f"{metrics['final_checks']['expectation_agreement_error']:.3e})")
    print(f"most probable: {mp['bitstring']}  p={mp['probability']:.4e}  "
         f"E={mp['energy']:.6f}  card={mp['cardinality']}")
    if bs:
        print(f"best supported (p>{args.prob_threshold:.0e}): {bs['bitstring']}  "
             f"p={bs['probability']:.4e}  gap={bs['gap_to_exact']:+.6f}  card={bs['cardinality']}")
    else:
        print(f"best supported (p>{args.prob_threshold:.0e}): none")
    print(f"P_opt={metrics['P_opt']:.4e}  P_card9={metrics['P_cardinality_9']:.4e}  "
         f"P_card10={metrics['P_cardinality_10']:.4e}  P_top10={metrics['P_top10']:.4e}  "
         f"P_lowest_1pct={metrics['P_lowest_1pct']:.4e}")
    print(f"wrote: {result_path.relative_to(_ROOT)}")
    if probs_path:
        print(f"wrote: {probs_path.relative_to(_ROOT)}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Minimal p=1 QAOA smoke test (ideal statevector simulation) on the "
                    "validated Ising Hamiltonian. Plumbing test only: one deterministic "
                    "initialization, a handful of COBYLA iterations. No quantum hardware, "
                    "no quantum advantage claim.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, dest="results_dir",
                   help="Directory containing ising_coefficients.npz, exact_state_space.npz, "
                        "exact_summary.json, and where qaoa_smoke_p1.json is written.")
    p.add_argument("--expected-R", type=int, default=16, dest="expected_R",
                   help="Abort if the loaded Hamiltonian's qubit count does not match this.")
    p.add_argument("--maxiter", type=int, default=25,
                   help="Max COBYLA function evaluations (p=1 smoke test only).")
    p.add_argument("--gamma0", type=float, default=0.1,
                   help="Fixed deterministic initial gamma. Must be nonzero: at gamma=0 the "
                        "cost unitary is the identity, so the mixer alone cannot move the "
                        "state away from the uniform superposition for ANY beta (|+> is a "
                        "+1 eigenstate of X), which flat-lines the landscape probe below.")
    p.add_argument("--beta0", type=float, default=0.2,
                   help="Fixed deterministic initial beta, deliberately different from "
                        "gamma0 to avoid a coincidental symmetric starting point.")
    p.add_argument("--prob-threshold", type=float, default=1e-4, dest="prob_threshold",
                   help="Minimum probability for a state to count as 'supported' when "
                        "searching for the best-energy supported state.")
    p.add_argument("--energy-tol", type=float, default=1e-6, dest="energy_tol",
                   help="Tolerance for energy-based sanity checks (circuit construction, "
                        "table-vs-spin expectation agreement).")
    p.add_argument("--landscape-tol", type=float, default=1e-8, dest="landscape_tol",
                   help="Tolerance for the pre-optimization flatness check: if every "
                        "nontrivial probe matches E(0,0) within this, abort before "
                        "invoking the optimizer.")
    p.add_argument("--prob-tol", type=float, default=1e-8, dest="prob_tol",
                   help="Tolerance for the probabilities-sum-to-one sanity check.")
    p.add_argument("--no-probabilities-npz", action="store_true", dest="no_probabilities_npz",
                   help="Skip saving the full 65536-entry probability vector.")
    return p.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
