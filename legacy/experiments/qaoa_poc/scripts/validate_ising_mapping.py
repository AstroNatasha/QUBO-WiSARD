#!/usr/bin/env python3
"""
QUBO -> Ising (Pauli-Z) conversion and exhaustive equivalence validation for
the exported RAM-selection QUBO instance.

This script does NOT implement QAOA, does NOT rebuild or retrain WiSARD, and
does NOT reconstruct the problem from the dataset. It loads:
    experiments/qaoa_poc/data/<stem>_qubo.json        (the QUBO, Q)
    experiments/qaoa_poc/data/<stem>_metadata.json     (k, R, provenance)
    experiments/qaoa_poc/results/exact_summary.json    (validated E_exact, etc.)
    experiments/qaoa_poc/results/exact_state_space.npz (validated per-state energies)
and derives the Ising Hamiltonian from Q alone. It imports nothing from
src/qubo_wizard/ and nothing from the unrelated bit-to-RAM-assignment modules
src/qubo.py, src/qaoa.py, src/solve_classical.py.

--------------------------------------------------------------------------
Derivation of the binary <-> spin convention (not assumed, derived)
--------------------------------------------------------------------------
We choose the most direct identification between the QUBO variable and the
qubit: qubit index q == QUBO/RAM variable index r (no permutation), and the
computational basis bit b_r of qubit r is defined to equal the QUBO variable
x_r directly:  b_r := x_r.

Qiskit's convention is Z|0> = +1|0>, Z|1> = -1|1>. Under b_r = x_r:
    x_r = 0  ->  qubit r is |0>  ->  Z_r eigenvalue = +1
    x_r = 1  ->  qubit r is |1>  ->  Z_r eigenvalue = -1
so the Z_r eigenvalue z_r = 1 - 2*x_r, equivalently

    x_r = (1 - z_r) / 2                                            (*)

This is the convention used below; it is verified, not assumed, by the
endianness/basis-state tests in this script (see ENDIANNESS VALIDATION).

Substituting (*) into E(x) = sum_r Q[r,r] x_r + sum_{r<s} Q[r,s] x_r x_s
gives, after expanding x_r x_s = (1-z_r)(1-z_s)/4:

    constant = sum_r Q[r,r]/2 + sum_{r<s} Q[r,s]/4
    h_r      = -Q[r,r]/2 - (1/4) * sum_{s != r} Q[min(r,s),max(r,s)]
    J_{r,s}  = Q[r,s]/4                                    (r < s)

    H_C = constant + sum_r h_r Z_r + sum_{r<s} J_{r,s} Z_r Z_s

--------------------------------------------------------------------------
Qiskit qubit/bit-order convention (verified empirically in this script)
--------------------------------------------------------------------------
Qiskit lists the HIGHEST qubit index as the LEFTMOST character of a Pauli
label, a Statevector.from_label string, or a measurement bitstring, and
qubit 0 as the RIGHTMOST character. This pipeline's own internal
bitstring_of() helper (also used by exact_enumerate.py) lists RAM/QUBO
variable r=0 as the LEFTMOST character. The two are therefore CHARACTER
REVERSALS of one another for the same physical assignment. This script
proves that relationship numerically for all 16 single-variable-activated
basis states rather than asserting it in prose (see ENDIANNESS VALIDATION).

Usage
-----
    .venv/bin/python experiments/qaoa_poc/scripts/validate_ising_mapping.py
    .venv/bin/python experiments/qaoa_poc/scripts/validate_ising_mapping.py --help
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = _ROOT / "experiments" / "qaoa_poc" / "data"
DEFAULT_RESULTS_DIR = _ROOT / "experiments" / "qaoa_poc" / "results"
DEFAULT_STEM = "letter_gaussian_T20_a20_seed1_class0_kappa06"


# --------------------------------------------------------------------------
# Loading the exported QUBO (self-contained, same convention as build_instance.py
# and exact_enumerate.py; no reconstruction from the dataset)
# --------------------------------------------------------------------------
def load_qubo(qubo_path: Path):
    payload = json.loads(qubo_path.read_text())
    R = int(payload["n_vars"])

    diag = np.zeros(R, dtype=np.float64)
    for r_str, val in payload["diagonal"].items():
        diag[int(r_str)] = float(val)

    off_diag = payload["off_diagonal"]
    expected_pairs = R * (R - 1) // 2
    if len(off_diag) != expected_pairs:
        raise SystemExit(
            f"FATAL: expected {expected_pairs} off-diagonal pairs for R={R}, "
            f"found {len(off_diag)} in {qubo_path}.")

    Qut = np.zeros((R, R), dtype=np.float64)  # strictly upper-triangular, r<s only
    for r, s, val in off_diag:
        r, s = int(r), int(s)
        if not (r < s):
            raise SystemExit(f"FATAL: off-diagonal entry ({r},{s}) violates r<s in {qubo_path}.")
        Qut[r, s] = float(val)

    return R, diag, Qut


def enumerate_bits(R: int):
    n_states = 1 << R
    state_index = np.arange(n_states, dtype=np.uint32)
    shifts = np.arange(R, dtype=np.uint32)
    bits = ((state_index[:, None] >> shifts) & 1).astype(np.uint8)  # bit r = (idx>>r)&1
    return state_index, bits


def bitstring_of(bits_row: np.ndarray) -> str:
    """Internal convention: r=0 leftmost, r=R-1 rightmost."""
    return "".join(str(int(b)) for b in bits_row)


def qubo_energy_vectorized(diag: np.ndarray, Qut: np.ndarray, bits: np.ndarray) -> np.ndarray:
    bits_f = bits.astype(np.float64)
    return bits_f @ diag + np.sum((bits_f @ Qut) * bits_f, axis=1)


# --------------------------------------------------------------------------
# QUBO -> Ising conversion
# --------------------------------------------------------------------------
def qubo_to_ising(diag: np.ndarray, Qut: np.ndarray):
    """Returns (constant, h[R], Jut[R,R] strictly upper triangular)."""
    constant = float(diag.sum() / 2.0 + Qut.sum() / 4.0)
    h = -diag / 2.0 - (Qut.sum(axis=1) + Qut.sum(axis=0)) / 4.0
    Jut = Qut / 4.0
    return constant, h, Jut


def ising_energy_vectorized(constant: float, h: np.ndarray, Jut: np.ndarray,
                            bits: np.ndarray) -> np.ndarray:
    z = 1.0 - 2.0 * bits.astype(np.float64)  # x=0 -> z=+1, x=1 -> z=-1
    return constant + z @ h + np.sum((z @ Jut) * z, axis=1)


# --------------------------------------------------------------------------
# Qiskit Pauli-label helpers (leftmost char = qubit R-1, rightmost = qubit 0)
# --------------------------------------------------------------------------
def pauli_label(n: int, z_positions) -> str:
    chars = ["I"] * n
    for q in z_positions:
        chars[n - 1 - q] = "Z"
    return "".join(chars)


def basis_label(n: int, one_positions) -> str:
    chars = ["0"] * n
    for q in one_positions:
        chars[n - 1 - q] = "1"
    return "".join(chars)


def build_sparse_pauli_terms(R: int, constant: float, h: np.ndarray, Jut: np.ndarray):
    terms = [(pauli_label(R, []), float(constant))]
    for r in range(R):
        terms.append((pauli_label(R, [r]), float(h[r])))
    for r in range(R):
        for s in range(r + 1, R):
            terms.append((pauli_label(R, [r, s]), float(Jut[r, s])))
    return terms


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    qubo_path = args.data_dir / f"{args.instance_stem}_qubo.json"
    exact_summary_path = args.results_dir / "exact_summary.json"
    exact_state_space_path = args.results_dir / "exact_state_space.npz"
    for p in (qubo_path, exact_summary_path, exact_state_space_path):
        if not p.exists():
            raise SystemExit(f"FATAL: expected input not found: {p}. Run build_instance.py "
                             f"and exact_enumerate.py first.")

    R, diag, Qut = load_qubo(qubo_path)
    if R != args.expected_R:
        raise SystemExit(f"FATAL: exported instance has R={R}, expected {args.expected_R}.")

    exact_summary = json.loads(exact_summary_path.read_text())
    state_space = np.load(exact_state_space_path)
    qubo_ground_truth_energy = state_space["energy"].astype(np.float64)
    global_optimum_mask_ref = state_space["global_optimum_mask"].astype(bool)
    if qubo_ground_truth_energy.shape[0] != (1 << R):
        raise SystemExit("FATAL: exact_state_space.npz state count does not match R.")

    degeneracy_tol = (args.degeneracy_tol if args.degeneracy_tol is not None
                      else float(exact_summary["degeneracy_tolerance"]))

    # ---- enumerate bits once, self-contained (no dataset access) ----
    state_index, bits = enumerate_bits(R)
    n_states = 1 << R

    # ---- guard: the Q we just loaded must reproduce the previously validated
    # QUBO energies bit-for-bit (catches accidental drift of qubo.json) ----
    qubo_energy_recomputed = qubo_energy_vectorized(diag, Qut, bits)
    drift = float(np.max(np.abs(qubo_energy_recomputed - qubo_ground_truth_energy)))
    if drift > args.energy_tol:
        raise SystemExit(
            f"FATAL: recomputed QUBO energy disagrees with the previously validated "
            f"exact_state_space.npz by {drift:.3e} (tolerance {args.energy_tol:.1e}). "
            f"The QUBO artifact may have changed since exact_enumerate.py was run. "
            f"Aborting before any Ising conversion.")

    # ---- QUBO -> Ising ----
    constant, h, Jut = qubo_to_ising(diag, Qut)
    ising_energy = ising_energy_vectorized(constant, h, Jut, bits)

    # ---- exhaustive equivalence validation (pure numpy; does not depend on
    # Qiskit's own conversion utilities) ----
    diffs = np.abs(ising_energy - qubo_energy_recomputed)
    max_abs_error = float(diffs.max())
    mean_abs_error = float(diffs.mean())
    rms_error = float(np.sqrt(np.mean(diffs ** 2)))
    if max_abs_error > args.energy_tol:
        raise SystemExit(
            f"FATAL: QUBO/Ising energy equivalence failed. max_abs_error={max_abs_error:.3e} "
            f"exceeds tolerance {args.energy_tol:.1e}. Aborting, nothing was written.")

    # ---- argmin validation: complete global-optimum sets must match exactly ----
    ising_min = float(ising_energy.min())
    ising_global_mask = ising_energy <= (ising_min + degeneracy_tol)
    argmin_sets_match = bool(np.array_equal(global_optimum_mask_ref, ising_global_mask))
    if not argmin_sets_match:
        raise SystemExit(
            "FATAL: the QUBO and Ising global-optimum sets do not match exactly. "
            "This would indicate a sign, ordering, or bit-convention error in the "
            "conversion. Aborting, nothing was written.")

    exact_idx = int(np.argmin(qubo_ground_truth_energy))
    exact_bitstring = bitstring_of(bits[exact_idx])
    exact_cardinality = int(bits[exact_idx].sum())
    ising_exact_energy = float(ising_energy[exact_idx])
    qubo_exact_energy = float(qubo_ground_truth_energy[exact_idx])

    # ---- ENDIANNESS VALIDATION: independently prove the qubit<->RAM mapping,
    # not just the energy spectrum (a bit-reversal permutation could preserve
    # the energy set while breaking the RAM-mask interpretation) ----
    try:
        from qiskit.quantum_info import SparsePauliOp, Statevector
    except ImportError as exc:
        raise SystemExit(f"FATAL: qiskit.quantum_info is required for endianness "
                         f"validation ({exc}).")

    endianness_rows = []
    max_expect_err = 0.0
    for r in range(R):
        label = basis_label(R, [r])
        sv = Statevector.from_label(label)
        probs = sv.probabilities_dict()
        qiskit_key = max(probs, key=probs.get)

        state_idx_r = 1 << r
        internal_str = bitstring_of(bits[state_idx_r])
        reversed_match = (qiskit_key == internal_str[::-1])

        other = (r + 1) % R
        exp_r = float(sv.expectation_value(
            SparsePauliOp.from_list([(pauli_label(R, [r]), 1.0)])).real)
        exp_other = float(sv.expectation_value(
            SparsePauliOp.from_list([(pauli_label(R, [other]), 1.0)])).real)
        err = max(abs(exp_r - (-1.0)), abs(exp_other - 1.0))
        max_expect_err = max(max_expect_err, err)

        endianness_rows.append(dict(
            ram_index=r, qiskit_basis_label=label, qiskit_measured_key=qiskit_key,
            internal_bitstring=internal_str, reversed_match=bool(reversed_match),
            expectation_Z_r=exp_r, expectation_Z_other=exp_other, other_index=other,
        ))

    all_reversed_match = all(row["reversed_match"] for row in endianness_rows)
    if not all_reversed_match:
        raise SystemExit(
            "FATAL: endianness validation failed. The Qiskit-displayed basis-state "
            "string does not match the expected character-reversal of the internal "
            "RAM-index bitstring for at least one single-variable test state. "
            "Aborting, nothing was written.")
    if max_expect_err > args.energy_tol * 1e6:  # expectation values, looser numeric floor
        raise SystemExit(
            f"FATAL: Z-expectation endianness check exceeded tolerance: {max_expect_err:.3e}.")

    # ---- assemble Pauli-operator representation (coefficients only; never
    # materializes a 2**R x 2**R matrix) ----
    pauli_terms = build_sparse_pauli_terms(R, constant, h, Jut)
    _ = SparsePauliOp.from_list(pauli_terms)  # construct once, to confirm it is well-formed

    # ---- write outputs ----
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    coeff_path = args.results_dir / "ising_coefficients.npz"
    np.savez_compressed(coeff_path, constant=np.float64(constant), h=h, Jut=Jut,
                        variable_ordering=np.arange(R, dtype=np.int32))

    hamiltonian_path = args.data_dir / "ising_hamiltonian.json"
    hamiltonian_path.write_text(json.dumps(dict(
        n_qubits=R,
        qubit_ordering="qiskit qubit index == QUBO/RAM variable index r; identity mapping",
        constant_offset=constant,
        pauli_terms=[[label, coeff] for label, coeff in pauli_terms],
        binary_to_spin="x_r = (1 - z_r) / 2, i.e. z_r = 1 - 2*x_r",
    ), indent=2))

    validation = dict(
        instance_stem=args.instance_stem,
        source_qubo_json=str(qubo_path.relative_to(_ROOT)),
        source_exact_summary_json=str(exact_summary_path.relative_to(_ROOT)),
        source_exact_state_space_npz=str(exact_state_space_path.relative_to(_ROOT)),
        n_qubits=R,
        constant_offset=constant,
        number_linear_terms=R,
        number_ZZ_terms=R * (R - 1) // 2,
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        rms_error=rms_error,
        qubo_exact_energy=qubo_exact_energy,
        ising_exact_energy=ising_exact_energy,
        argmin_sets_match=argmin_sets_match,
        n_global_optima=int(global_optimum_mask_ref.sum()),
        exact_bitstring=exact_bitstring,
        exact_cardinality=exact_cardinality,
        exact_state_index=exact_idx,
        binary_to_spin_convention=(
            "b_r := x_r (computational basis bit of qubit r equals QUBO variable r); "
            "Z|0>=+1, Z|1>=-1 => z_r = 1 - 2*x_r, equivalently x_r = (1 - z_r)/2. "
            "Derived from this choice, not assumed; see module docstring."
        ),
        qiskit_bit_order_convention=(
            "qiskit qubit index == QUBO/RAM variable index r (no permutation). "
            "Qiskit Pauli labels, Statevector.from_label strings, and measurement "
            "bitstrings place qubit (R-1) as the LEFTMOST character and qubit 0 as "
            "the RIGHTMOST character; this is the reverse of this pipeline's "
            "internal bitstring_of() convention (r=0 leftmost). Verified over all "
            f"{R} single-variable-activated basis states: "
            f"{sum(row['reversed_match'] for row in endianness_rows)}/{R} reversed-string "
            f"matches, max |Z-expectation error|={max_expect_err:.3e}."
        ),
        tolerance=dict(energy_tol=args.energy_tol, degeneracy_tol=degeneracy_tol),
        qubo_energy_drift_vs_exact_state_space=drift,
        endianness_validation=dict(
            n_states_tested=R,
            all_reversed_string_match=all_reversed_match,
            max_z_expectation_error=max_expect_err,
            rows=endianness_rows,
        ),
        sa_cross_reference=dict(
            note="Recomputed here only for provenance; SA was already validated in "
                "exact_enumerate.py.",
            ising_energy_at_exact_optimum_state=ising_exact_energy,
        ),
        output_files=dict(
            ising_coefficients_npz=str(coeff_path.relative_to(_ROOT)),
            ising_hamiltonian_json=str(hamiltonian_path.relative_to(_ROOT)),
        ),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_time_s=round(time.perf_counter() - t0, 3),
    )
    validation_path = args.results_dir / "ising_validation.json"
    validation_path.write_text(json.dumps(validation, indent=2))

    # ---- concise terminal summary, no per-state dump ----
    print(f"n_qubits={R}  constant_offset={constant:.6f}  "
         f"linear_terms={R}  ZZ_terms={R * (R - 1) // 2}")
    print(f"exhaustive check over {n_states} states: max_abs_error={max_abs_error:.3e}  "
         f"mean_abs_error={mean_abs_error:.3e}  rms_error={rms_error:.3e} "
         f"(tolerance {args.energy_tol:.1e}) OK")
    print(f"qubo_exact_energy={qubo_exact_energy:.6f}  ising_exact_energy={ising_exact_energy:.6f}")
    print(f"argmin_sets_match={argmin_sets_match}  n_global_optima="
         f"{int(global_optimum_mask_ref.sum())}  exact_bitstring={exact_bitstring}  "
         f"exact_cardinality={exact_cardinality}")
    print(f"endianness validation: {sum(row['reversed_match'] for row in endianness_rows)}/{R} "
         f"reversed-string matches, max Z-expectation error={max_expect_err:.3e} OK")
    print(f"wrote: {validation_path.relative_to(_ROOT)}")
    print(f"wrote: {coeff_path.relative_to(_ROOT)}")
    print(f"wrote: {hamiltonian_path.relative_to(_ROOT)}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert the exported RAM-selection QUBO to a Pauli-Z Ising "
                    "Hamiltonian and exhaustively validate energy equivalence, argmin-set "
                    "equality, and qubit/RAM-index endianness. Defaults operate on the "
                    f"fixed exported instance '{DEFAULT_STEM}'.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--instance-stem", default=DEFAULT_STEM, dest="instance_stem",
                   help="Filename stem shared by the exported _qubo.json/_metadata.json.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, dest="data_dir",
                   help="Directory containing the exported instance files (input and, "
                        "optionally, ising_hamiltonian.json output).")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, dest="results_dir",
                   help="Directory containing exact_summary.json/exact_state_space.npz "
                        "(input) and where ising_validation.json/ising_coefficients.npz "
                        "are written.")
    p.add_argument("--expected-R", type=int, default=16, dest="expected_R",
                   help="Abort if the loaded instance's R does not match this.")
    p.add_argument("--energy-tol", type=float, default=1e-9, dest="energy_tol",
                   help="Max allowed per-state |E_ising - E_qubo| (and QUBO-drift-vs-"
                        "exact_state_space) before aborting.")
    p.add_argument("--degeneracy-tol", type=float, default=None, dest="degeneracy_tol",
                   help="Energy tolerance for the argmin/global-optimum set. Defaults to "
                        "the value recorded in exact_summary.json (same criterion used "
                        "by exact_enumerate.py), for an apples-to-apples comparison.")
    return p.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
