#!/usr/bin/env python3
"""
Exact classical ground truth for the exported RAM-selection QUBO instance.

This script does NOT implement QAOA, does NOT convert to Ising form, and does
NOT rebuild or retrain WiSARD. It loads the QUBO artifact previously exported
by build_instance.py and enumerates all 2**R binary assignments directly from
that file, self-contained: it imports nothing from src/qubo_wizard/ or from
the unrelated src/qubo.py, src/qaoa.py, src/solve_classical.py (a different
bit-to-RAM assignment problem).

QUBO energy convention (unchanged, matches the exported dict exactly):

    E(x) = sum_r Q[(r,r)] x_r + sum_{r<s} Q[(r,s)] x_r x_s,   x in {0,1}^R

The exported JSON stores Q as a diagonal dict plus an upper-triangular
off-diagonal list (r<s only, one coefficient per pair). The vectorized
enumerator below builds a STRICTLY upper-triangular coefficient matrix (zero
on and below the diagonal) so that `(bits @ Qut) * bits` summed over columns
reproduces sum_{r<s} exactly once per pair, with no symmetrization and no
double counting. This is cross-checked against a slow, definitional
scalar energy function on a handful of states before any output is trusted.

The QUBO uses a soft cardinality penalty. Cardinality 10 beating the k=9
target is a legitimate possible outcome and is reported as such, not
corrected or filtered out.

Usage
-----
    .venv/bin/python experiments/qaoa_poc/scripts/exact_enumerate.py
    .venv/bin/python experiments/qaoa_poc/scripts/exact_enumerate.py --help
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = _ROOT / "experiments" / "qaoa_poc" / "data"
DEFAULT_RESULTS_DIR = _ROOT / "experiments" / "qaoa_poc" / "results"
DEFAULT_STEM = "letter_gaussian_T20_a20_seed1_class0_kappa06"


# --------------------------------------------------------------------------
# Loading the exported artifact (no reconstruction, no reimplementation of
# the QUBO-building pipeline)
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
    Q_dict: dict[tuple[int, int], float] = {(r, r): float(diag[r]) for r in range(R)}
    for r, s, val in off_diag:
        r, s, val = int(r), int(s), float(val)
        if not (r < s):
            raise SystemExit(
                f"FATAL: off-diagonal entry ({r},{s}) violates the r<s convention "
                f"in {qubo_path}.")
        Qut[r, s] = val
        Q_dict[(r, s)] = val

    return R, diag, Qut, Q_dict, payload


def energy_from_qubo_dict(Q: dict, x: np.ndarray) -> float:
    """Slow, definitional reference: exactly sum_r Q[r,r]x_r + sum_{r<s} Q[r,s]x_r x_s."""
    total = 0.0
    for (i, j), coeff in Q.items():
        total += coeff * x[i] * x[j] if i != j else coeff * x[i]
    return float(total)


# --------------------------------------------------------------------------
# Vectorized exact enumeration
# --------------------------------------------------------------------------
def enumerate_all(R: int, diag: np.ndarray, Qut: np.ndarray):
    n_states = 1 << R
    state_index = np.arange(n_states, dtype=np.uint32)
    shifts = np.arange(R, dtype=np.uint32)
    bits = ((state_index[:, None] >> shifts) & 1).astype(np.uint8)  # (n_states, R); bit r = (idx>>r)&1

    bits_f = bits.astype(np.float64)
    diag_contrib = bits_f @ diag                        # (n_states,)
    pairwise = np.sum((bits_f @ Qut) * bits_f, axis=1)   # sum_{r<s} Q[r,s] x_r x_s, no double count

    energies = diag_contrib + pairwise
    cardinality = bits.sum(axis=1).astype(np.uint8)
    return state_index, bits, energies, cardinality


def bitstring_of(bits_row: np.ndarray) -> str:
    """r=0 leftmost, r=R-1 rightmost. NOT the same as bin(state_index)."""
    return "".join(str(int(b)) for b in bits_row)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    qubo_path = args.data_dir / f"{args.instance_stem}_qubo.json"
    arrays_path = args.data_dir / f"{args.instance_stem}_arrays.npz"
    meta_path = args.data_dir / f"{args.instance_stem}_metadata.json"
    for p in (qubo_path, arrays_path, meta_path):
        if not p.exists():
            raise SystemExit(f"FATAL: expected exported artifact not found: {p}")

    R, diag, Qut, Q_dict, qubo_payload = load_qubo(qubo_path)
    metadata = json.loads(meta_path.read_text())
    arrays = np.load(arrays_path)
    sa_mask = arrays["sa_mask"].astype(np.uint8)

    if R != args.expected_R:
        raise SystemExit(f"FATAL: exported instance has R={R}, expected {args.expected_R}.")
    if sa_mask.shape[0] != R:
        raise SystemExit(f"FATAL: sa_mask length {sa_mask.shape[0]} does not match R={R}.")

    # ---- exact enumeration ----
    state_index, bits, energies, cardinality = enumerate_all(R, diag, Qut)
    n_states = 1 << R
    if state_index.shape[0] != n_states:
        raise SystemExit(f"FATAL: enumerated {state_index.shape[0]} states, expected {n_states}.")
    if bits.shape[1] != R:
        raise SystemExit(f"FATAL: enumerated bit-width {bits.shape[1]} != R={R}.")

    # ---- scalar cross-check: guards against double counting / convention errors ----
    rng = np.random.default_rng(args.crosscheck_seed)
    sa_idx = int(np.sum(sa_mask.astype(np.uint64) << np.arange(R, dtype=np.uint64)))
    check_indices = {0, n_states - 1, int(np.argmin(energies)), sa_idx}
    check_indices.update(int(i) for i in rng.integers(0, n_states, size=10))

    max_scalar_err = 0.0
    for idx in check_indices:
        e_vec = float(energies[idx])
        e_scalar = energy_from_qubo_dict(Q_dict, bits[idx])
        max_scalar_err = max(max_scalar_err, abs(e_vec - e_scalar))
    if max_scalar_err > args.crosscheck_tol:
        raise SystemExit(
            f"FATAL: vectorized enumeration disagrees with the scalar reference energy "
            f"function by {max_scalar_err:.3e} (tolerance {args.crosscheck_tol:.1e}). "
            f"Aborting before writing any output.")

    # ---- SA reproduction check against the exported metadata value ----
    e_sa_vectorized = float(energies[sa_idx])
    e_sa_scalar = energy_from_qubo_dict(Q_dict, bits[sa_idx])
    e_sa_metadata = float(metadata["sa_solver"]["energy"])
    sa_repro_err = max(abs(e_sa_vectorized - e_sa_metadata), abs(e_sa_scalar - e_sa_metadata))
    if sa_repro_err > args.sa_tol:
        raise SystemExit(
            f"FATAL: recomputed SA energy does not reproduce the exported metadata value. "
            f"|diff|={sa_repro_err:.3e} > tolerance {args.sa_tol:.1e}. "
            f"metadata={e_sa_metadata!r} recomputed={e_sa_vectorized!r}.")

    # ---- global optimum / degeneracy ----
    E_exact = float(energies.min())
    global_mask = energies <= (E_exact + args.degeneracy_tol)
    n_global = int(global_mask.sum())
    global_cardinalities = sorted(int(c) for c in np.unique(cardinality[global_mask]))
    all_same_cardinality = len(global_cardinalities) == 1

    sa_is_global = bool(energies[sa_idx] <= E_exact + args.degeneracy_tol)
    sa_cardinality = int(cardinality[sa_idx])
    sa_cardinality_matches_global = sa_cardinality in global_cardinalities

    # ---- cardinality analysis (target k vs. observed SA cardinality) ----
    k_target = int(metadata["k"])
    mask_k_target = cardinality == k_target
    mask_sa_card = cardinality == sa_cardinality
    best_energy_k_target = float(energies[mask_k_target].min()) if mask_k_target.any() else None
    best_energy_sa_card = float(energies[mask_sa_card].min()) if mask_sa_card.any() else None
    delta_E_k_target = (best_energy_k_target - E_exact) if best_energy_k_target is not None else None
    delta_E_sa_card = (best_energy_sa_card - E_exact) if best_energy_sa_card is not None else None

    # ---- ranking (stable: energy asc, state_index asc on ties) ----
    order = np.lexsort((state_index, energies))
    rank = np.empty(n_states, dtype=np.int64)
    rank[order] = np.arange(1, n_states + 1)

    top_n = min(args.top_n, n_states)
    top_idx = order[:top_n]

    # ---- lowest-fraction energy threshold (for later QAOA sampling metrics) ----
    pct = args.low_energy_fraction * 100.0
    threshold = float(np.percentile(energies, pct))
    n_in_window = int(np.sum(energies <= threshold))

    # ---- write outputs ----
    args.results_dir.mkdir(parents=True, exist_ok=True)

    low_rows = []
    for rnk, idx in enumerate(top_idx, start=1):
        low_rows.append(dict(
            rank=rnk,
            state_index=int(state_index[idx]),
            bitstring=bitstring_of(bits[idx]),
            energy=float(energies[idx]),
            energy_gap_to_optimum=float(energies[idx] - E_exact),
            cardinality=int(cardinality[idx]),
            is_global_optimum=bool(energies[idx] <= E_exact + args.degeneracy_tol),
        ))
    low_energy_path = args.results_dir / "low_energy_states.csv"
    pd.DataFrame(low_rows).to_csv(low_energy_path, index=False)

    card_rows = []
    for c in range(R + 1):
        m = cardinality == c
        n_c = int(m.sum())
        if n_c == 0:
            continue
        min_e = float(energies[m].min())
        card_rows.append(dict(
            cardinality=c, n_states=n_c, min_energy=min_e,
            energy_gap_to_optimum=min_e - E_exact,
            is_global_optimum_cardinality=bool(min_e <= E_exact + args.degeneracy_tol),
        ))
    cardinality_path = args.results_dir / "cardinality_minima.csv"
    pd.DataFrame(card_rows).to_csv(cardinality_path, index=False)

    state_space_path = None
    if not args.no_state_space_npz:
        state_space_path = args.results_dir / "exact_state_space.npz"
        np.savez_compressed(
            state_space_path,
            state_index=state_index,
            energy=energies.astype(np.float64),
            cardinality=cardinality,
            rank=rank,
            global_optimum_mask=global_mask,
        )

    summary = dict(
        instance_stem=args.instance_stem,
        source_qubo_json=str(qubo_path.relative_to(_ROOT)),
        source_arrays_npz=str(arrays_path.relative_to(_ROOT)),
        source_metadata_json=str(meta_path.relative_to(_ROOT)),
        R=R,
        n_states_enumerated=n_states,
        bit_convention="bit r (0..R-1) = (state_index >> r) & 1; bitstring string is "
                       "r=0 (leftmost) to r=R-1 (rightmost); this is NOT the same "
                       "character order as Python's bin(state_index).",
        degeneracy_tolerance=args.degeneracy_tol,
        E_exact=E_exact,
        n_global_optima=n_global,
        global_optimum_cardinalities=global_cardinalities,
        all_global_optima_same_cardinality=all_same_cardinality,
        sa=dict(
            energy_from_metadata_full_precision=e_sa_metadata,
            energy_recomputed_vectorized=e_sa_vectorized,
            energy_recomputed_scalar_reference=e_sa_scalar,
            reproduction_error_vs_metadata=sa_repro_err,
            state_index=sa_idx,
            bitstring=bitstring_of(bits[sa_idx]),
            cardinality=sa_cardinality,
            residual_E_SA_minus_E_exact=e_sa_vectorized - E_exact,
            is_global_optimum=sa_is_global,
            reaches_exact_minimum=sa_is_global,
            cardinality_matches_a_global_optimum_cardinality=sa_cardinality_matches_global,
        ),
        cardinality_analysis=dict(
            k_target=k_target,
            best_energy_k_target=best_energy_k_target,
            delta_E_k_target=delta_E_k_target,
            sa_cardinality=sa_cardinality,
            best_energy_sa_cardinality=best_energy_sa_card,
            delta_E_sa_cardinality=delta_E_sa_card,
            note="Soft cardinality penalty: the global optimum's cardinality is not "
                "assumed to equal k_target. Reported, not corrected.",
        ),
        lowest_energy_window=dict(
            fraction=args.low_energy_fraction,
            percentile_method="numpy.percentile, default linear interpolation",
            energy_threshold=threshold,
            n_states_at_or_below_threshold=n_in_window,
        ),
        reproducibility_checks=dict(
            vectorized_vs_scalar_reference_max_abs_error=max_scalar_err,
            n_cross_checked_states=len(check_indices),
            crosscheck_tolerance=args.crosscheck_tol,
            state_count_ok=bool(state_index.shape[0] == n_states),
            variable_count_ok=bool(bits.shape[1] == R),
            note="Enumeration is a deterministic vectorized computation with no RNG; "
                "identical results are expected on every run. The RNG here (crosscheck_seed) "
                "only selects which states get the slow scalar cross-check, it does not "
                "affect the enumerated energies themselves.",
        ),
        output_files=dict(
            low_energy_states_csv=str(low_energy_path.relative_to(_ROOT)),
            cardinality_minima_csv=str(cardinality_path.relative_to(_ROOT)),
            exact_state_space_npz=(str(state_space_path.relative_to(_ROOT))
                                   if state_space_path else None),
        ),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_time_s=round(time.perf_counter() - t0, 3),
    )
    summary_path = args.results_dir / "exact_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    # ---- concise terminal summary, no per-state dump ----
    print(f"enumerated {n_states} states (R={R})")
    print(f"E_exact={E_exact:.6f}  n_global_optima={n_global}  "
         f"cardinalities={global_cardinalities}  same_cardinality={all_same_cardinality}")
    print(f"SA: energy={e_sa_vectorized:.6f}  cardinality={sa_cardinality}  "
         f"E_SA-E_exact={e_sa_vectorized - E_exact:+.6f}  "
         f"is_global_optimum={sa_is_global}  "
         f"cardinality_matches_global={sa_cardinality_matches_global}")
    print(f"SA reproduction vs. metadata: |diff|={sa_repro_err:.3e} "
         f"(tolerance {args.sa_tol:.1e}) OK")
    print(f"best cardinality-{k_target} energy={best_energy_k_target:.6f}  "
         f"Delta_E_k{k_target}={delta_E_k_target:.6f}")
    print(f"lowest-{args.low_energy_fraction:.0%}-energy threshold={threshold:.6f} "
         f"({n_in_window} states at or below it)")
    print(f"scalar cross-check max_abs_error={max_scalar_err:.3e} "
         f"(tolerance {args.crosscheck_tol:.1e}) OK")
    print(f"wrote: {summary_path.relative_to(_ROOT)}")
    print(f"wrote: {low_energy_path.relative_to(_ROOT)}")
    print(f"wrote: {cardinality_path.relative_to(_ROOT)}")
    if state_space_path:
        print(f"wrote: {state_space_path.relative_to(_ROOT)}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exact enumeration (2**R states) of the exported RAM-selection "
                    "QUBO instance, plus SA cross-validation and cardinality analysis. "
                    "Defaults operate on the fixed exported instance "
                    f"'{DEFAULT_STEM}'.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--instance-stem", default=DEFAULT_STEM, dest="instance_stem",
                   help="Filename stem shared by the _qubo.json/_arrays.npz/_metadata.json "
                        "files produced by build_instance.py.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, dest="data_dir",
                   help="Directory containing the exported instance files.")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, dest="results_dir",
                   help="Directory to write exact-enumeration outputs into.")
    p.add_argument("--expected-R", type=int, default=16, dest="expected_R",
                   help="Abort if the loaded instance's R does not match this.")
    p.add_argument("--degeneracy-tol", type=float, default=1e-6, dest="degeneracy_tol",
                   help="Energy tolerance for grouping states into the global optimum set.")
    p.add_argument("--crosscheck-tol", type=float, default=1e-6, dest="crosscheck_tol",
                   help="Max allowed disagreement between the vectorized enumerator and "
                        "the slow scalar reference energy function.")
    p.add_argument("--sa-tol", type=float, default=1e-6, dest="sa_tol",
                   help="Max allowed disagreement between the recomputed SA energy and "
                        "the full-precision value stored in the exported metadata.")
    p.add_argument("--top-n", type=int, default=100, dest="top_n",
                   help="Number of lowest-energy states to save in low_energy_states.csv.")
    p.add_argument("--low-energy-fraction", type=float, default=0.01, dest="low_energy_fraction",
                   help="Fraction defining the low-energy window (0.01 = lowest 1%%).")
    p.add_argument("--crosscheck-seed", type=int, default=777, dest="crosscheck_seed",
                   help="RNG seed selecting which states get the scalar cross-check "
                        "(does not affect the enumerated energies).")
    p.add_argument("--no-state-space-npz", action="store_true", dest="no_state_space_npz",
                   help="Skip saving the full 2**R-state exact_state_space.npz table.")
    return p.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
