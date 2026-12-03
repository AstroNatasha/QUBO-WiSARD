#!/usr/bin/env python3
"""
Extract one real RAM-selection QUBO instance from the authoritative production
pipeline (src/qubo_wizard/), for later use as a QAOA proof-of-concept target.

This script does NOT implement QAOA, does NOT convert to Ising form, and does
NOT enumerate the feasible set. It only reconstructs and exports one class's
QUBO exactly as the paper's pipeline builds it, plus a classical simulated
annealing reference solution for later comparison.

Fixed target instance (defaults below reproduce it with no CLI arguments):

    dataset       Letter Recognition
    encoding      Gaussian thermometer
    T             20
    address_size  20
    model seed    1
    kappa         0.6   ->  R=16, k=9
    class index   0     (deterministic LabelEncoder ordering, first class)

Pipeline reuse
---------------
WiSARD, activation tensor, utility, redundancy, QUBO construction and the SA
solver are imported UNCHANGED from src/qubo_wizard/. Dataset loading, the
train/val/test split and the Gaussian thermometer are imported UNCHANGED from
the reference experimental protocol at
experiments/tabular_encoding_ablation_T20_a20/run_ablation.py (which is the
script that produced the stored gaussian/LetterRecognition results this
instance is drawn from). Nothing here reimplements the QUBO equations, the
thermometer, or the train/val/test split; it only calls the existing
functions with the target instance's parameters and exports the result.

The unrelated top-level modules src/qubo.py, src/qaoa.py, src/solve_classical.py
(a different bit-to-RAM assignment problem) are not imported anywhere here.

QUBO convention (unchanged, verified against dimod before export)
-------------------------------------------------------------------
    E(x) = sum_r Q[(r,r)] x_r + sum_{r<s} Q[(r,s)] x_r x_s,   x in {0,1}^R

Q is an upper-triangular dict, exactly as produced by
qubo_wizard.qubo.build_qubo_matrix. Variable index r is the RAM id, identical
to the row index of WiSARD.tuples and to the index used by
qubo_wizard.inference.predict_sparse.

Usage
-----
    .venv/bin/python experiments/qaoa_poc/scripts/build_instance.py
    .venv/bin/python experiments/qaoa_poc/scripts/build_instance.py --help
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
_SRC = _ROOT / "src"
_ABLATION_DIR = _ROOT / "experiments" / "tabular_encoding_ablation_T20_a20"

if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qubo_wizard.activation import build_activation_tensor  # noqa: E402
from qubo_wizard.qubo import build_qubo_for_all_classes  # noqa: E402
from qubo_wizard.redundancy import compute_redundancy_matrix  # noqa: E402
from qubo_wizard.solver import SimulatedAnnealingSolver  # noqa: E402
from qubo_wizard.utility import compute_margin_utility  # noqa: E402
from qubo_wizard.wisard import WiSARD  # noqa: E402

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is a project dependency
    tqdm = None

DEFAULT_OUTPUT_DIR = _ROOT / "experiments" / "qaoa_poc" / "data"

STAGES = [
    "[1/5] Loading/encoding",
    "[2/5] Training WiSARD",
    "[3/5] Computing activations",
    "[4/5] Building QUBO",
    "[5/5] Solving SA and exporting",
]


# --------------------------------------------------------------------------
# Reference module loading (no reimplementation of its logic)
# --------------------------------------------------------------------------
def _load_reference_module(name: str, path: Path):
    """Load a script file as a module without running its __main__ block."""
    if not path.exists():
        raise SystemExit(f"FATAL: reference protocol script not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # runs module-level defs only; main() is not called
    return mod


def _dataset_slug(name: str) -> str:
    return {"LetterRecognition": "letter", "PenDigits": "pendigits",
            "Satimage": "satimage"}.get(name, name.lower())


def _original_class_label(ablation, oml_name: str, version: int, class_index: int) -> str | None:
    """Look up the pre-LabelEncoder class label for provenance only.

    Reuses the exact same fetch_openml call and LabelEncoder logic as
    ablation.load_raw_splits (same cached data, same class ordering), so the
    returned label is guaranteed consistent with the numeric class index used
    everywhere else in this script. Does not affect the split or encoding.
    """
    try:
        from sklearn.preprocessing import LabelEncoder
        d = ablation.fetch_openml(oml_name, version=version, as_frame=False,
                                  parser="liac-arff", data_home=str(ablation.CACHE))
        le = LabelEncoder().fit(np.asarray(d.target))
        return str(le.classes_[class_index])
    except Exception as exc:  # provenance-only; never block the export on this
        print(f"  WARNING: could not resolve original class label ({exc})")
        return None


# --------------------------------------------------------------------------
# QUBO energy helper (validation only, matches the repo's upper-triangular
# dict convention exactly; does not assume or build a symmetric matrix)
# --------------------------------------------------------------------------
def energy_from_qubo_dict(Q: dict, x: np.ndarray) -> float:
    total = 0.0
    for (i, j), coeff in Q.items():
        total += coeff * x[i] * x[j] if i != j else coeff * x[i]
    return float(total)


def _dimod_energy(Q: dict, x: np.ndarray) -> float:
    import dimod
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
    sample = {r: int(x[r]) for r in range(len(x))}
    return float(bqm.energy(sample))


def _package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for mod_name in ("numpy", "scipy", "sklearn", "dimod", "neal"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[mod_name] = None
    return versions


# --------------------------------------------------------------------------
# Main extraction routine
# --------------------------------------------------------------------------
def build_instance(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    bar = tqdm(total=len(STAGES), desc=STAGES[0], unit="stage") if tqdm else None

    def _stage(i: int) -> None:
        if bar is not None:
            bar.set_description(STAGES[i])
        else:
            print(STAGES[i])

    # ---- [1/5] Loading/encoding ----
    _stage(0)
    ablation = _load_reference_module("_qaoa_poc_ablation_ref",
                                       _ABLATION_DIR / "run_ablation.py")

    if args.dataset not in ablation.DATASETS:
        raise SystemExit(f"FATAL: unknown dataset {args.dataset!r}; "
                         f"expected one of {list(ablation.DATASETS)}")
    if args.encoding not in ablation.METHODS:
        raise SystemExit(f"FATAL: unknown encoding {args.encoding!r}; "
                         f"expected one of {ablation.METHODS}")
    if ablation.T != args.T or ablation.ADDRESS_SIZE != args.address_size:
        raise SystemExit(
            f"FATAL: requested T={args.T}, address_size={args.address_size} do not "
            f"match the reference protocol's T={ablation.T}, "
            f"address_size={ablation.ADDRESS_SIZE}. This script only exports "
            f"instances drawn from that protocol.")

    oml_name, oml_version = ablation.DATASETS[args.dataset]
    (X_tr, X_val, X_te, y_tr, y_val, y_te), dims = ablation.load_raw_splits(
        oml_name, oml_version)

    Xtr_enc = ablation.encode_tabular_thermometer(X_tr, X_tr, args.T, args.encoding)
    Xval_enc = ablation.encode_tabular_thermometer(X_tr, X_val, args.T, args.encoding)
    d_eff = Xtr_enc.shape[1]

    if bar is not None:
        bar.update(1)

    # ---- [2/5] Training WiSARD ----
    _stage(1)
    model = WiSARD(input_size=d_eff, address_size=args.address_size,
                   seed=args.model_seed, response=ablation.RESPONSE,
                   bleach=ablation.BLEACH)
    model.fit(Xtr_enc, y_tr, verbose=False)
    R = model.n_rams
    n_classes = len(model.classes_)

    if R != args.expected_R:
        raise SystemExit(
            f"FATAL: R mismatch. Got R={R} RAMs/class, expected {args.expected_R}. "
            f"d_eff={d_eff}, address_size={args.address_size}. Aborting, nothing "
            f"was written.")
    if args.class_index not in range(n_classes):
        raise SystemExit(
            f"FATAL: class_index={args.class_index} out of range for "
            f"n_classes={n_classes}. Aborting.")

    if bar is not None:
        bar.update(1)

    # ---- [3/5] Computing activations ----
    _stage(2)
    A = build_activation_tensor(model, Xval_enc, verbose=False)
    U_full = compute_margin_utility(A, y_val, normalize=True)
    rho = compute_redundancy_matrix(A, absolute=True)

    if bar is not None:
        bar.update(1)

    # ---- [4/5] Building QUBO ----
    _stage(3)
    k = max(1, int(args.kappa * R))
    if k != args.expected_k:
        raise SystemExit(
            f"FATAL: k mismatch. kappa={args.kappa} * R={R} -> k={k}, expected "
            f"{args.expected_k}. Aborting, nothing was written.")

    qubo_by_class = build_qubo_for_all_classes(
        U_full, rho, alpha=ablation.ALPHA, beta=ablation.BETA, lam=ablation.LAM,
        k_ratio=args.kappa, gamma=args.gamma)
    Q = qubo_by_class[args.class_index]

    if bar is not None:
        bar.update(1)

    # ---- [5/5] Solving SA and exporting ----
    _stage(4)
    solver = SimulatedAnnealingSolver(num_reads=ablation.NUM_READS,
                                      num_sweeps=ablation.NUM_SWEEPS)
    sa_seed = ablation.SOLVER_BASE_SEED + args.class_index
    t0 = time.perf_counter()
    res = solver.solve(Q, num_vars=R, seed=sa_seed)
    sa_time_s = time.perf_counter() - t0
    w = res.weights.astype(np.uint8)
    sa_cardinality = int(w.sum())

    # ---- consistency check: exported dict vs. dimod's native energy, BEFORE
    # any file is written ----
    rng = np.random.default_rng(args.test_state_seed)
    test_states = {
        "all_zeros": np.zeros(R, dtype=np.uint8),
        "all_ones": np.ones(R, dtype=np.uint8),
        "sa_solution": w,
    }
    for i in range(10):
        test_states[f"random_{i}"] = rng.integers(0, 2, size=R, dtype=np.uint8)

    consistency_rows = []
    max_abs_err = 0.0
    for label, x in test_states.items():
        e_manual = energy_from_qubo_dict(Q, x)
        e_dimod = _dimod_energy(Q, x)
        err = abs(e_manual - e_dimod)
        max_abs_err = max(max_abs_err, err)
        consistency_rows.append(dict(state=label, energy_manual=e_manual,
                                     energy_dimod=e_dimod, abs_error=err))

    if max_abs_err > args.tol:
        raise SystemExit(
            f"FATAL: consistency check failed. max|energy_manual - energy_dimod| "
            f"= {max_abs_err:.3e} exceeds tolerance {args.tol:.1e}. Nothing was "
            f"written. Inspect the QUBO dict construction before retrying.")

    class_label = _original_class_label(ablation, oml_name, oml_version,
                                        args.class_index)

    # ---- assemble and write outputs ----
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = (f"{_dataset_slug(args.dataset)}_{args.encoding}_T{args.T}"
           f"_a{args.address_size}_seed{args.model_seed}_class{args.class_index}"
           f"_kappa{int(round(args.kappa * 10)):02d}")

    qubo_path = args.output_dir / f"{stem}_qubo.json"
    arrays_path = args.output_dir / f"{stem}_arrays.npz"
    meta_path = args.output_dir / f"{stem}_metadata.json"

    diagonal = {str(r): float(Q[(r, r)]) for r in range(R)}
    off_diagonal = [[r, s, float(Q[(r, s)])]
                    for r in range(R) for s in range(r + 1, R) if (r, s) in Q]

    qubo_payload = dict(
        convention="E(x) = sum_r Q[r,r] x_r + sum_{r<s} Q[r,s] x_r x_s, x in {0,1}^R; "
                   "upper-triangular dict, r<s only for off-diagonal terms; "
                   "compatible with dimod.BinaryQuadraticModel.from_qubo",
        n_vars=R,
        variable_ordering=list(range(R)),
        class_index=args.class_index,
        k=k,
        diagonal=diagonal,
        off_diagonal=off_diagonal,
    )
    qubo_path.write_text(json.dumps(qubo_payload, indent=2))

    np.savez(
        arrays_path,
        U_class=U_full[args.class_index].astype(np.float32),
        U_full=U_full.astype(np.float32),
        rho=rho.astype(np.float32),
        sa_mask=w,
    )

    metadata = dict(
        dataset=args.dataset,
        openml_name=oml_name,
        openml_version=oml_version,
        class_index=args.class_index,
        class_label_original=class_label,
        n_classes=n_classes,
        model_seed=args.model_seed,
        split_seed=ablation.SPLIT_SEED,
        test_size=ablation.TEST_SIZE,
        val_split=ablation.VAL_SPLIT,
        encoding=args.encoding,
        T=args.T,
        address_size=args.address_size,
        response=ablation.RESPONSE,
        bleach=ablation.BLEACH,
        n_features=dims["n_features"],
        d_eff=d_eff,
        R=R,
        kappa=args.kappa,
        k=k,
        alpha=ablation.ALPHA,
        beta=ablation.BETA,
        lam=ablation.LAM,
        gamma=args.gamma,
        sa_solver=dict(backend="dwave-neal via qubo_wizard.solver.SimulatedAnnealingSolver",
                        num_reads=ablation.NUM_READS, num_sweeps=ablation.NUM_SWEEPS,
                        seed=sa_seed, energy=float(res.energy),
                        cardinality=sa_cardinality, solve_time_s=round(sa_time_s, 4)),
        consistency_check=dict(tolerance=args.tol,
                               max_abs_error=max_abs_err,
                               test_state_seed=args.test_state_seed,
                               n_states_checked=len(test_states),
                               rows=consistency_rows),
        utility_note="U_class in the .npz is exactly the normalized margin utility "
                     "row passed to build_qubo_for_all_classes; no further transform "
                     "is applied inside the QUBO builder.",
        source_functions=[
            "qubo_wizard.wisard.WiSARD",
            "qubo_wizard.activation.build_activation_tensor",
            "qubo_wizard.utility.compute_margin_utility",
            "qubo_wizard.redundancy.compute_redundancy_matrix",
            "qubo_wizard.qubo.build_qubo_for_all_classes",
            "qubo_wizard.solver.SimulatedAnnealingSolver",
            "experiments/tabular_encoding_ablation_T20_a20/run_ablation.py:load_raw_splits",
            "experiments/tabular_encoding_ablation_T20_a20/thermometer_encodings.py:"
            "encode_tabular_thermometer",
        ],
        package_versions=_package_versions(),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_time_s=round(time.perf_counter() - t_start, 3),
    )
    meta_path.write_text(json.dumps(metadata, indent=2))

    if bar is not None:
        bar.update(1)
        bar.close()

    print(f"R={R} k={k} class_index={args.class_index} "
         f"class_label={class_label!r}")
    print(f"SA energy={res.energy:.4f} SA cardinality={sa_cardinality}")
    print(f"consistency check: max_abs_error={max_abs_err:.3e} "
         f"(tolerance {args.tol:.1e}) OK")
    print(f"wrote: {qubo_path.relative_to(_ROOT)}")
    print(f"wrote: {arrays_path.relative_to(_ROOT)}")
    print(f"wrote: {meta_path.relative_to(_ROOT)}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract one real RAM-selection QUBO instance from the "
                    "qubo_wizard production pipeline (Letter Recognition, "
                    "Gaussian thermometer, T=20, address_size=20, model seed=1, "
                    "kappa=0.6, class 0, by default).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", default="LetterRecognition",
                   help="Dataset name as used by the reference ablation protocol.")
    p.add_argument("--encoding", default="gaussian",
                   help="Thermometer encoding method.")
    p.add_argument("--T", type=int, default=20, help="Thermometer bits per feature.")
    p.add_argument("--address-size", type=int, default=20, dest="address_size",
                   help="WiSARD RAM address size.")
    p.add_argument("--model-seed", type=int, default=1, dest="model_seed",
                   help="WiSARD bit-to-RAM assignment seed.")
    p.add_argument("--kappa", type=float, default=0.6,
                   help="Target compression ratio (fraction of RAMs kept).")
    p.add_argument("--class-index", type=int, default=0, dest="class_index",
                   help="Class index to export, under the deterministic "
                        "LabelEncoder ordering.")
    p.add_argument("--gamma", type=float, default=0.0,
                   help="Uniform activation cost term (0.0 in the canonical protocol).")
    p.add_argument("--expected-R", type=int, default=16, dest="expected_R",
                   help="Abort if the reconstructed R does not match this.")
    p.add_argument("--expected-k", type=int, default=9, dest="expected_k",
                   help="Abort if the reconstructed k does not match this.")
    p.add_argument("--tol", type=float, default=1e-6,
                   help="Max allowed |energy_manual - energy_dimod| before aborting.")
    p.add_argument("--test-state-seed", type=int, default=12345, dest="test_state_seed",
                   help="RNG seed for the random consistency-check states.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                   dest="output_dir", help="Directory to write the instance files into.")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    build_instance(args)


if __name__ == "__main__":
    main()
