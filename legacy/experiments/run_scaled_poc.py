"""Bit-to-RAM assignment at the full tabular protocol of this repository.

Where experiments/run_poc.py uses a deliberately tiny geometry so that exhaustive
ground truth exists, this script runs the SAME structural question at the protocol
actually used by the main QUBO-WiSARD research code, so the accuracies are directly
comparable with experiments/tabular_T20_a20/ and the encoding ablation.

Protocol (from experiments/tabular_T20_a20/run_tabular.py):

    thermometer T = 20 per feature, gaussian thresholds by default
    address_size = 20, sparse RAM backend, binary response, bleach = 1
    stratified split, test 0.25 / val 0.2 of remainder, split seed 42

Geometry for a 16-feature dataset: 320 bits, 16 RAMs of 20 bits, so the structural
problem has 320 x 16 = 5120 binary variables.

Two things are therefore NOT available at this scale, and both are stated rather than
worked around:

  - brute force. The feasible set is astronomically large; only the tiny instance in
    run_poc.py has exact ground truth.
  - the explicit HUBO and the quantum emulation. Writing every k-local term needs
    C(320, 20) monomials, and the statevector would need 2**5120 amplitudes. The
    faithful objective is still EVALUATED exactly here, on demand, via UtilityOracle.

The comparison is random assignment (the standard WiSARD practice) against local
search on the faithful objective.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _sub in ("src", "experiments"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from encoding import ADDRESS_SIZE_DEFAULT, T_DEFAULT, load_tabular_splits  # noqa: E402
from qubo import UtilityOracle  # noqa: E402
from solve_classical import local_search_scaled  # noqa: E402
from wisard import accuracy_of_mapping, random_partition  # noqa: E402

# Protocol constants, matching the tabular experiments.
RESPONSE = "binary"
BLEACH = 1
BACKEND = "sparse"
SEEDS = [1, 2, 3, 4, 5]
N_RANDOM_PER_SEED = 3
DEFAULT_DATASETS = ["LetterRecognition", "PenDigits"]


def run_dataset(dataset, encoding="gaussian", T=T_DEFAULT,
                address_size=ADDRESS_SIZE_DEFAULT, seeds=SEEDS,
                n_restarts=2, max_evals=1500, verbose=True):
    """Random vs locally-optimized bit-to-RAM assignment on one dataset."""
    data = load_tabular_splits(dataset, T=T, method=encoding)
    B_tr, y_tr = data["B_train"], data["y_train"]
    B_te, y_te = data["B_test"], data["y_test"]

    n_bits = B_tr.shape[1]
    n_rams = n_bits // address_size
    if n_rams * address_size != n_bits:
        raise ValueError(
            f"{dataset}: {n_bits} bits is not divisible by address_size {address_size}"
        )

    if verbose:
        print(f"\n[{dataset}] encoding={encoding} T={T} a={address_size}")
        print(f"  {data['n_features']} features, {data['n_classes']} classes, "
              f"d_eff={n_bits} bits, R={n_rams} RAMs")
        print(f"  structural problem: {n_bits * n_rams} binary variables")
        print(f"  train {len(y_tr)} / test {len(y_te)}")

    # The utility oracle is fitted on TRAIN only and shared across seeds, since the
    # encoding and the split are fixed; only the mapping varies with the seed.
    oracle = UtilityOracle(B_tr, y_tr, address_size)

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)

        rand_accs, rand_energies = [], []
        for _ in range(N_RANDOM_PER_SEED):
            p = random_partition(n_bits, n_rams, address_size, rng)
            rand_accs.append(accuracy_of_mapping(
                p, address_size, B_tr, y_tr, B_te, y_te,
                mode=RESPONSE, bleaching=BLEACH, backend=BACKEND))
            rand_energies.append(oracle.partition_energy(p))

        t0 = time.time()
        ls = local_search_scaled(oracle, n_bits, n_rams, address_size,
                                 n_restarts=n_restarts, max_evals=max_evals, seed=seed)
        opt_time = time.time() - t0
        opt_acc = accuracy_of_mapping(
            ls["partition"], address_size, B_tr, y_tr, B_te, y_te,
            mode=RESPONSE, bleaching=BLEACH, backend=BACKEND)

        rows.append({
            "seed": seed,
            "random_acc": float(np.mean(rand_accs)),
            "random_energy": float(np.mean(rand_energies)),
            "optimized_acc": opt_acc,
            "optimized_energy": ls["energy"],
            "opt_time_s": opt_time,
        })
        if verbose:
            print(f"  seed {seed}: random={rows[-1]['random_acc']:.4f}  "
                  f"optimized={opt_acc:.4f}  "
                  f"(delta {opt_acc - rows[-1]['random_acc']:+.4f}, {opt_time:.0f}s)")

    ra = np.array([r["random_acc"] for r in rows])
    oa = np.array([r["optimized_acc"] for r in rows])
    return {
        "dataset": dataset,
        "encoding": encoding,
        "T": T,
        "address_size": address_size,
        "n_bits": n_bits,
        "n_rams": n_rams,
        "n_classes": data["n_classes"],
        "n_variables": n_bits * n_rams,
        "rows": rows,
        "random_acc_mean": float(ra.mean()), "random_acc_std": float(ra.std(ddof=1)),
        "optimized_acc_mean": float(oa.mean()), "optimized_acc_std": float(oa.std(ddof=1)),
        "gain_mean": float((oa - ra).mean()),
        "gain_wins": int(np.sum(oa > ra)),
        "n_seeds": len(rows),
        "random_energy_mean": float(np.mean([r["random_energy"] for r in rows])),
        "optimized_energy_mean": float(np.mean([r["optimized_energy"] for r in rows])),
        "utility_evaluations": oracle.n_evaluations,
    }


def format_table(results):
    headers = ["dataset", "enc", "R", "random", "optimized", "gain", "wins"]
    body = []
    for r in results:
        body.append([
            r["dataset"], r["encoding"], str(r["n_rams"]),
            f"{r['random_acc_mean']:.4f} +/- {r['random_acc_std']:.4f}",
            f"{r['optimized_acc_mean']:.4f} +/- {r['optimized_acc_std']:.4f}",
            f"{r['gain_mean']:+.4f}",
            f"{r['gain_wins']}/{r['n_seeds']}",
        ])
    widths = [max(len(headers[c]), max((len(b[c]) for b in body), default=0))
              for c in range(len(headers))]
    line = "  ".join(h.ljust(widths[c]) for c, h in enumerate(headers))
    out = [line, "-" * len(line)]
    for b in body:
        out.append("  ".join(b[c].ljust(widths[c]) for c in range(len(headers))))
    return "\n".join(out)


# Full-WiSARD accuracies reported by this repository's own encoding ablation, in
# experiments/tabular_encoding_ablation_T20_a20/encoding_ablation_report.md. Their
# "Full" model uses a random bit-to-RAM assignment, which is exactly the `random`
# baseline here, so reproducing these values validates that this course project
# implements the same protocol rather than a lookalike.
REFERENCE_FULL_ACC = {
    ("LetterRecognition", "uniform"): 0.8103,
    ("LetterRecognition", "quantile"): 0.9124,
    ("LetterRecognition", "gaussian"): 0.9144,
    ("PenDigits", "uniform"): 0.9822,
    ("PenDigits", "quantile"): 0.9826,
    ("PenDigits", "gaussian"): 0.9858,
}


def validate_against_reference(tol=0.002, seeds=SEEDS, verbose=True):
    """Reproduce the reference Full-WiSARD accuracies with a random assignment."""
    rows = []
    for (dataset, enc), ref in REFERENCE_FULL_ACC.items():
        data = load_tabular_splits(dataset, T=T_DEFAULT, method=enc)
        n_bits = data["B_train"].shape[1]
        n_rams = n_bits // ADDRESS_SIZE_DEFAULT
        accs = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            p = random_partition(n_bits, n_rams, ADDRESS_SIZE_DEFAULT, rng)
            accs.append(accuracy_of_mapping(
                p, ADDRESS_SIZE_DEFAULT, data["B_train"], data["y_train"],
                data["B_test"], data["y_test"],
                mode=RESPONSE, bleaching=BLEACH, backend=BACKEND))
        mine = float(np.mean(accs))
        rows.append({"dataset": dataset, "encoding": enc, "replicated": mine,
                     "reference": ref, "difference": mine - ref,
                     "matches": abs(mine - ref) <= tol})

    if verbose:
        print(f"{'dataset':<18} {'enc':<9} {'replicated':>11} {'reference':>10} {'diff':>8}")
        print("-" * 62)
        for r in rows:
            print(f"{r['dataset']:<18} {r['encoding']:<9} {r['replicated']:>11.4f} "
                  f"{r['reference']:>10.4f} {r['difference']:>+8.4f}")
        n_ok = sum(r["matches"] for r in rows)
        print(f"\n{n_ok}/{len(rows)} within tol={tol}")
    return rows


def main(datasets=None, encoding="gaussian"):
    datasets = datasets or DEFAULT_DATASETS
    print("=" * 78)
    print("Bit-to-RAM assignment at the full tabular protocol")
    print("random assignment (standard WiSARD practice) vs local search on the")
    print("faithful k-local objective. All classical; no brute force at this scale.")
    print("=" * 78)

    print("\nProtocol replication check (random assignment vs this repository's")
    print("own reported Full-WiSARD accuracies):\n")
    validate_against_reference()

    results = [run_dataset(d, encoding=encoding) for d in datasets]
    print("\n" + "=" * 78)
    print(f"Summary (mean +/- s.d. over {len(SEEDS)} mapping seeds)")
    print("=" * 78 + "\n")
    print(format_table(results))
    return results


if __name__ == "__main__":
    main()
