"""End-to-end classical proof of concept for the WiSARD structural design problem.

Compares three bit-to-RAM mappings on count-aware WiSARD accuracy, averaged over
several train/test splits:

    random        the standard practice: a uniformly random balanced partition
    qubo          simulated annealing on the penalized 2-local QUBO (the truncation)
    local_search  feasible-space search on the k-local HUBO (the faithful objective)

A fourth row, brute force on the faithful objective, is reported as well: at these
instance sizes exhaustive search is cheap, and it is the honest reference point.

Everything here is classical. No quantum solver is used and no quantum advantage is
claimed. Instance sizes are kept tiny on purpose so that exact ground truth exists.

The pipeline is exposed as importable functions so that the presentation notebook can
call them without duplicating any logic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qubo import (  # noqa: E402
    pairwise_weights,
    partition_energy_hubo,
    subset_utilities,
)
from solve_classical import (  # noqa: E402
    brute_force,
    compare_solvers,
    format_comparison,
    local_search,
    repair_to_feasible,
    simulated_annealing,
)
from wisard import accuracy_of_mapping, random_partition  # noqa: E402

# Default instance geometry. N = R * n, kept tiny so brute force ground truth exists.
DEFAULT_N_BITS = 12
DEFAULT_N_RAMS = 3
DEFAULT_ADDRESS_SIZE = 4

DEFAULT_SEED = 12345


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_dataset(name="pendigits", n_samples=3000, seed=DEFAULT_SEED, allow_download=True):
    """Load a small tabular classification dataset.

    Tries OpenML PenDigits first, then the sklearn built-in digits set (bundled, so
    it always works offline), then a synthetic fallback. Returns (X, y, source).
    """
    rng = np.random.default_rng(seed)

    if name == "synthetic":
        return _synthetic(n_samples, rng) + ("synthetic",)

    if name in ("pendigits", "letter") and allow_download:
        try:
            from sklearn.datasets import fetch_openml

            data = fetch_openml(name, version=1, as_frame=False, parser="liac-arff")
            X = np.asarray(data.data, dtype=float)
            y = np.asarray(data.target)
            source = f"openml:{name}"
            return _subsample(X, y, n_samples, rng) + (source,)
        except Exception as exc:  # network, version drift, anything
            print(f"[run_poc] could not fetch {name} from OpenML ({type(exc).__name__}); "
                  "falling back to the bundled digits dataset")

    try:
        from sklearn.datasets import load_digits

        data = load_digits()
        X = np.asarray(data.data, dtype=float)
        y = np.asarray(data.target)
        return _subsample(X, y, n_samples, rng) + ("sklearn:digits",)
    except Exception as exc:  # pragma: no cover
        print(f"[run_poc] sklearn digits unavailable ({type(exc).__name__}); using synthetic data")

    return _synthetic(n_samples, rng) + ("synthetic",)


def _subsample(X, y, n_samples, rng):
    if n_samples is not None and n_samples < X.shape[0]:
        idx = rng.choice(X.shape[0], size=n_samples, replace=False)
        X, y = X[idx], y[idx]
    return X, y


def _synthetic(n_samples, rng, n_features=20, n_classes=4):
    """Fallback data with genuinely higher-order structure.

    The class label is built from the parities of disjoint bit groups, so the
    information lives in joint groups of bits and is nearly invisible pairwise. This
    is the regime the k-local objective is meant to capture.
    """
    X = rng.integers(0, 2, size=(n_samples, n_features)).astype(float)
    g1 = X[:, 0].astype(int) ^ X[:, 1].astype(int) ^ X[:, 2].astype(int) ^ X[:, 3].astype(int)
    g2 = X[:, 4].astype(int) ^ X[:, 5].astype(int) ^ X[:, 6].astype(int) ^ X[:, 7].astype(int)
    y = (g1 + 2 * g2) % n_classes
    return X, y


# ---------------------------------------------------------------------------
# encoding
# ---------------------------------------------------------------------------

def binarize_and_select(X_train, y_train, X_test, n_bits, selection="mi"):
    """Threshold features at the training median, then keep `n_bits` of them.

    Both the thresholds and the bit selection are fitted on the TRAINING split only,
    so no test information leaks into the encoding or into the weights derived from it.

    selection : "mi" ranks bits by marginal mutual information with the label;
                "first" simply keeps the first `n_bits` columns.

    NOTE: ranking by MARGINAL mutual information is itself a 1-body truncation, and it
    has the same blind spot as the 2-local objective one level down: a bit that is
    uninformative alone but informative jointly (a parity bit, for instance) scores
    zero and is discarded before the structural optimizer ever sees it. Selection
    "first" exists so that constructed higher-order instances can bypass this and
    isolate the effect being demonstrated. Fixing the selection step properly is out
    of scope here and is not claimed to be solved.
    """
    from qubo import encode_labels, subset_utility

    thresholds = np.median(X_train, axis=0)
    B_train = (X_train > thresholds).astype(np.uint8)

    # A column whose median equals its maximum binarizes to a constant and carries no
    # information. This happens for already-binary or heavily skewed features, so fall
    # back to the midrange for those columns only.
    degenerate = B_train.max(axis=0) == B_train.min(axis=0)
    if np.any(degenerate):
        midrange = (X_train.min(axis=0) + X_train.max(axis=0)) / 2.0
        thresholds = np.where(degenerate, midrange, thresholds)
        B_train = (X_train > thresholds).astype(np.uint8)

    B_test = (X_test > thresholds).astype(np.uint8)

    if selection == "first":
        chosen = np.arange(n_bits)
    elif selection == "mi":
        classes, y_idx = encode_labels(y_train)
        marginal = np.array([
            subset_utility(B_train, y_idx, (j,), len(classes))
            for j in range(B_train.shape[1])
        ])
        # Ties are broken by feature index, which keeps the selection deterministic.
        chosen = np.sort(np.argsort(-marginal, kind="stable")[:n_bits])
    else:
        raise ValueError(f"unknown selection {selection!r}")
    return B_train[:, chosen], B_test[:, chosen], chosen


# ---------------------------------------------------------------------------
# one split
# ---------------------------------------------------------------------------

def run_split(X, y, seed, n_bits=DEFAULT_N_BITS, n_rams=DEFAULT_N_RAMS,
              address_size=DEFAULT_ADDRESS_SIZE, test_size=0.3, n_random_mappings=5,
              n_restarts=8, n_reads=50, num_sweeps=200, include_brute_force=True,
              wisard_mode="count"):
    """Fit encoding, weights and mappings on one train/test split; return accuracies."""
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    B_train, B_test, chosen = binarize_and_select(X_train, y_train, X_test, n_bits)

    # Weights and utilities come from the training split only.
    W = pairwise_weights(B_train, y_train)
    U = subset_utilities(B_train, y_train, address_size)

    rng = np.random.default_rng(seed)
    results = {}

    # random mappings, averaged over several draws to reduce variance
    random_accs, random_energies = [], []
    for _ in range(n_random_mappings):
        p = random_partition(n_bits, n_rams, address_size, rng)
        random_accs.append(
            accuracy_of_mapping(p, address_size, B_train, y_train, B_test, y_test,
                                mode=wisard_mode)
        )
        random_energies.append(partition_energy_hubo(p, U))
    results["random"] = {
        "accuracy": float(np.mean(random_accs)),
        "energy": float(np.mean(random_energies)),
        "feasible": True,
    }

    # QUBO route: anneal the penalized 2-local truncation
    sa = simulated_annealing(W, n_bits, n_rams, address_size, utilities=U,
                             n_reads=n_reads, num_sweeps=num_sweeps, seed=seed)
    if sa["feasible"]:
        p_qubo = sa["partition"]
    else:
        p_qubo = repair_to_feasible(sa["vector"], n_bits, n_rams, address_size, rng)
    results["qubo"] = {
        "accuracy": accuracy_of_mapping(p_qubo, address_size, B_train, y_train,
                                        B_test, y_test, mode=wisard_mode),
        "energy": partition_energy_hubo(p_qubo, U),
        "feasible": bool(sa["feasible"]),
        "backend": sa["backend"],
    }

    # local search route: feasible-space search on the faithful objective
    ls = local_search(U, n_bits, n_rams, address_size, W=W, objective="hubo",
                      n_restarts=n_restarts, seed=seed)
    results["local_search"] = {
        "accuracy": accuracy_of_mapping(ls["partition"], address_size, B_train, y_train,
                                        B_test, y_test, mode=wisard_mode),
        "energy": ls["energy"],
        "feasible": True,
    }

    if include_brute_force:
        bf = brute_force(U, n_bits, n_rams, address_size, W=W, objective="hubo")
        results["brute_force"] = {
            "accuracy": accuracy_of_mapping(bf["partition"], address_size, B_train,
                                            y_train, B_test, y_test, mode=wisard_mode),
            "energy": bf["energy"],
            "feasible": True,
        }

    results["_meta"] = {
        "seed": seed,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "selected_features": chosen.tolist(),
    }
    return results


# ---------------------------------------------------------------------------
# full experiment
# ---------------------------------------------------------------------------

METHOD_LABELS = {
    "random": "random mapping",
    "qubo": "QUBO-optimized (2-local truncation, SA)",
    "local_search": "local search (faithful k-local HUBO)",
    "brute_force": "brute force (faithful k-local HUBO)",
}


def run_poc(n_splits=5, dataset="pendigits", n_samples=3000, n_bits=DEFAULT_N_BITS,
            n_rams=DEFAULT_N_RAMS, address_size=DEFAULT_ADDRESS_SIZE,
            seed=DEFAULT_SEED, include_brute_force=True, allow_download=True,
            verbose=True):
    """Run the full comparison and return a summary dict."""
    X, y, source = load_dataset(dataset, n_samples=n_samples, seed=seed,
                                allow_download=allow_download)
    if verbose:
        print(f"[run_poc] dataset={source}  X={X.shape}  classes={len(np.unique(y))}")
        print(f"[run_poc] instance: N={n_bits} bits, R={n_rams} RAMs, n={address_size} "
              f"address size, {n_bits * n_rams} binary variables")

    per_split = []
    for s in range(n_splits):
        split_seed = seed + s
        res = run_split(X, y, split_seed, n_bits=n_bits, n_rams=n_rams,
                        address_size=address_size,
                        include_brute_force=include_brute_force)
        per_split.append(res)
        if verbose:
            parts = " ".join(
                f"{k}={res[k]['accuracy']:.4f}" for k in METHOD_LABELS if k in res
            )
            print(f"[run_poc]   split {s + 1}/{n_splits} (seed {split_seed}): {parts}")

    methods = [k for k in METHOD_LABELS if k in per_split[0]]
    summary = {}
    for method in methods:
        accs = np.array([r[method]["accuracy"] for r in per_split])
        energies = np.array([r[method]["energy"] for r in per_split])
        summary[method] = {
            "label": METHOD_LABELS[method],
            "accuracy_mean": float(accs.mean()),
            "accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
            "accuracies": accs.tolist(),
            "energy_mean": float(energies.mean()),
        }

    feasible_flags = [r["qubo"]["feasible"] for r in per_split]
    return {
        "source": source,
        "n_splits": n_splits,
        "geometry": {"n_bits": n_bits, "n_rams": n_rams, "address_size": address_size},
        "methods": methods,
        "summary": summary,
        "per_split": per_split,
        "qubo_feasible_rate": float(np.mean(feasible_flags)),
    }


def format_poc_table(result, precision=4):
    """Render `run_poc` output as a plain text table."""
    headers = ["method", "mean acc", "std", "mean energy (faithful)"]
    body = []
    for method in result["methods"]:
        s = result["summary"][method]
        body.append([
            s["label"],
            f"{s['accuracy_mean']:.{precision}f}",
            f"{s['accuracy_std']:.{precision}f}",
            f"{s['energy_mean']:.{precision}f}",
        ])
    widths = [
        max(len(headers[c]), max((len(r[c]) for r in body), default=0))
        for c in range(len(headers))
    ]
    line = "  ".join(h.ljust(widths[c]) for c, h in enumerate(headers))
    out = [line, "-" * len(line)]
    for r in body:
        out.append("  ".join(r[c].ljust(widths[c]) for c in range(len(headers))))
    return "\n".join(out)


def build_tiny_instance(n_bits=8, n_rams=2, address_size=4, dataset="pendigits",
                        n_samples=1500, seed=DEFAULT_SEED, allow_download=True,
                        selection="mi"):
    """Build one small instance for display: bits, weights, utilities and data.

    Used by the presentation notebook so that the notebook itself never has to
    reimplement any part of the encoding or the formulation.
    """
    from sklearn.model_selection import train_test_split

    X, y, source = load_dataset(dataset, n_samples=n_samples, seed=seed,
                                allow_download=allow_download)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    B_train, B_test, chosen = binarize_and_select(X_train, y_train, X_test, n_bits,
                                                  selection=selection)
    W = pairwise_weights(B_train, y_train)
    U = subset_utilities(B_train, y_train, address_size)
    return {
        "source": source,
        "n_bits": n_bits,
        "n_rams": n_rams,
        "address_size": address_size,
        "W": W,
        "utilities": U,
        "B_train": B_train,
        "B_test": B_test,
        "y_train": y_train,
        "y_test": y_test,
        "selected_features": chosen,
    }


def main():
    print("=" * 78)
    print("QUBO-WiSARD structural design: classical proof of concept")
    print("All solvers are classical. No quantum advantage is claimed.")
    print("=" * 78)

    inst = build_tiny_instance()
    print(f"\nTiny instance for solver comparison "
          f"(N={inst['n_bits']}, R={inst['n_rams']}, n={inst['address_size']}), "
          f"data={inst['source']}\n")
    rows = compare_solvers(inst["W"], inst["utilities"], inst["n_bits"],
                           inst["n_rams"], inst["address_size"], seed=DEFAULT_SEED)
    print(format_comparison(rows))

    print("\n" + "=" * 78)
    print("PoC: bit-to-RAM mapping vs count-aware WiSARD accuracy")
    print("=" * 78 + "\n")
    result = run_poc()
    print()
    print(format_poc_table(result))
    print(f"\nQUBO annealer produced a feasible sample without repair in "
          f"{result['qubo_feasible_rate'] * 100:.0f}% of splits.")
    return result


if __name__ == "__main__":
    main()
