"""Leakage-free beta calibration: choose beta on validation, report on test.

The sweep in run_beta_sweep.py measures test accuracy at each beta. Reading the best
column off that sweep and reporting it would be selection on the test set, and the
resulting number would not be attainable by anyone who did not already know the test
labels. It is an upper bound on what calibration could achieve, not a result.

This runs the honest version. For every (dataset, address size, kappa, seed) the QUBO is
solved once per candidate beta; the beta with the highest VALIDATION accuracy is selected,
and only then is that single selection evaluated on the test set. The test set
participates once, at the end, exactly as it does for the fixed-beta protocol, so the two
are directly comparable.

The baselines are unchanged and receive no calibration, which is the conservative choice:
top-k has no hyperparameter to tune, so tuning ours and not theirs would tilt the
comparison. Where the calibrated QUBO still beats top-k, the comparison is therefore
harder on us than a symmetric protocol would be.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
# knapsack_qubo is a local experiment module, not part of qubo_wisard.
for _p in (str(_ROOT / "experiments" / "memory_knapsack"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import neal  # noqa: E402

from qubo_wisard.encoding import load_tabular_splits  # noqa: E402
from knapsack_qubo import ram_memory_sizes  # noqa: E402
from qubo_wisard.activation import build_activation_tensor  # noqa: E402
from qubo_wisard.inference import predict_sparse, random_baseline_weights  # noqa: E402
from qubo_wisard.qubo import build_qubo_matrix  # noqa: E402
from qubo_wisard.redundancy import compute_redundancy_matrix  # noqa: E402
from qubo_wisard.utility import compute_margin_utility  # noqa: E402
from qubo_wisard.wisard import WiSARD  # noqa: E402

T, ENCODING = 20, "uniform"
RESPONSE, BLEACH = "binary", 1
ALPHA, LAM = 3.0, 1.5
BETAS = (0.0, 0.2, 0.5, 1.0, 2.0)
ADDRESS_SIZES = (20, 10)
KAPPAS = (0.6, 0.8)
SEEDS = tuple(range(1, 11))
DATASETS = ("PenDigits", "LetterRecognition", "Satimage")
NUM_READS, NUM_SWEEPS = 500, 2000
OUT = Path(__file__).resolve().parent


def _mask(U, R, beta, k, seed, n_classes, n_rams):
    w = np.zeros((n_classes, n_rams), dtype=np.int8)
    for c in range(n_classes):
        b = neal.SimulatedAnnealingSampler().sample_qubo(
            build_qubo_matrix(U[c], R, ALPHA, beta, LAM, k),
            num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, seed=int(seed)).first.sample
        w[c] = np.array([b[i] for i in range(n_rams)], dtype=np.int8)
    return w


def run_cell(dataset, address_size, seeds=SEEDS, verbose=True):
    path = OUT / f"calib_{dataset}_a{address_size}.csv"
    if path.exists():
        if verbose:
            print(f"  [{dataset} a={address_size}] checkpoint reaproveitado", flush=True)
        return pd.read_csv(path)

    data = load_tabular_splits(dataset, T=T, method=ENCODING)
    n_classes = data["n_classes"]
    rows = []
    for seed in seeds:
        m = WiSARD(input_size=data["B_train"].shape[1], address_size=address_size,
                   seed=int(seed), n_classes=n_classes, response=RESPONSE, bleach=BLEACH)
        m.fit(data["B_train"], data["y_train"])
        n_rams = m.n_rams
        sizes = ram_memory_sizes(m, n_classes, n_rams)
        A = build_activation_tensor(m, data["B_val"])
        U = compute_margin_utility(A, data["y_val"])
        R = compute_redundancy_matrix(A)

        def acc(w, split):
            X, y = (data["B_val"], data["y_val"]) if split == "val" \
                else (data["B_test"], data["y_test"])
            return float(np.mean(predict_sparse(m, X, w, verbose=False) == y))

        for kappa in KAPPAS:
            k = int(np.floor(kappa * n_rams))

            # Candidate solutions, scored on VALIDATION only.
            cand = {}
            for beta in BETAS:
                w = _mask(U, R, beta, k, seed, n_classes, n_rams)
                cand[beta] = (w, acc(w, "val"))
            beta_star = max(cand, key=lambda b: cand[b][1])
            w_star = cand[beta_star][0]

            w_top = np.zeros((n_classes, n_rams), dtype=np.int8)
            for c in range(n_classes):
                w_top[c, np.argsort(-U[c])[:k]] = 1
            w_rand = random_baseline_weights(n_classes, n_rams, kappa, seed=int(seed))

            rows.append(dict(
                dataset=dataset, address_size=address_size, n_rams=n_rams, seed=seed,
                kappa=kappa, beta_selected=beta_star,
                acc_calibrated=acc(w_star, "test"),
                acc_fixed=acc(cand[0.2][0], "test"),       # the published beta = 0.2
                acc_topk=acc(w_top, "test"), acc_random=acc(w_rand, "test"),
                mem_calibrated=float((w_star * sizes).sum() / sizes.sum()),
                mem_topk=float((w_top * sizes).sum() / sizes.sum()),
            ))
        if verbose:
            print(f"  [{dataset} a={address_size}] seed {seed} ok", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def main():
    frames = [run_cell(ds, a) for a in ADDRESS_SIZES for ds in DATASETS]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "beta_calibrated_detailed.csv", index=False)

    from scipy.stats import wilcoxon
    print("\n" + "=" * 84)
    print("BETA CALIBRATED ON VALIDATION, EVALUATED ON TEST (no leakage)")
    print("=" * 84)
    print(f"\n{'dataset':<18}{'a':>3}{'R':>4}{'k':>5}{'calib':>9}{'fixed':>9}"
          f"{'top-k':>9}{'vs topk':>9}{'p':>9}  beta*")
    print("-" * 88)
    for (ds, a, kp), g in df.groupby(["dataset", "address_size", "kappa"]):
        c, t = g.acc_calibrated.values, g.acc_topk.values
        p = wilcoxon(c, t).pvalue if np.any(c - t) else 1.0
        st = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        modes = g.beta_selected.value_counts()
        print(f"{ds:<18}{a:>3}{int(g.n_rams.iloc[0]):>4}{kp:>5}{c.mean():>9.4f}"
              f"{g.acc_fixed.mean():>9.4f}{t.mean():>9.4f}{(c-t).mean():>+9.4f}"
              f"{p:>8.4f}{st:<3} {dict(modes)}")
    print(f"\nmean calibrated - top-k : {(df.acc_calibrated - df.acc_topk).mean():+.4f}")
    print(f"mean fixed(0.2) - top-k : {(df.acc_fixed - df.acc_topk).mean():+.4f}")
    print(f"mean calibrated - fixed : {(df.acc_calibrated - df.acc_fixed).mean():+.4f}")
    print(f"\nbeta selected, overall: {dict(df.beta_selected.value_counts())}")
    return df


if __name__ == "__main__":
    main()
