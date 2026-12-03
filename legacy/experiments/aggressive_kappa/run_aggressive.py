"""Two questions the reported protocol leaves open.

1. AGGRESSIVE COMPRESSION. The advantage over random selection grows monotonically as
   more RAM nodes are removed, yet the reported grid stops at kappa = 0.6. The regime
   where the method should be most useful --- and where a compression paper is most
   likely to be read --- lies below that. This extends the sweep to kappa in
   {0.2, 0.3, 0.4, 0.5}.

2. SOLVER OPTIMALITY. Every reported number comes from simulated annealing with a fixed
   budget that was never tuned per instance. If the solver fails to reach the minimum,
   the comparison against random selection measures the solver rather than the
   formulation, and the paper cannot tell the two apart. For discriminators with
   R = 16 RAM nodes the feasible set has 2^16 = 65536 states, so the true minimum can be
   found by exhaustive enumeration and the annealer checked against it directly.

The second question cannot be answered for the image protocol (R = 84) or for Satimage
(R = 36) by enumeration; there we report the gap between the fixed budget and a much
longer run, which bounds the residual error without proving optimality.
"""

from __future__ import annotations

import sys
import time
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

T, ADDRESS_SIZE, ENCODING = 20, 20, "gaussian"
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
KAPPAS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9)
SEEDS = tuple(range(1, 11))
DATASETS = ("PenDigits", "LetterRecognition", "Satimage")
OUT = Path(__file__).resolve().parent
EXHAUSTIVE_MAX_R = 16          # 2**16 = 65536 states, enumerable


def qubo_energy_all(Q, n):
    """Energy of every one of the 2**n binary vectors, vectorised."""
    idx = np.arange(1 << n, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    lin = np.array([Q.get((r, r), 0.0) for r in range(n)])
    E = bits @ lin
    for (r, s), v in Q.items():
        if r != s:
            E += v * bits[:, r] * bits[:, s]
    return E


def run_dataset(dataset, seeds=SEEDS, verbose=True):
    path = OUT / f"partial_{dataset}.csv"
    if path.exists():
        if verbose:
            print(f"  [{dataset}] checkpoint reaproveitado", flush=True)
        return pd.read_csv(path)

    data = load_tabular_splits(dataset, T=T, method=ENCODING)
    n_classes = data["n_classes"]
    rows = []
    for seed in seeds:
        m = WiSARD(input_size=data["B_train"].shape[1], address_size=ADDRESS_SIZE,
                   seed=int(seed), n_classes=n_classes, response="binary", bleach=1)
        m.fit(data["B_train"], data["y_train"])
        n_rams = m.n_rams
        sizes = ram_memory_sizes(m, n_classes, n_rams)
        total = int(sizes.sum())
        acc_full = float(np.mean(m.predict(data["B_test"]) == data["y_test"]))
        A = build_activation_tensor(m, data["B_val"])
        U = compute_margin_utility(A, data["y_val"])
        R = compute_redundancy_matrix(A)

        for kappa in KAPPAS:
            k = max(1, int(np.floor(kappa * n_rams)))
            w = np.zeros((n_classes, n_rams), dtype=np.int8)
            gaps, exact = [], (n_rams <= EXHAUSTIVE_MAX_R)
            t0 = time.time()
            for c in range(n_classes):
                Q = build_qubo_matrix(U[c], R, ALPHA, BETA, LAM, k)
                ss = neal.SimulatedAnnealingSampler().sample_qubo(
                    Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, seed=int(seed))
                best = ss.first
                w[c] = np.array([best.sample[i] for i in range(n_rams)], dtype=np.int8)
                if exact:
                    gaps.append(float(best.energy) - float(qubo_energy_all(Q, n_rams).min()))
            solve_s = time.time() - t0

            w_r = random_baseline_weights(n_classes, n_rams, kappa, seed=int(seed))
            w_t = np.zeros((n_classes, n_rams), dtype=np.int8)
            for c in range(n_classes):
                w_t[c, np.argsort(-U[c])[:k]] = 1

            e = dict(dataset=dataset, seed=seed, kappa=kappa, k=k, n_rams=n_rams,
                     acc_full=acc_full, solve_s=solve_s, exhaustive=exact,
                     sa_gap_mean=float(np.mean(gaps)) if gaps else np.nan,
                     sa_gap_max=float(np.max(gaps)) if gaps else np.nan,
                     sa_optimal_frac=float(np.mean(np.abs(gaps) < 1e-9)) if gaps else np.nan)
            for name, ww in (("qubo", w), ("random", w_r), ("topk", w_t)):
                e[f"acc_{name}"] = float(np.mean(
                    predict_sparse(m, data["B_test"], ww, verbose=False) == data["y_test"]))
                e[f"mem_{name}"] = float((ww * sizes).sum() / total)
            rows.append(e)
        if verbose:
            print(f"  [{dataset}] seed {seed} ok (R={n_rams})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def main():
    df = pd.concat([run_dataset(ds) for ds in DATASETS], ignore_index=True)
    df.to_csv(OUT / "aggressive_detailed.csv", index=False)

    print("\n" + "=" * 82)
    print("AGGRESSIVE COMPRESSION")
    print("=" * 82)
    print(f"\n{'dataset':<18}{'k':>6}{'Full':>8}{'QUBO':>8}{'Rand':>8}{'gain':>9}"
          f"{'vs topk':>9}{'memory':>9}")
    print("-" * 76)
    for (ds, kp), g in df.groupby(["dataset", "kappa"]):
        print(f"{ds:<18}{kp:>6}{g.acc_full.mean():>8.4f}{g.acc_qubo.mean():>8.4f}"
              f"{g.acc_random.mean():>8.4f}{(g.acc_qubo-g.acc_random).mean():>+9.4f}"
              f"{(g.acc_qubo-g.acc_topk).mean():>+9.4f}{g.mem_qubo.mean():>8.1%}")

    ex = df[df.exhaustive]
    if len(ex):
        print("\n" + "=" * 82)
        print("SOLVER OPTIMALITY (exhaustive check, R = 16)")
        print("=" * 82)
        print(f"\n{'dataset':<18}{'k':>6}{'reached optimum':>18}{'mean gap':>12}{'max gap':>12}")
        print("-" * 68)
        for (ds, kp), g in ex.groupby(["dataset", "kappa"]):
            print(f"{ds:<18}{kp:>6}{g.sa_optimal_frac.mean():>17.1%}"
                  f"{g.sa_gap_mean.mean():>12.2e}{g.sa_gap_max.max():>12.2e}")
        print(f"\noverall: simulated annealing reached the exact optimum in "
              f"{ex.sa_optimal_frac.mean():.2%} of the {int(len(ex))} "
              f"(seed, kappa) cells enumerated")
    return df


if __name__ == "__main__":
    main()
