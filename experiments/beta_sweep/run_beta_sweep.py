"""Does the pairwise redundancy term earn its place, and under what conditions?

Two questions are answered together, because they are the same question asked along two
axes.

1. BETA. The published objective uses beta = 0.2. If that under-weights the redundancy
   term, the QUBO would behave almost like a sort by utility, which is what the
   comparison against greedy top-k suggests on two of three datasets. Sweeping beta says
   whether the near-tie is a property of the formulation or of one hyperparameter.

2. RAM COUNT. The one dataset where the QUBO clearly beats top-k is Satimage, which has
   R = 36 RAM nodes per class against 16 for the other two. More nodes means more
   redundancy available to exploit, so the theory predicts the pairwise term should
   matter more as R grows. Address size is reduced from 20 to 10 to double R on
   PenDigits and Letter without touching the data, testing that prediction directly.

Both are reported on the COST axis as well as on accuracy: at a fixed RAM budget the
methods retain different amounts of memory, because RAM nodes differ in size, so accuracy
alone does not settle which selection is preferable.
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

T = 20
ENCODING = "uniform"          # largest headroom, so differences are detectable
RESPONSE, BLEACH = "binary", 1
ALPHA, LAM = 3.0, 1.5
BETAS = (0.0, 0.2, 0.5, 1.0, 2.0)   # 0.0 isolates the pure-utility objective
ADDRESS_SIZES = (20, 10)             # 10 doubles R on the 16-feature datasets
KAPPAS = (0.6, 0.8)                  # the established operating range
SEEDS = tuple(range(1, 11))
DATASETS = ("PenDigits", "LetterRecognition", "Satimage")
NUM_READS, NUM_SWEEPS = 500, 2000
OUT = Path(__file__).resolve().parent


def _solve(U_c, R, beta, k, seed, n_rams):
    Q = build_qubo_matrix(U_c, R, ALPHA, beta, LAM, k)
    s = neal.SimulatedAnnealingSampler().sample_qubo(
        Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, seed=int(seed))
    b = s.first.sample
    return np.array([b[i] for i in range(n_rams)], dtype=np.int8)


def run_cell(dataset, address_size, seeds=SEEDS, verbose=True):
    path = OUT / f"partial_{dataset}_a{address_size}.csv"
    if path.exists():
        if verbose:
            print(f"  [{dataset} a={address_size}] checkpoint reaproveitado", flush=True)
        return pd.read_csv(path)

    data = load_tabular_splits(dataset, T=T, method=ENCODING)
    Xtr, ytr = data["B_train"], data["y_train"]
    Xval, yval = data["B_val"], data["y_val"]
    Xte, yte = data["B_test"], data["y_test"]
    n_classes = data["n_classes"]

    rows = []
    for seed in seeds:
        model = WiSARD(input_size=Xtr.shape[1], address_size=address_size,
                       seed=int(seed), n_classes=n_classes,
                       response=RESPONSE, bleach=BLEACH)
        model.fit(Xtr, ytr)
        n_rams = model.n_rams
        sizes = ram_memory_sizes(model, n_classes, n_rams)
        total = int(sizes.sum())
        acc_full = float(np.mean(model.predict(Xte) == yte))

        A = build_activation_tensor(model, Xval)
        U = compute_margin_utility(A, yval)
        Rmat = compute_redundancy_matrix(A)

        for kappa in KAPPAS:
            k = int(np.floor(kappa * n_rams))

            w_top = np.zeros((n_classes, n_rams), dtype=np.int8)
            for c in range(n_classes):
                w_top[c, np.argsort(-U[c])[:k]] = 1
            w_rand = random_baseline_weights(n_classes, n_rams, kappa, seed=int(seed))

            base = dict(dataset=dataset, address_size=address_size, n_rams=n_rams,
                        seed=seed, kappa=kappa, acc_full=acc_full, total_entries=total)
            for name, w in (("topk", w_top), ("random", w_rand)):
                rows.append({**base, "method": name, "beta": np.nan,
                             "accuracy": float(np.mean(predict_sparse(model, Xte, w, verbose=False) == yte)),
                             "entries": int((w * sizes).sum())})

            for beta in BETAS:
                w = np.zeros((n_classes, n_rams), dtype=np.int8)
                t0 = time.time()
                for c in range(n_classes):
                    w[c] = _solve(U[c], Rmat, beta, k, seed, n_rams)
                rows.append({**base, "method": "qubo", "beta": beta,
                             "accuracy": float(np.mean(predict_sparse(model, Xte, w, verbose=False) == yte)),
                             "entries": int((w * sizes).sum()),
                             "solve_s": time.time() - t0})
        if verbose:
            print(f"  [{dataset} a={address_size}] seed {seed}: R={n_rams}, "
                  f"full {acc_full:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def main():
    frames = []
    for a in ADDRESS_SIZES:
        for ds in DATASETS:
            print(f"=== {ds}, address_size={a} ===", flush=True)
            frames.append(run_cell(ds, a))
    df = pd.concat(frames, ignore_index=True)
    df["mem"] = df.entries / df.total_entries
    df.to_csv(OUT / "beta_sweep_detailed.csv", index=False)

    print("\n" + "=" * 92)
    print("BETA SWEEP: accuracy and memory vs the two baselines")
    print("=" * 92)
    for a in ADDRESS_SIZES:
        sub = df[df.address_size == a]
        print(f"\n--- address_size = {a} (R = "
              f"{sorted(sub.n_rams.unique())}) ---")
        print(f"{'dataset':<18}{'k':>5}{'beta':>6}{'acc':>9}{'vs rand':>9}"
              f"{'vs topk':>9}{'mem':>8}{'mem topk':>10}")
        print("-" * 76)
        for (ds, kp), g in sub.groupby(["dataset", "kappa"]):
            ar = g[g.method == "random"].accuracy.mean()
            at = g[g.method == "topk"].accuracy.mean()
            mt = g[g.method == "topk"].mem.mean()
            for beta in BETAS:
                q = g[(g.method == "qubo") & (g.beta == beta)]
                if q.empty:
                    continue
                print(f"{ds:<18}{kp:>5}{beta:>6.1f}{q.accuracy.mean():>9.4f}"
                      f"{q.accuracy.mean()-ar:>+9.4f}{q.accuracy.mean()-at:>+9.4f}"
                      f"{q.mem.mean():>8.1%}{mt:>10.1%}")
    return df


if __name__ == "__main__":
    main()
