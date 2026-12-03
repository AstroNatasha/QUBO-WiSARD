"""Cardinality vs memory-knapsack constraint, at matched memory budget.

Reuses the published pipeline unchanged (WiSARD, activation tensor, margin utility,
Pearson redundancy, simulated annealing) and swaps only the constraint term, so any
difference is attributable to the constraint and not to the rest of the method.

Protocol follows experiments/tabular_T20_a20: gaussian thermometer T=20,
address_size=20, binary response, bleach=1, sparse backend, stratified split seed 42.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "src"), str(_ROOT / "experiments" / "memory_knapsack")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import neal  # noqa: E402

from encoding import load_tabular_splits  # noqa: E402
from knapsack_qubo import (  # noqa: E402
    build_knapsack_qubo, memory_used, normalize_sizes, ram_memory_sizes,
)
from qubo_wizard.activation import build_activation_tensor  # noqa: E402
from qubo_wizard.inference import predict_sparse, random_baseline_weights  # noqa: E402
from qubo_wizard.qubo import build_qubo_matrix  # noqa: E402
from qubo_wizard.redundancy import compute_redundancy_matrix  # noqa: E402
from qubo_wizard.utility import compute_margin_utility  # noqa: E402
from qubo_wizard.wisard import WiSARD  # noqa: E402

T, ADDRESS_SIZE = 20, 20
ENCODING = "gaussian"
RESPONSE, BLEACH = "binary", 1
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
KAPPAS = (0.6, 0.8, 0.9)
# Budgets swept to trace the accuracy-vs-memory frontier.
BUDGETS = lambda R: [b for b in range(2, R) if b % 2 == 0] or [max(1, R // 2)]
SEEDS = (1, 2, 3, 4, 5)
DATASETS = ("PenDigits", "LetterRecognition", "Satimage")


def _solve(Q, seed):
    sampler = neal.SimulatedAnnealingSampler()
    ss = sampler.sample_qubo(Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, seed=int(seed))
    best = ss.first.sample
    return np.array([best[i] for i in range(max(best) + 1)], dtype=np.int8)


def run_dataset(dataset, seeds=SEEDS, verbose=True):
    data = load_tabular_splits(dataset, T=T, method=ENCODING)
    Xtr, ytr = data["B_train"], data["y_train"]
    Xval, yval = data["B_val"], data["y_val"]
    Xte, yte = data["B_test"], data["y_test"]
    n_classes = data["n_classes"]

    rows = []
    for seed in seeds:
        model = WiSARD(input_size=Xtr.shape[1], address_size=ADDRESS_SIZE, seed=int(seed),
                       n_classes=n_classes, response=RESPONSE, bleach=BLEACH)
        model.fit(Xtr, ytr)
        n_rams = model.n_rams

        A = build_activation_tensor(model, Xval)
        U = compute_margin_utility(A, yval)
        Rmat = compute_redundancy_matrix(A)
        sizes = ram_memory_sizes(model, n_classes, n_rams)      # raw entries
        total_mem = int(sizes.sum())

        acc_full = float(np.mean(model.predict(Xte) == yte))

        # Sweep the budget instead of pinning one kappa. Compression methods are
        # compared by their accuracy-vs-cost frontier, and sweeping sidesteps the
        # problem that a soft penalty does not land exactly on its target budget:
        # each method is simply plotted where it actually lands.
        for k in BUDGETS(n_rams):
            kappa = k / n_rams

            w_card = np.zeros((n_classes, n_rams), dtype=np.int8)
            w_knap = np.zeros((n_classes, n_rams), dtype=np.int8)
            for c in range(n_classes):
                w_card[c] = _solve(build_qubo_matrix(U[c], Rmat, ALPHA, BETA, LAM, k), seed)
                m_norm = normalize_sizes(sizes[c])
                # Budget k on the mean-1 scale: "k average-sized RAMs worth of memory".
                w_knap[c] = _solve(
                    build_knapsack_qubo(U[c], Rmat, ALPHA, BETA, LAM, m_norm, k), seed)

            w_rand = random_baseline_weights(n_classes, n_rams, kappa, seed=int(seed))

            for name, w in (("cardinality", w_card), ("knapsack", w_knap),
                            ("random", w_rand)):
                acc = float(np.mean(predict_sparse(model, Xte, w, verbose=False) == yte))
                mem = memory_used(w, sizes)
                rows.append({
                    "dataset": dataset, "seed": seed, "kappa": kappa, "method": name,
                    "accuracy": acc, "acc_full": acc_full,
                    "memory_entries": mem, "memory_frac": mem / total_mem,
                    "rams_kept": float(np.asarray(w).sum() / n_classes),
                    "n_rams": n_rams, "total_memory": total_mem,
                })
        if verbose:
            print(f"  [{dataset}] seed {seed} done (full acc {acc_full:.4f})")
    return rows


def summarize(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    g = df.groupby(["dataset", "kappa", "method"]).agg(
        acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        mem=("memory_frac", "mean"), rams=("rams_kept", "mean"),
    ).reset_index()
    return df, g


def main():
    all_rows = []
    for ds in DATASETS:
        print(f"\n=== {ds} ===")
        t = time.time()
        all_rows += run_dataset(ds)
        print(f"  ({time.time() - t:.0f}s)")

    df, g = summarize(all_rows)
    out = Path(__file__).resolve().parent
    df.to_csv(out / "knapsack_detailed.csv", index=False)
    g.to_csv(out / "knapsack_summary.csv", index=False)

    print("\n" + "=" * 82)
    print("CARDINALITY vs MEMORY-KNAPSACK  (same alpha/beta/lambda, same solver)")
    print("=" * 82)
    print(f"\n{'dataset':<18}{'kappa':>6}{'method':>13}{'accuracy':>11}{'memory':>9}{'RAMs':>7}")
    print("-" * 66)
    for _, r in g.iterrows():
        print(f"{r['dataset']:<18}{r['kappa']:>6}{r['method']:>13}"
              f"{r['acc']:>11.4f}{r['mem']:>8.1%}{r['rams']:>7.1f}")

    print("\n--- accuracy per byte: knapsack minus cardinality ---")
    # Budgets are swept as RAM counts, so the resulting kappa grid differs between
    # datasets with different R (16 for PenDigits/Letter, 36 for Satimage). Iterate
    # over the kappas each dataset actually has rather than over the global union.
    for ds in g.dataset.unique():
        for kp in sorted(g[g.dataset == ds].kappa.unique()):
            sub = g[(g.dataset == ds) & (g.kappa == kp)]
            c_rows = sub[sub.method == "cardinality"]
            k_rows = sub[sub.method == "knapsack"]
            if c_rows.empty or k_rows.empty:
                continue
            c = c_rows.iloc[0]
            kn = k_rows.iloc[0]
            print(f"  {ds:<18} k={kp}: acc {kn['acc'] - c['acc']:+.4f} "
                  f"at memory {kn['mem'] - c['mem']:+.1%} "
                  f"({'better' if kn['acc'] > c['acc'] and kn['mem'] <= c['mem'] + 1e-9 else 'see table'})")
    return df, g


if __name__ == "__main__":
    main()
