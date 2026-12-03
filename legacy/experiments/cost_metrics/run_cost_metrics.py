"""Cost-side metrics for QUBO-WiSARD: memory, inference time, and headroom captured.

The published tables lead with the accuracy gain over random selection, which under the
recommended Gaussian encoding is as small as +0.0006 and invites the reading that the
method does nothing. That framing understates what the method is for. The resource it
saves is memory and inference time, and the accuracy comparison against random is made
at FIXED cost, so cost is the constant and accuracy is the only free variable.

This script measures the three quantities the current tables are missing:

  memory      stored (address, count) entries actually retained, not RAM count. Under
              the sparse backend these differ: RAM nodes are not equal in size.
  inference   wall-clock prediction time for full vs selected models.
  headroom    (QUBO - Random) / (Full - Random). The raw gain varies 86x across cells
              while the fraction of available headroom captured varies far less, so it
              separates "the method is inconsistent" from "the headroom is".

Protocol matches experiments/tabular_T20_a20 (gaussian thermometer T=20, a=20, binary
response, bleach=1, sparse backend, split seed 42).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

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
RESPONSE, BLEACH = "binary", 1
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
KAPPAS = (0.6, 0.8, 0.9)
DATASETS = ("PenDigits", "LetterRecognition", "Satimage")

# Bytes per stored entry: uint32 address key + uint16 count, as the sparse backend holds.
BYTES_PER_ENTRY = 6


def _timed_predict(fn, *args, repeats=3, **kwargs):
    """Median of `repeats` runs, to blunt scheduler noise."""
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def run_dataset(dataset, seeds=(1, 2, 3, 4, 5), verbose=True):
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

        sizes = ram_memory_sizes(model, n_classes, n_rams)
        total_entries = int(sizes.sum())
        dense_entries = n_classes * n_rams * (1 << ADDRESS_SIZE)

        yhat_full, t_full = _timed_predict(model.predict, Xte)
        acc_full = float(np.mean(yhat_full == yte))

        A = build_activation_tensor(model, Xval)
        U = compute_margin_utility(A, yval)
        Rmat = compute_redundancy_matrix(A)

        for kappa in KAPPAS:
            k = int(np.floor(kappa * n_rams))
            w_q = np.zeros((n_classes, n_rams), dtype=np.int8)
            for c in range(n_classes):
                Q = build_qubo_matrix(U[c], Rmat, ALPHA, BETA, LAM, k)
                s = neal.SimulatedAnnealingSampler().sample_qubo(
                    Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, seed=int(seed))
                b = s.first.sample
                w_q[c] = np.array([b[i] for i in range(n_rams)], dtype=np.int8)
            w_r = random_baseline_weights(n_classes, n_rams, kappa, seed=int(seed))

            # Greedy top-k by utility, ignoring redundancy entirely. This is the
            # baseline that decides whether the QUBO's PAIRWISE term earns its place:
            # if sorting by utility matches the QUBO, the quadratic formulation is
            # unnecessary and an O(R log R) sort would do. The published tables compare
            # only against random, which does not test this.
            w_t = np.zeros((n_classes, n_rams), dtype=np.int8)
            for c in range(n_classes):
                w_t[c, np.argsort(-U[c])[:k]] = 1

            entry = {"dataset": dataset, "seed": seed, "kappa": kappa,
                     "acc_full": acc_full, "t_full_s": t_full,
                     "total_entries": total_entries, "dense_entries": dense_entries,
                     "n_rams": n_rams}
            for name, w in (("qubo", w_q), ("random", w_r), ("topk", w_t)):
                yhat, t = _timed_predict(predict_sparse, model, Xte, w, verbose=False)
                entry[f"acc_{name}"] = float(np.mean(yhat == yte))
                entry[f"entries_{name}"] = int((w * sizes).sum())
                entry[f"t_{name}_s"] = t
                entry[f"rams_{name}"] = float(w.sum() / n_classes)
            rows.append(entry)
        if verbose:
            print(f"  [{dataset}] seed {seed}: full acc {acc_full:.4f}, "
                  f"{total_entries:,} entries ({total_entries*BYTES_PER_ENTRY/1024:.1f} KiB)")
    return rows


def summarize(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    df["mem_frac_qubo"] = df.entries_qubo / df.total_entries
    df["mem_frac_random"] = df.entries_random / df.total_entries
    df["speedup_qubo"] = df.t_full_s / df.t_qubo_s
    df["speedup_random"] = df.t_full_s / df.t_random_s
    df["headroom"] = df.acc_full - df.acc_random
    df["gain"] = df.acc_qubo - df.acc_random
    df["gain_vs_topk"] = df.acc_qubo - df.acc_topk
    df["captured"] = np.where(df.headroom > 1e-9, df.gain / df.headroom, np.nan)
    df["sparse_ratio"] = df.dense_entries / df.total_entries
    g = df.groupby(["dataset", "kappa"]).agg(
        acc_full=("acc_full", "mean"), acc_qubo=("acc_qubo", "mean"),
        acc_random=("acc_random", "mean"), acc_topk=("acc_topk", "mean"),
        gain=("gain", "mean"), vs_topk=("gain_vs_topk", "mean"),
        topk_wins=("gain_vs_topk", lambda s: int((s > 0).sum())),
        n_seeds=("gain_vs_topk", "size"),
        captured=("captured", "mean"), mem=("mem_frac_qubo", "mean"),
        speedup=("speedup_qubo", "mean"), kib=("entries_qubo", lambda s: s.mean() * BYTES_PER_ENTRY / 1024),
        sparse_ratio=("sparse_ratio", "mean"),
    ).reset_index()
    return df, g


def latex_table(g):
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Cost-side view of QUBO-WiSARD (Gaussian thermometer $T{=}20$, $a{=}20$,"
        r" 5 seeds). Memory is the fraction of stored sparse entries retained, not the"
        r" fraction of RAM nodes. \emph{Captured} is $(\mathrm{QUBO}-\mathrm{Random})/"
        r"(\mathrm{Full}-\mathrm{Random})$: the share of the available headroom the"
        r" optimizer recovers at fixed cost.}",
        r"\label{tab:cost-view}",
        r"\begin{tabular}{lr rrr rrr}", r"\toprule",
        r"Dataset & $\kappa$ & Full & QUBO & Rand & Mem. & Speedup & Captured \\",
        r"\midrule",
    ]
    for ds in g.dataset.unique():
        sub = g[g.dataset == ds]
        for i, (_, r) in enumerate(sub.iterrows()):
            name = ds if i == 0 else ""
            lines.append(
                f"{name} & {r['kappa']:.1f} & {r['acc_full']:.4f} & {r['acc_qubo']:.4f} & "
                f"{r['acc_random']:.4f} & {r['mem']:.1%} & {r['speedup']:.2f}$\\times$ & "
                f"{r['captured']:.0%} \\\\".replace("%", r"\%"))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    rows = []
    for ds in DATASETS:
        print(f"\n=== {ds} ===")
        rows += run_dataset(ds)
    df, g = summarize(rows)
    out = Path(__file__).resolve().parent
    df.to_csv(out / "cost_detailed.csv", index=False)
    g.to_csv(out / "cost_summary.csv", index=False)
    (out / "cost_table.tex").write_text(latex_table(g) + "\n")

    print("\n" + "=" * 88)
    print("COST-SIDE VIEW")
    print("=" * 88)
    print(f"\n{'dataset':<18}{'k':>5}{'Full':>8}{'QUBO':>8}{'Rand':>8}"
          f"{'memory':>9}{'speedup':>9}{'captured':>10}{'KiB':>9}")
    print("-" * 84)
    for _, r in g.iterrows():
        print(f"{r['dataset']:<18}{r['kappa']:>5}{r['acc_full']:>8.4f}{r['acc_qubo']:>8.4f}"
              f"{r['acc_random']:>8.4f}{r['mem']:>8.1%}{r['speedup']:>8.2f}x"
              f"{r['captured']:>9.0%}{r['kib']:>9.1f}")
    print(f"\n{'dataset':<18}{'k':>5}{'QUBO':>9}{'top-k':>9}{'QUBO - top-k':>15}{'wins':>8}")
    print("-" * 64)
    for _, r in g.iterrows():
        print(f"{r['dataset']:<18}{r['kappa']:>5}{r['acc_qubo']:>9.4f}{r['acc_topk']:>9.4f}"
              f"{r['vs_topk']:>+15.4f}{int(r['topk_wins']):>5}/{int(r['n_seeds'])}")
    print(f"\nmean QUBO - top-k: {g.vs_topk.mean():+.4f}  "
          f"(if ~0, the pairwise redundancy term is not earning its place)")
    print(f"\nsparse backend vs dense tables: {g.sparse_ratio.mean():.0f}x smaller")
    print(f"mean headroom captured: {g.captured.mean():.1%} "
          f"(sd {g.captured.std():.1%})")
    return df, g


if __name__ == "__main__":
    main()
