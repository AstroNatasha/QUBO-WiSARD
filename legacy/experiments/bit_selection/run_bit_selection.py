"""The same QUBO, applied one stage earlier: selecting input bits instead of RAM nodes.

Section~\\ref{sec:mechanism} argues that the pairwise term pays where the units being
selected are mutually redundant, and that its advantage over a ranking is predictable
from the mean redundancy present. Input bits are the sharpest available test of that
prediction, for two reasons.

First, the three ingredients exist unchanged: each bit has a discriminative utility
(mutual information with the label), each pair has a redundancy (correlation across the
training set), and the budget is how many bits to keep. The identical `build_qubo_matrix`
is reused with no modification.

Second, thermometer bits are far more redundant than RAM nodes. Consecutive bits of one
feature are near-monotone transformations of each other, so their correlation approaches
one, whereas the mean inter-RAM redundancy measured in this paper is only about 0.22 to
0.33. If the prediction is right, this is where the quadratic term should matter most.

There is direct evidence that a ranking fails here: selecting bits by marginal mutual
information alone concentrates the choice on a handful of features, because the top-scoring
bits are all near-duplicates of one another. The redundancy term is precisely what a
ranking lacks to avoid that.

Bit selection is global rather than per class (all discriminators read the same input),
so this is a single QUBO rather than one per class.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import neal  # noqa: E402

from encoding import load_tabular_splits  # noqa: E402
from qubo import encode_labels, subset_utility  # noqa: E402
from qubo_wizard.qubo import build_qubo_matrix  # noqa: E402
from wisard import CountWiSARD, random_partition  # noqa: E402

T, ADDRESS_SIZE, ENCODING = 20, 20, "uniform"
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 200, 1000     # 320 variables; lighter budget than the RAM QUBOs
KEEP_RAMS = (8, 12)                    # bits kept = KEEP_RAMS * ADDRESS_SIZE
SEEDS = tuple(range(1, 6))
DATASETS = ("PenDigits", "LetterRecognition", "Satimage")
OUT = Path(__file__).resolve().parent


def bit_utility(B, y):
    """Mutual information between each single bit and the label."""
    classes, y_idx = encode_labels(y)
    return np.array([subset_utility(B, y_idx, (j,), len(classes))
                     for j in range(B.shape[1])])


def bit_redundancy(B):
    """Absolute Pearson correlation between bit columns, zero diagonal."""
    X = np.asarray(B, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    C = np.abs((X / sd).T @ (X / sd) / X.shape[0])
    np.fill_diagonal(C, 0.0)
    return C


def intra(sel, R):
    idx = np.flatnonzero(sel)
    if idx.size < 2:
        return np.nan
    sub = R[np.ix_(idx, idx)]
    return float(sub[np.triu_indices(idx.size, 1)].mean())


def evaluate(sel_bits, B_tr, y_tr, B_te, y_te, seed):
    """Train a WiSARD on the selected bits with a random tuple assignment."""
    idx = np.flatnonzero(sel_bits)
    n = idx.size
    n_rams = n // ADDRESS_SIZE
    rng = np.random.default_rng(seed)
    part = random_partition(n, n_rams, ADDRESS_SIZE, rng)
    m = CountWiSARD(part, ADDRESS_SIZE, mode="binary", backend="sparse")
    m.fit(B_tr[:, idx], y_tr)
    return float(np.mean(m.predict(B_te[:, idx]) == y_te))


def run_dataset(dataset, seeds=SEEDS, verbose=True):
    path = OUT / f"partial_{dataset}.csv"
    if path.exists():
        if verbose:
            print(f"  [{dataset}] checkpoint reaproveitado", flush=True)
        return pd.read_csv(path)

    data = load_tabular_splits(dataset, T=T, method=ENCODING)
    B_tr, y_tr = data["B_train"], data["y_train"]
    B_te, y_te = data["B_test"], data["y_test"]
    d_eff = B_tr.shape[1]

    U = bit_utility(B_tr, y_tr)
    U = (U - U.min()) / (U.max() - U.min()) if U.max() > U.min() else np.ones_like(U)
    R = bit_redundancy(B_tr)
    rho_all = float(R[np.triu_indices(d_eff, 1)].mean())
    if verbose:
        print(f"  [{dataset}] d_eff={d_eff}, mean bit redundancy={rho_all:.4f}", flush=True)

    rows = []
    for n_rams in KEEP_RAMS:
        k = n_rams * ADDRESS_SIZE
        if k >= d_eff:
            continue
        t0 = time.time()
        Q = build_qubo_matrix(U, R, ALPHA, BETA, LAM, k)
        b = neal.SimulatedAnnealingSampler().sample_qubo(
            Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, seed=1).first.sample
        w_q = np.array([b[i] for i in range(d_eff)], dtype=np.int8)
        solve_s = time.time() - t0

        # The QUBO uses a soft penalty, so it need not land exactly on k bits. The
        # baselines are given whatever count it actually selected, so the comparison
        # is at a matched budget.
        k_eff = int(w_q.sum())
        k_eff -= k_eff % ADDRESS_SIZE
        if k_eff < ADDRESS_SIZE:
            continue
        keep = np.flatnonzero(w_q)[np.argsort(-U[np.flatnonzero(w_q)])][:k_eff]
        w_q = np.zeros(d_eff, dtype=np.int8); w_q[keep] = 1

        w_t = np.zeros(d_eff, dtype=np.int8)
        w_t[np.argsort(-U)[:k_eff]] = 1

        for seed in seeds:
            rng = np.random.default_rng(seed)
            w_r = np.zeros(d_eff, dtype=np.int8)
            w_r[rng.choice(d_eff, size=k_eff, replace=False)] = 1
            for name, w in (("qubo", w_q), ("topk", w_t), ("random", w_r)):
                feats = len({int(i) // T for i in np.flatnonzero(w)})
                rows.append(dict(
                    dataset=dataset, seed=seed, n_bits=k_eff, n_rams=k_eff // ADDRESS_SIZE,
                    method=name, accuracy=evaluate(w, B_tr, y_tr, B_te, y_te, seed),
                    rho_sel=intra(w, R), u_sel=float(U[np.flatnonzero(w)].mean()),
                    n_features_covered=feats, d_eff=d_eff, rho_all=rho_all,
                    solve_s=solve_s if name == "qubo" else np.nan))
        if verbose:
            print(f"  [{dataset}] {k_eff} bits ({k_eff//ADDRESS_SIZE} RAMs), "
                  f"solve {solve_s:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def main():
    df = pd.concat([run_dataset(ds) for ds in DATASETS], ignore_index=True)
    df.to_csv(OUT / "bit_selection_detailed.csv", index=False)

    print("\n" + "=" * 88)
    print("QUBO BIT SELECTION vs RANKING vs RANDOM")
    print("=" * 88)
    print(f"\n{'dataset':<18}{'bits':>6}{'method':>9}{'accuracy':>10}{'rho sel':>10}"
          f"{'U sel':>8}{'features':>10}")
    print("-" * 74)
    for (ds, nb), g in df.groupby(["dataset", "n_bits"]):
        for name in ("qubo", "topk", "random"):
            s = g[g.method == name]
            if s.empty:
                continue
            print(f"{ds if name=='qubo' else '':<18}{nb if name=='qubo' else '':>6}"
                  f"{name:>9}{s.accuracy.mean():>10.4f}{s.rho_sel.mean():>10.4f}"
                  f"{s.u_sel.mean():>8.4f}{s.n_features_covered.mean():>10.1f}")
        print()
    q = df[df.method == "qubo"].accuracy.mean()
    t = df[df.method == "topk"].accuracy.mean()
    r = df[df.method == "random"].accuracy.mean()
    print(f"media: QUBO {q:.4f} | top-k {t:.4f} | random {r:.4f}")
    print(f"QUBO - top-k  : {q-t:+.4f}")
    print(f"QUBO - random : {q-r:+.4f}")
    return df


if __name__ == "__main__":
    main()
