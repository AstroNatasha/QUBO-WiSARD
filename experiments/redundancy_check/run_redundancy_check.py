"""Does the pairwise term actually select less redundant RAM nodes?

The redundancy term is the only reason the objective is quadratic rather than a sort.
Everything else in the paper measures its downstream effect on accuracy, which confounds
two things: whether the term does what it is designed to do, and whether doing that
happens to help on a given dataset.

This separates them. For a selected set S of RAM nodes we measure

    rho_bar(S) = mean pairwise redundancy among the nodes IN S   (lower is better)
    U_bar(S)   = mean discriminative utility of the nodes in S   (higher is better)

and compare the QUBO selection against greedy top-k (which maximises U_bar while
ignoring rho entirely) and against random selection. If the pairwise term works, the
QUBO should reach a lower rho_bar than top-k at comparable U_bar: an equally useful but
more complementary set.

This is a direct check of the mechanism and does not depend on accuracy at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import neal  # noqa: E402

from encoding import load_tabular_splits  # noqa: E402
from qubo_wizard.activation import build_activation_tensor  # noqa: E402
from qubo_wizard.inference import random_baseline_weights  # noqa: E402
from qubo_wizard.qubo import build_qubo_matrix  # noqa: E402
from qubo_wizard.redundancy import compute_redundancy_matrix  # noqa: E402
from qubo_wizard.utility import compute_margin_utility  # noqa: E402
from qubo_wizard.wisard import WiSARD  # noqa: E402

T, ADDRESS_SIZE, ENCODING = 20, 20, "uniform"
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
KAPPAS = (0.6, 0.8, 0.9)
SEEDS = tuple(range(1, 11))
DATASETS = ("PenDigits", "LetterRecognition", "Satimage")
OUT = Path(__file__).resolve().parent


def intra_set_redundancy(w, R):
    """Mean pairwise redundancy among the selected nodes."""
    idx = np.flatnonzero(w)
    if idx.size < 2:
        return np.nan
    sub = R[np.ix_(idx, idx)]
    return float(sub[np.triu_indices(idx.size, 1)].mean())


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
        model = WiSARD(input_size=data["B_train"].shape[1], address_size=ADDRESS_SIZE,
                       seed=int(seed), n_classes=n_classes, response="binary", bleach=1)
        model.fit(data["B_train"], data["y_train"])
        n_rams = model.n_rams
        A = build_activation_tensor(model, data["B_val"])
        U = compute_margin_utility(A, data["y_val"])
        R = compute_redundancy_matrix(A)

        for kappa in KAPPAS:
            k = int(np.floor(kappa * n_rams))
            w_rand = random_baseline_weights(n_classes, n_rams, kappa, seed=int(seed))
            for c in range(n_classes):
                Q = build_qubo_matrix(U[c], R, ALPHA, BETA, LAM, k)
                b = neal.SimulatedAnnealingSampler().sample_qubo(
                    Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, seed=int(seed)).first.sample
                w_q = np.array([b[i] for i in range(n_rams)], dtype=np.int8)

                w_t = np.zeros(n_rams, dtype=np.int8)
                w_t[np.argsort(-U[c])[:k]] = 1

                for name, w in (("qubo", w_q), ("topk", w_t), ("random", w_rand[c])):
                    sel = np.flatnonzero(w)
                    rows.append(dict(
                        dataset=dataset, seed=seed, kappa=kappa, cls=c, method=name,
                        rho_bar=intra_set_redundancy(w, R),
                        u_bar=float(U[c][sel].mean()) if sel.size else np.nan,
                        n_selected=int(w.sum()), n_rams=n_rams,
                        rho_all=float(R[np.triu_indices(n_rams, 1)].mean()),
                    ))
        if verbose:
            print(f"  [{dataset}] seed {seed} ok", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def main():
    frames = [run_dataset(ds) for ds in DATASETS]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "redundancy_detailed.csv", index=False)

    from scipy.stats import wilcoxon
    g = df.groupby(["dataset", "kappa", "method"]).agg(
        rho=("rho_bar", "mean"), u=("u_bar", "mean"),
        rho_all=("rho_all", "mean")).reset_index()
    g.to_csv(OUT / "redundancy_summary.csv", index=False)

    print("\n" + "=" * 86)
    print("INTRA-SET REDUNDANCY: does the pairwise term pick more complementary sets?")
    print("=" * 86)
    print(f"\n{'dataset':<18}{'k':>5}{'rho QUBO':>10}{'rho topk':>10}{'delta':>10}"
          f"{'p':>9}{'U QUBO':>9}{'U topk':>9}")
    print("-" * 80)
    for (ds, kp), s in df.groupby(["dataset", "kappa"]):
        q = s[s.method == "qubo"].sort_values(["seed", "cls"])
        t = s[s.method == "topk"].sort_values(["seed", "cls"])
        rq, rt = q.rho_bar.values, t.rho_bar.values
        n = min(len(rq), len(rt))
        p = wilcoxon(rq[:n], rt[:n]).pvalue if np.any(rq[:n] - rt[:n]) else 1.0
        st = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        print(f"{ds:<18}{kp:>5}{rq.mean():>10.4f}{rt.mean():>10.4f}"
              f"{(rq[:n]-rt[:n]).mean():>+10.4f}{p:>8.4f}{st:<3}"
              f"{q.u_bar.mean():>8.4f}{t.u_bar.mean():>9.4f}")
    return df


if __name__ == "__main__":
    main()
