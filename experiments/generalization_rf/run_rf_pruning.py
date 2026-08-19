"""Does the QUBO-WiSARD methodology transfer to another ML model?

Reviewer question: "can the methodology be applied to other ML methods, and how?"

The method needs exactly three things from a model:

  1. it must decompose into DISCRETE, INDEPENDENTLY EVALUABLE units that can be
     removed without retraining;
  2. each unit must admit a per-unit DISCRIMINATIVE UTILITY score;
  3. pairs of units must admit a REDUNDANCY score.

WiSARD supplies these as RAM nodes, activation margin, and activation correlation.
A random forest supplies exactly the same three things as trees, per-tree margin, and
prediction correlation. Nothing else in the formulation changes: the objective is the
same, the penalty is the same, the solver is the same.

    E(w) = -alpha * sum_t U_t w_t
           +beta  * sum_{t<s} rho_{t,s} w_t w_s
           +lambda * ( sum_t w_t - k )^2

One structural simplification: a forest has no per-class discriminator, so there is a
single QUBO over trees rather than one QUBO per class.

Baselines, both at the identical budget k:
  random  : keep k trees uniformly at random (the analogue of random RAM selection)
  top-k   : keep the k highest-utility trees (greedy, ignores redundancy) - this is the
            baseline that tells us whether the QUBO's pairwise term earns its place
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import neal  # noqa: E402

from encoding import DATASETS  # noqa: E402
from qubo_wizard.qubo import build_qubo_matrix  # noqa: E402

ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
N_TREES = 64
KAPPAS = (0.6, 0.8, 0.9)
SEEDS = (1, 2, 3, 4, 5)


def load_raw(dataset):
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    oml, version = DATASETS[dataset]
    d = fetch_openml(oml, version=version, as_frame=False, parser="liac-arff")
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.25, random_state=42,
                                              stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tv, y_tv, test_size=0.2,
                                                random_state=42, stratify=y_tv)
    return X_tr, y_tr, X_val, y_val, X_te, y_te


def tree_utility_and_redundancy(forest, X_val, y_val):
    """Per-tree margin utility and pairwise prediction redundancy.

    Utility mirrors compute_margin_utility: how much more probability a tree puts on
    the true class than on the best competing class, averaged over the validation set,
    then min-max normalised to [0, 1].

    Redundancy mirrors compute_redundancy_matrix: absolute Pearson correlation between
    trees, here over their per-sample correctness profiles.
    """
    n_val = len(y_val)
    n_trees = len(forest.estimators_)
    probs = np.stack([t.predict_proba(X_val) for t in forest.estimators_])  # [T, n, C]

    true_p = probs[:, np.arange(n_val), y_val]
    masked = probs.copy()
    masked[:, np.arange(n_val), y_val] = -np.inf
    best_other = masked.max(axis=2)
    margin = (true_p - best_other).mean(axis=1)

    lo, hi = margin.min(), margin.max()
    U = (margin - lo) / (hi - lo) if hi > lo else np.ones(n_trees)

    correct = (probs.argmax(axis=2) == y_val[None, :]).astype(float)  # [T, n]
    correct = correct - correct.mean(axis=1, keepdims=True)
    sd = correct.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    R = np.abs((correct / sd) @ (correct / sd).T / n_val)
    np.fill_diagonal(R, 0.0)
    return U, R


def predict_subset(forest, X, mask):
    """Average predict_proba over the selected trees only."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return np.zeros(len(X), dtype=int)
    p = np.mean([forest.estimators_[i].predict_proba(X) for i in idx], axis=0)
    return forest.classes_[p.argmax(axis=1)].astype(int)


def run_dataset(dataset, seeds=SEEDS, n_trees=N_TREES, verbose=True):
    from sklearn.ensemble import RandomForestClassifier

    X_tr, y_tr, X_val, y_val, X_te, y_te = load_raw(dataset)
    rows = []
    for seed in seeds:
        rf = RandomForestClassifier(n_estimators=n_trees, random_state=int(seed), n_jobs=-1)
        rf.fit(X_tr, y_tr)
        acc_full = float(np.mean(rf.predict(X_te) == y_te))
        U, R = tree_utility_and_redundancy(rf, X_val, y_val)

        for kappa in KAPPAS:
            k = int(np.floor(kappa * n_trees))
            t0 = time.time()
            Q = build_qubo_matrix(U, R, ALPHA, BETA, LAM, k)
            s = neal.SimulatedAnnealingSampler().sample_qubo(
                Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, seed=int(seed))
            b = s.first.sample
            w_q = np.array([b[i] for i in range(n_trees)], dtype=np.int8)
            opt_time = time.time() - t0

            rng = np.random.default_rng(seed)
            w_r = np.zeros(n_trees, dtype=np.int8)
            w_r[rng.choice(n_trees, size=k, replace=False)] = 1

            w_t = np.zeros(n_trees, dtype=np.int8)
            w_t[np.argsort(-U)[:k]] = 1

            entry = {"dataset": dataset, "seed": seed, "kappa": kappa, "k": k,
                     "n_trees": n_trees, "acc_full": acc_full, "opt_time_s": opt_time}
            for name, w in (("qubo", w_q), ("random", w_r), ("topk", w_t)):
                entry[f"acc_{name}"] = float(np.mean(predict_subset(rf, X_te, w) == y_te))
                entry[f"kept_{name}"] = int(w.sum())
            rows.append(entry)
        if verbose:
            print(f"  [{dataset}] seed {seed}: full {acc_full:.4f}")
    return rows


def summarize(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    df["gain_vs_random"] = df.acc_qubo - df.acc_random
    df["gain_vs_topk"] = df.acc_qubo - df.acc_topk
    df["headroom"] = df.acc_full - df.acc_random
    df["captured"] = np.where(df.headroom > 1e-9, df.gain_vs_random / df.headroom, np.nan)
    g = df.groupby(["dataset", "kappa"]).agg(
        full=("acc_full", "mean"), qubo=("acc_qubo", "mean"),
        random=("acc_random", "mean"), topk=("acc_topk", "mean"),
        gain=("gain_vs_random", "mean"), vs_topk=("gain_vs_topk", "mean"),
        captured=("captured", "mean"), wins=("gain_vs_random", lambda s: int((s > 0).sum())),
        n=("gain_vs_random", "size"), opt_s=("opt_time_s", "mean"),
    ).reset_index()
    return df, g


def main(datasets=("PenDigits", "LetterRecognition", "Satimage")):
    rows = []
    for ds in datasets:
        print(f"\n=== {ds} ===")
        rows += run_dataset(ds)
    df, g = summarize(rows)
    out = Path(__file__).resolve().parent
    df.to_csv(out / "rf_detailed.csv", index=False)
    g.to_csv(out / "rf_summary.csv", index=False)

    print("\n" + "=" * 92)
    print(f"QUBO ENSEMBLE PRUNING ON RANDOM FORESTS ({N_TREES} trees, same objective/solver)")
    print("=" * 92)
    print(f"\n{'dataset':<18}{'k':>5}{'Full':>8}{'QUBO':>8}{'Rand':>8}{'top-k':>8}"
          f"{'gain':>9}{'vs top-k':>10}{'captured':>10}{'wins':>7}")
    print("-" * 92)
    for _, r in g.iterrows():
        print(f"{r['dataset']:<18}{r['kappa']:>5}{r['full']:>8.4f}{r['qubo']:>8.4f}"
              f"{r['random']:>8.4f}{r['topk']:>8.4f}{r['gain']:>+9.4f}"
              f"{r['vs_topk']:>+10.4f}{r['captured']:>9.0%}{r['wins']:>4}/{int(r['n'])}")
    print(f"\nmean gain vs random : {g.gain.mean():+.4f}")
    print(f"mean gain vs top-k  : {g.vs_topk.mean():+.4f}   "
          f"(positive => the pairwise redundancy term earns its place)")
    print(f"mean headroom captured: {g.captured.mean():.1%}")
    return df, g


if __name__ == "__main__":
    main()
