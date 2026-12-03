#!/usr/bin/env python3
"""
Phase 3: does the operating range survive when the nodes become Bloom filters?

The paper's central claim is a prediction, not an average: structural selection
pays in proportion to the headroom h(kappa) = Acc_full - Acc_random(kappa), and a
screening test on h decides in advance whether to run the optimizer. Replacing
exact RAM nodes with Bloom filters perturbs exactly the two quantities the QUBO
reads. False positives make a node fire on addresses it never saw, which raises
its activation on foreign classes and therefore lowers the utility U, and which
creates spurious co-activation between nodes and therefore raises the pairwise
redundancy rho. Both push in the same direction: more for the quadratic term to
exploit.

So this sweeps the filter length m, which sets the false-positive rate, and at
each setting recomputes everything inside the Bloom regime: Full, Random, QUBO
and greedy top-k accuracy, the mean selected redundancy, and the headroom. The
exact backend is included as the m = infinity end of the same sweep so the two
regimes are read on one axis.

Nothing is borrowed from the exact-backend results: a Bloom model is a different
model, so its own Full and Random are the only valid references for it.

Outputs (experiments/bloom_filter/):
    bloom_qubo_detailed.csv, bloom_qubo_summary.csv, bloom_qubo.log
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "experiments" / "tabular_encoding_ablation_T20_a20_seeds30"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qubo_wizard.activation import build_activation_tensor
from qubo_wizard.inference import predict_sparse, random_baseline_weights
from qubo_wizard.qubo import build_qubo_for_all_classes
from qubo_wizard.redundancy import compute_redundancy_matrix
from qubo_wizard.solver import SimulatedAnnealingSolver
from qubo_wizard.utility import compute_margin_utility
from qubo_wizard.wisard import WiSARD
from thermometer_encodings import encode_tabular_thermometer
from bloom_memory import from_exact

# Paper's tabular protocol, unchanged.
T, ADDRESS_SIZE, ENCODING = 20, 20, "gaussian"
RESPONSE, BLEACH = "binary", 1
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS, SOLVER_BASE_SEED = 500, 2000, 1000
TEST_SIZE, VAL_SPLIT, SPLIT_SEED, BATCH = 0.25, 0.2, 42, 512

SEEDS = list(range(1, 11))            # 10 seeds: enough to test the direction
K_RATIOS = [0.2, 0.6, 0.8, 0.9]       # includes the aggressive point
K_HASHES = 4
M_BITS = [512, 1024, 2048, None]      # None = exact backend, the m -> inf end

DATASETS = {"PenDigits": ("pendigits", 1),
            "LetterRecognition": ("letter", 1),
            "Satimage": ("satimage", 1)}

OUT = Path(__file__).resolve().parent
CACHE = _ROOT / "data" / "cache"


def load_splits(oml, ver):
    d = fetch_openml(oml, version=ver, as_frame=False, parser="liac-arff",
                     data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))
    Xtv, Xte, ytv, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                          random_state=SPLIT_SEED, stratify=y)
    Xtr, Xval, ytr, yval = train_test_split(Xtv, ytv, test_size=VAL_SPLIT,
                                            random_state=SPLIT_SEED, stratify=ytv)
    return Xtr, Xval, Xte, ytr, yval, yte


def topk_weights(U, k):
    """Greedy per-class ranking: the beta = 0 special case of the objective."""
    w = np.zeros(U.shape, dtype=np.uint8)
    for c in range(U.shape[0]):
        w[c, np.argsort(-U[c])[:k]] = 1
    return w


def mean_selected_rho(Rm, w):
    """Mean pairwise redundancy inside each selected set, averaged over classes."""
    vals = []
    for c in range(w.shape[0]):
        idx = np.where(w[c])[0]
        if idx.size < 2:
            continue
        sub = Rm[np.ix_(idx, idx)]
        vals.append(sub[np.triu_indices(idx.size, 1)].mean())
    return float(np.mean(vals)) if vals else np.nan


def log(msg, fh):
    print(msg, flush=True)
    fh.write(msg + "\n")
    fh.flush()


def main():
    rows = []
    solver = SimulatedAnnealingSolver(num_reads=NUM_READS, num_sweeps=NUM_SWEEPS)
    t_start = time.perf_counter()

    with (OUT / "bloom_qubo.log").open("w") as fh:
        log("Phase 3 — QUBO selection inside the Bloom regime", fh)
        log(f"{ENCODING} T={T} a={ADDRESS_SIZE} | k={K_HASHES} hashes | "
            f"seeds={len(SEEDS)} | m={M_BITS}\n", fh)

        for name, (oml, ver) in DATASETS.items():
            Xtr_r, Xval_r, Xte_r, ytr, yval, yte = load_splits(oml, ver)
            Xtr = encode_tabular_thermometer(Xtr_r, Xtr_r, T, ENCODING)
            Xval = encode_tabular_thermometer(Xtr_r, Xval_r, T, ENCODING)
            Xte = encode_tabular_thermometer(Xtr_r, Xte_r, T, ENCODING)
            n_classes = int(len(np.unique(ytr)))
            log(f"=== {name} ({n_classes} classes) ===", fh)

            for seed in SEEDS:
                model = WiSARD(input_size=Xtr.shape[1], address_size=ADDRESS_SIZE,
                               seed=seed, response=RESPONSE, bleach=BLEACH)
                model.fit(Xtr, ytr, verbose=False)
                exact = model.memory
                R = model.n_rams

                for m in M_BITS:
                    model.memory = (exact if m is None
                                    else from_exact(exact, ADDRESS_SIZE, m,
                                                    K_HASHES, seed=seed))
                    tag = "exact" if m is None else str(m)

                    acc_full = accuracy_score(
                        yte, model.predict(Xte, batch_size=BATCH, verbose=False))

                    # U and rho are re-estimated inside this regime, never reused.
                    A = build_activation_tensor(model, Xval)
                    U = compute_margin_utility(A, yval, normalize=True)
                    Rm = compute_redundancy_matrix(A, absolute=True)

                    for kr in K_RATIOS:
                        k = max(1, int(kr * R))
                        qubo = build_qubo_for_all_classes(U, Rm, alpha=ALPHA,
                                                          beta=BETA, lam=LAM,
                                                          k_ratio=kr)
                        w = np.zeros((n_classes, R), np.uint8)
                        for c in range(n_classes):
                            w[c] = solver.solve(qubo[c], num_vars=R,
                                                seed=SOLVER_BASE_SEED + c).weights
                        wr = random_baseline_weights(n_classes, R, kr, seed=seed)
                        wt = topk_weights(U, k)

                        acc = {}
                        for lab, ww in (("qubo", w), ("random", wr), ("topk", wt)):
                            acc[lab] = accuracy_score(
                                yte, predict_sparse(model, Xte, ww, BATCH, False))

                        rows.append(dict(
                            dataset=name, seed=seed, backend=tag,
                            m_bits=(np.nan if m is None else m),
                            kappa=kr, R=R, n_classes=n_classes,
                            acc_full=acc_full, acc_qubo=acc["qubo"],
                            acc_random=acc["random"], acc_topk=acc["topk"],
                            headroom=acc_full - acc["random"],
                            gain_vs_random=acc["qubo"] - acc["random"],
                            gain_vs_topk=acc["qubo"] - acc["topk"],
                            rho_all=float(Rm[np.triu_indices(R, 1)].mean()),
                            rho_qubo=mean_selected_rho(Rm, w),
                            rho_topk=mean_selected_rho(Rm, wt),
                            mean_U=float(U.mean()),
                        ))
                    model.memory = exact
                log(f"  seed {seed} done  [{time.perf_counter()-t_start:.0f}s]", fh)

        d = pd.DataFrame(rows)
        d.to_csv(OUT / "bloom_qubo_detailed.csv", index=False)

        s = (d.groupby(["backend", "kappa"])
               .agg(fp_proxy=("m_bits", "mean"),
                    mean_U=("mean_U", "mean"), rho_all=("rho_all", "mean"),
                    rho_qubo=("rho_qubo", "mean"), rho_topk=("rho_topk", "mean"),
                    acc_full=("acc_full", "mean"), headroom=("headroom", "mean"),
                    gain_random=("gain_vs_random", "mean"),
                    gain_topk=("gain_vs_topk", "mean"))
               .reset_index())
        s.to_csv(OUT / "bloom_qubo_summary.csv", index=False)

        order = ["512", "1024", "2048", "exact"]
        s["o"] = s.backend.map({b: i for i, b in enumerate(order)})
        s = s.sort_values(["kappa", "o"]).drop(columns="o")
        log("\n=== per backend and budget (means over datasets and seeds) ===", fh)
        log(s.drop(columns="fp_proxy").round(4).to_string(index=False), fh)

        log("\n=== the prediction: does a noisier node raise rho and the gain? ===", fh)
        g = (d.groupby("backend")
               .agg(mean_U=("mean_U", "mean"), rho_all=("rho_all", "mean"),
                    headroom=("headroom", "mean"),
                    gain_random=("gain_vs_random", "mean"),
                    gain_topk=("gain_vs_topk", "mean"))
               .reindex(order).reset_index())
        log(g.round(4).to_string(index=False), fh)

        log(f"\ntotal {time.perf_counter()-t_start:.0f}s", fh)


if __name__ == "__main__":
    main()
