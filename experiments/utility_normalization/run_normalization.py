#!/usr/bin/env python3
"""Does the normalisation of the utility score change which nodes get culled?

Section 2 of the manuscript states that the per-node contribution score of
Susskind et al. (ESANN 2022) is the same quantity as the utility U_{c,r} used
here, "differing in normalisation". That claim is currently asserted rather than
measured, and it carries weight: the greedy top-k baseline is presented as a
reimplementation of published weightless pruning, so if the two scores rank
nodes differently, top-k stops standing in for that method.

The two candidate scores differ in how the positive and negative sets are
weighted:

    mean : U[c,r] = mean_{y=c} A[.,c,r]  -  mean_{y!=c} A[.,c,r]     (used here)
    sum  : U[c,r] =  sum_{y=c} A[.,c,r]  -   sum_{y!=c} A[.,c,r]     (unit weights)

With n_neg roughly (n_classes - 1) times n_pos, the sum form weights the negative
term far more heavily, and the two are not monotone transforms of each other, so
the induced ranking can differ. Min-max normalisation, which the QUBO applies
before optimising, is monotone within a class and therefore cannot reconcile them.

Two stages, because they cost very different amounts:

  A  ranking only, NO solver. Kendall tau and top-k set overlap between the two
     scores, plus the test accuracy of top-k under each. This is what actually
     tests the Section 2 claim, since that claim is about the ranking.
     Cost: training and inference only, a few minutes.

  B  the QUBO under each utility, to see whether the choice of score survives the
     pairwise term. Cost: roughly one SA solve per class per cell, about 26
     minutes of solver time per utility variant at 30 seeds.

Usage
-----
    python experiments/utility_normalization/run_normalization.py --stage A
    python experiments/utility_normalization/run_normalization.py --stage A --seeds 5
    python experiments/utility_normalization/run_normalization.py --stage AB

Outputs
-------
    normalization_detailed.csv   one row per (dataset, seed, kappa, class-level agg)
    normalization_summary.csv    aggregated per (dataset, kappa)
    report.md                    the verdict in prose
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from encoding import load_tabular_splits  # noqa: E402
from qubo_wizard.activation import build_activation_tensor  # noqa: E402
from qubo_wizard.inference import predict_sparse  # noqa: E402
from qubo_wizard.qubo import build_qubo_matrix  # noqa: E402
from qubo_wizard.redundancy import compute_redundancy_matrix  # noqa: E402
from qubo_wizard.wisard import WiSARD  # noqa: E402

# ---- protocol, identical to the tabular experiments; nothing tuned here ----
T = 20
ADDRESS_SIZE = 20
ENCODING = "gaussian"
RESPONSE = "binary"
BLEACH = 1
KAPPAS = (0.6, 0.8, 0.9)
DATASETS = ("PenDigits", "LetterRecognition", "Satimage")
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
SOLVER_BASE_SEED = 1000
BATCH = 512

OUT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# the two utility variants
# ---------------------------------------------------------------------------

def utility_mean(A: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """U[c,r] = mean over positives minus mean over negatives. Current definition."""
    U = np.zeros((n_classes, A.shape[2]), dtype=np.float64)
    for c in range(n_classes):
        pos = y == c
        U[c] = A[pos, c, :].mean(axis=0) - A[~pos, c, :].mean(axis=0)
    return U


def utility_sum(A: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """U[c,r] = sum over positives minus sum over negatives. Unit sample weights."""
    U = np.zeros((n_classes, A.shape[2]), dtype=np.float64)
    for c in range(n_classes):
        pos = y == c
        U[c] = A[pos, c, :].sum(axis=0) - A[~pos, c, :].sum(axis=0)
    return U


def minmax_rows(U: np.ndarray) -> np.ndarray:
    """Per-class min-max to [0,1], matching qubo_wizard.utility.compute_margin_utility."""
    out = U.copy()
    for c in range(U.shape[0]):
        lo, hi = U[c].min(), U[c].max()
        if hi > lo:
            out[c] = (U[c] - lo) / (hi - lo)
    return out


# ---------------------------------------------------------------------------
# agreement measures
# ---------------------------------------------------------------------------

def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import kendalltau
    t = kendalltau(a, b).statistic
    return float(t) if np.isfinite(t) else 1.0


def topk_mask(U: np.ndarray, k: int) -> np.ndarray:
    """Binary [n_classes, n_rams] mask keeping the k highest-utility nodes per class."""
    w = np.zeros(U.shape, dtype=np.uint8)
    for c in range(U.shape[0]):
        w[c, np.argsort(-U[c])[:k]] = 1
    return w


def qubo_mask(U: np.ndarray, R: np.ndarray, k: int, seed_base: int) -> tuple:
    import neal
    sampler = neal.SimulatedAnnealingSampler()
    n_classes, n_rams = U.shape
    w = np.zeros((n_classes, n_rams), dtype=np.uint8)
    t0 = time.perf_counter()
    for c in range(n_classes):
        Q = build_qubo_matrix(U[c], R, ALPHA, BETA, LAM, k)
        s = sampler.sample_qubo(Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS,
                                seed=seed_base + c)
        b = s.first.sample
        w[c] = np.array([b.get(i, 0) for i in range(n_rams)], dtype=np.uint8)
    return w, time.perf_counter() - t0


def set_agreement(wa: np.ndarray, wb: np.ndarray) -> tuple:
    """Exact-match fraction and mean Jaccard across classes."""
    exact, jac = [], []
    for c in range(wa.shape[0]):
        sa, sb = set(np.flatnonzero(wa[c])), set(np.flatnonzero(wb[c]))
        exact.append(1.0 if sa == sb else 0.0)
        union = len(sa | sb)
        jac.append(len(sa & sb) / union if union else 1.0)
    return float(np.mean(exact)), float(np.mean(jac))


# ---------------------------------------------------------------------------

def run(stage: str, seeds: range, verbose: bool = True):
    rows = []
    for dataset in DATASETS:
        data = load_tabular_splits(dataset, T=T, method=ENCODING)
        Xtr, ytr = data["B_train"], data["y_train"]
        Xval, yval = data["B_val"], data["y_val"]
        Xte, yte = data["B_test"], data["y_test"]
        n_classes = data["n_classes"]

        for seed in seeds:
            t_seed = time.perf_counter()
            model = WiSARD(input_size=Xtr.shape[1], address_size=ADDRESS_SIZE,
                           seed=int(seed), n_classes=n_classes,
                           response=RESPONSE, bleach=BLEACH)
            model.fit(Xtr, ytr, verbose=False)
            n_rams = model.n_rams

            A = build_activation_tensor(model, Xval)
            U_mean_raw = utility_mean(A, yval, n_classes)
            U_sum_raw = utility_sum(A, yval, n_classes)
            U_mean = minmax_rows(U_mean_raw)
            U_sum = minmax_rows(U_sum_raw)

            # ranking agreement is a property of the raw scores; min-max is monotone
            tau = float(np.mean([kendall_tau(U_mean_raw[c], U_sum_raw[c])
                                 for c in range(n_classes)]))

            Rmat = compute_redundancy_matrix(A) if stage == "AB" else None

            for kappa in KAPPAS:
                k = max(1, int(np.floor(kappa * n_rams)))

                w_tm = topk_mask(U_mean_raw, k)
                w_ts = topk_mask(U_sum_raw, k)
                ex_t, jac_t = set_agreement(w_tm, w_ts)
                acc_tm = float(np.mean(predict_sparse(model, Xte, w_tm, BATCH, False) == yte))
                acc_ts = float(np.mean(predict_sparse(model, Xte, w_ts, BATCH, False) == yte))

                row = dict(dataset=dataset, seed=int(seed), kappa=kappa, k=k,
                           n_rams=n_rams, n_classes=n_classes,
                           kendall_tau=round(tau, 4),
                           topk_exact_match=round(ex_t, 4),
                           topk_jaccard=round(jac_t, 4),
                           acc_topk_mean=round(acc_tm, 4),
                           acc_topk_sum=round(acc_ts, 4),
                           topk_delta=round(acc_tm - acc_ts, 4))

                if stage == "AB":
                    w_qm, t_qm = qubo_mask(U_mean, Rmat, k, SOLVER_BASE_SEED)
                    w_qs, t_qs = qubo_mask(U_sum, Rmat, k, SOLVER_BASE_SEED)
                    ex_q, jac_q = set_agreement(w_qm, w_qs)
                    acc_qm = float(np.mean(predict_sparse(model, Xte, w_qm, BATCH, False) == yte))
                    acc_qs = float(np.mean(predict_sparse(model, Xte, w_qs, BATCH, False) == yte))
                    row.update(qubo_exact_match=round(ex_q, 4),
                               qubo_jaccard=round(jac_q, 4),
                               acc_qubo_mean=round(acc_qm, 4),
                               acc_qubo_sum=round(acc_qs, 4),
                               qubo_delta=round(acc_qm - acc_qs, 4),
                               solve_s=round(t_qm + t_qs, 2))

                rows.append(row)

            if verbose:
                print(f"  [{dataset}] seed {seed}: tau={tau:+.4f}  "
                      f"({time.perf_counter() - t_seed:.1f}s)", flush=True)

    return rows


def summarize(rows, stage):
    import collections
    import statistics as st
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["kappa"])].append(r)
    out = []
    for key in sorted(by):
        v = by[key]
        s = dict(dataset=key[0], kappa=key[1], n_seeds=len(v),
                 k=v[0]["k"], n_rams=v[0]["n_rams"],
                 kendall_tau=round(st.mean(x["kendall_tau"] for x in v), 4),
                 topk_exact_match=round(st.mean(x["topk_exact_match"] for x in v), 4),
                 topk_jaccard=round(st.mean(x["topk_jaccard"] for x in v), 4),
                 acc_topk_mean=round(st.mean(x["acc_topk_mean"] for x in v), 4),
                 acc_topk_sum=round(st.mean(x["acc_topk_sum"] for x in v), 4),
                 topk_delta=round(st.mean(x["topk_delta"] for x in v), 4))
        if stage == "AB":
            s.update(qubo_exact_match=round(st.mean(x["qubo_exact_match"] for x in v), 4),
                     qubo_jaccard=round(st.mean(x["qubo_jaccard"] for x in v), 4),
                     acc_qubo_mean=round(st.mean(x["acc_qubo_mean"] for x in v), 4),
                     acc_qubo_sum=round(st.mean(x["acc_qubo_sum"] for x in v), 4),
                     qubo_delta=round(st.mean(x["qubo_delta"] for x in v), 4))
        out.append(s)
    return out


def write_outputs(rows, summ, stage, wall):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("normalization_detailed.csv", rows),
                       ("normalization_summary.csv", summ)):
        with (OUT / name).open("w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            wtr.writeheader()
            wtr.writerows(data)

    import statistics as st
    tau = st.mean(s["kendall_tau"] for s in summ)
    exact = st.mean(s["topk_exact_match"] for s in summ)
    jac = st.mean(s["topk_jaccard"] for s in summ)
    delta = st.mean(abs(s["topk_delta"]) for s in summ)

    L = ["# Utility normalisation: mean-weighted against sum-weighted", "",
         f"Stage {stage}. Protocol unchanged: {ENCODING} thermometer, T={T}, "
         f"a={ADDRESS_SIZE}, kappa={list(KAPPAS)}, {summ[0]['n_seeds']} seeds. "
         f"Wall {wall/60:.1f} min.", "",
         "The question is whether the per-node score of Susskind et al. and the "
         "utility used here induce the same ranking, since Section 2 claims they "
         "differ only in normalisation and the top-k baseline rests on that claim.",
         "",
         f"- mean Kendall tau between the two scores: **{tau:+.4f}**",
         f"- top-k selections that are exactly the same set: **{exact:.1%}**",
         f"- mean Jaccard overlap of the top-k selections: **{jac:.4f}**",
         f"- mean absolute accuracy difference between the two top-k selectors: "
         f"**{delta:.4f}**",
         "",
         "| dataset | kappa | tau | exact | Jaccard | acc mean | acc sum | delta |",
         "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for s in summ:
        L.append(f"| {s['dataset']} | {s['kappa']} | {s['kendall_tau']:+.4f} | "
                 f"{s['topk_exact_match']:.1%} | {s['topk_jaccard']:.4f} | "
                 f"{s['acc_topk_mean']:.4f} | {s['acc_topk_sum']:.4f} | "
                 f"{s['topk_delta']:+.4f} |")
    L += ["", "## How to read this", "",
          "A tau near 1 with a high exact-match rate supports the Section 2 claim: "
          "the two scores are interchangeable as selectors, and top-k stands in for "
          "published weightless pruning. A low exact-match rate, or an accuracy "
          "difference comparable to the QUBO's advantage over top-k, means the "
          "claim needs weakening: the baseline would then be *a* ranking rather than "
          "*their* ranking, which is still a valid comparison but a weaker sentence."]
    (OUT / "report.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "AB"], default="A",
                    help="A: ranking only, no solver. AB: also run the QUBO.")
    ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"BEGIN stage {args.stage}, {args.seeds} seeds, datasets={list(DATASETS)}")
    rows = run(args.stage, range(1, args.seeds + 1))
    summ = summarize(rows, args.stage)
    wall = time.perf_counter() - t0
    write_outputs(rows, summ, args.stage, wall)

    print(f"\n=== SUMMARY (stage {args.stage}) ===")
    for s in summ:
        print(f"  {s['dataset']:<19} kappa={s['kappa']}  tau={s['kendall_tau']:+.4f}  "
              f"exact={s['topk_exact_match']:.1%}  jaccard={s['topk_jaccard']:.4f}  "
              f"topk delta={s['topk_delta']:+.4f}")
    print(f"\nwall {wall/60:.1f} min; wrote {OUT}/report.md")


if __name__ == "__main__":
    main()
