#!/usr/bin/env python3
"""
Encoding / response sweep under a constrained QUBO size.

Research question: what preprocessing and WiSARD parameterization maximize
classification performance under a constrained QUBO size?

This experiment fixes address_size = 28 and sweeps:
  - thermometer resolution  T in {1, 2, 3}      (T=1 reproduces the current 1-bit
    binarization at threshold tau=0.15 exactly);
  - response function       in {count, binary}  (count = legacy frequency-count;
    binary = classical WiSARD / bleaching response, 1[count >= b], here b=1).

Everything else is identical to the factorial pipeline: seeds [1..5],
k_ratios {0.6, 0.8, 0.9}, QUBO objective (alpha=3, beta=0.2, lambda=1.5),
simulated annealing (500 reads, 2000 sweeps), train/val/test sizes and splits.

Thermometer encoding: each pixel p in [0,1] becomes T ordered bits, bit_i = 1 iff
p > tau_i, with tau_i = tau_base + i*(1 - tau_base)/T for i = 0..T-1 and
tau_base = 0.15. For T=1 this is exactly (p > 0.15). The effective input size is
784*T, so R = floor(784*T / 28) = 28, 56, 84 for T = 1, 2, 3.

Outputs (under experiments/encoding/):
  results_detailed.csv  — one row per (dataset, T, response, seed, k_ratio, method)
  results_summary.csv   — one row per (dataset, T, response) config
  meta.json             — run metadata
  checkpoint.csv        — resumable progress
Progress JSON/log under experiments/encoding/ as well.

Usage
-----
python experiments/run_encoding_experiment.py
python experiments/run_encoding_experiment.py --datasets emnist --T 1 2 --responses count
python experiments/run_encoding_experiment.py --fresh
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT.as_posix()))

from qubo_wizard.activation import build_activation_tensor
from qubo_wizard.inference import predict_sparse, random_baseline_weights
from qubo_wizard.qubo import build_qubo_for_all_classes
from qubo_wizard.redundancy import compute_redundancy_matrix
from qubo_wizard.solver import SimulatedAnnealingSolver
from qubo_wizard.utility import compute_margin_utility
from qubo_wizard.wisard import WiSARD
from experiments.run_protocol import ProgressReporter  # noqa: E402

# ---- fixed hyperparameters (identical to the factorial pipeline) ----
ADDRESS_SIZE = 28
SEEDS = [1, 2, 3, 4, 5]
K_RATIOS = [0.6, 0.8, 0.9]
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
TAU_BASE = 0.15
TRAIN_SIZE, TEST_SIZE, VAL_SPLIT = 20000, 5000, 0.2
BATCH = 512
N_CLASSES = 10

OUT = _ROOT / "experiments" / "encoding"


# ------------------------------------------------------------------
# Data + thermometer encoding
# ------------------------------------------------------------------

def thermometer(X_float: np.ndarray, T: int, base: float = TAU_BASE) -> np.ndarray:
    """Encode pixels in [0,1] into T ordered bits each. T=1 -> (X > base)."""
    taus = base + np.arange(T) * (1.0 - base) / T          # taus[0] == base
    bits = (X_float[..., None] > taus).astype(np.uint8)    # [N, d, T]
    return bits.reshape(X_float.shape[0], -1)              # [N, d*T]


def load_raw(dataset: str):
    """Return float train/val/test splits in [0,1] (NOT yet binarized).

    Splits use the same stratified seed (42) as the factorial pipeline, so the
    train/val/test membership is identical; only the encoding differs.
    """
    from torchvision import transforms
    from tqdm.auto import tqdm
    data_dir = _ROOT / "data" / "raw"
    tf = transforms.ToTensor()
    if dataset in ("emnist", "emnist_digits"):
        from torchvision.datasets import EMNIST
        tr = EMNIST(root=data_dir, split="digits", train=True, download=True, transform=tf)
        te = EMNIST(root=data_dir, split="digits", train=False, download=True, transform=tf)
    elif dataset == "mnist":
        from torchvision.datasets import MNIST
        tr = MNIST(root=data_dir, train=True, download=True, transform=tf)
        te = MNIST(root=data_dir, train=False, download=True, transform=tf)
    else:
        raise ValueError(dataset)

    def to_np(ds, n, desc):
        X, y = [], []
        for i in tqdm(range(min(n, len(ds))), desc=desc, leave=False):
            img, lbl = ds[i]
            X.append(img.numpy().reshape(-1).astype(np.float32)); y.append(lbl)
        return np.asarray(X, np.float32), np.asarray(y, np.int64)

    Xtr_f, ytr = to_np(tr, TRAIN_SIZE, "train")
    Xte_f, yte = to_np(te, TEST_SIZE, "test")
    Xtr, Xval, ytr2, yval = train_test_split(
        Xtr_f, ytr, test_size=VAL_SPLIT, random_state=42, stratify=ytr)
    return Xtr, Xval, Xte_f, ytr2, yval, yte


# ------------------------------------------------------------------
# Checkpoint
# ------------------------------------------------------------------

KEY = ["dataset", "T", "response", "seed", "k_ratio", "method"]

def load_ckpt(path: Path):
    if not path.exists():
        return pd.DataFrame(), set()
    df = pd.read_csv(path)
    done = set()
    for _, r in df.iterrows():
        k = "nan" if pd.isna(r["k_ratio"]) else f"{float(r['k_ratio']):.2f}"
        done.add((r["dataset"], int(r["T"]), r["response"], int(r["seed"]), k, r["method"]))
    return df, done

def dk(dataset, T, response, seed, k_ratio, method):
    k = "nan" if k_ratio is None else f"{float(k_ratio):.2f}"
    return (dataset, int(T), response, int(seed), k, method)

def append_ckpt(path: Path, row: dict):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def measure(fn, *a, **k):
    t0 = time.perf_counter(); r = fn(*a, **k); return r, time.perf_counter() - t0


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = OUT / "checkpoint.csv"
    if args.fresh and ckpt.exists():
        ckpt.unlink()

    datasets = args.datasets or ["emnist", "mnist"]
    Ts = args.T or [1, 2, 3]
    responses = args.responses or ["count", "binary"]
    seeds = args.seeds or SEEDS
    k_ratios = args.k_ratios or K_RATIOS

    n_cfg = len(datasets) * len(Ts) * len(responses)
    total = n_cfg * len(seeds) * (1 + len(k_ratios) * 2)
    rep = ProgressReporter(total=total,
                           progress_paths=[OUT / "progress.json"],
                           log_path=OUT / "run.log",
                           title="encoding-sweep")
    rep.announce()

    _, done = load_ckpt(ckpt)
    solver = SimulatedAnnealingSolver(num_reads=NUM_READS, num_sweeps=NUM_SWEEPS)
    t_global = time.perf_counter()

    for dataset in datasets:
        print(f"\n##### dataset = {dataset} #####")
        Xtr_f, Xval_f, Xte_f, ytr, yval, yte = load_raw(dataset)
        for T in Ts:
            Xtr = thermometer(Xtr_f, T); Xval = thermometer(Xval_f, T); Xte = thermometer(Xte_f, T)
            d_eff = Xtr.shape[1]
            for response in responses:
                cfg_t0 = time.perf_counter()
                print(f"\n--- {dataset} | T={T} (d_eff={d_eff}) | response={response} ---")
                for seed in seeds:
                    model = WiSARD(input_size=d_eff, address_size=ADDRESS_SIZE,
                                   seed=seed, response=response)
                    (_, t_train) = measure(model.fit, Xtr, ytr, False)
                    R = model.n_rams

                    # baseline
                    if dk(dataset, T, response, seed, None, "baseline") not in done:
                        yb, t_inf = measure(model.predict, Xte, BATCH, False)
                        acc = accuracy_score(yte, yb)
                        append_ckpt(ckpt, dict(dataset=dataset, T=T, response=response,
                            seed=seed, k_ratio=float("nan"), method="baseline", n_rams=R,
                            accuracy=round(acc, 4), n_rams_active=R, reduction_pct=0.0,
                            solve_time_s=float("nan"), train_time_s=round(t_train, 4),
                            inference_time_s=round(t_inf, 4)))
                        done.add(dk(dataset, T, response, seed, None, "baseline"))
                        rep.begin(protocol=f"{dataset}/T{T}/{response}", dataset=dataset,
                                  address_size=ADDRESS_SIZE, seed=seed, k=None, stage="baseline")
                        rep.complete(info=f"baseline acc={acc:.4f}")
                        print(f"  seed{seed} R={R} baseline acc={acc:.4f} train={t_train:.2f}s")
                    else:
                        rep.begin(protocol=f"{dataset}/T{T}/{response}", dataset=dataset,
                                  address_size=ADDRESS_SIZE, seed=seed, k=None, stage="baseline")
                        rep.complete(executed=False, info="baseline skip")

                    # shared A/U/R
                    need = any(dk(dataset, T, response, seed, k, m) not in done
                               for k in k_ratios for m in ("qubo", "random"))
                    if need:
                        A, _ = measure(build_activation_tensor, model, Xval)
                        U, _ = measure(lambda: compute_margin_utility(A, yval, normalize=True))
                        Rm, _ = measure(lambda: compute_redundancy_matrix(A, absolute=True))
                    for k_ratio in k_ratios:
                        k = max(1, int(k_ratio * R))
                        qd = dk(dataset, T, response, seed, k_ratio, "qubo") in done
                        rd = dk(dataset, T, response, seed, k_ratio, "random") in done
                        if not (qd and rd):
                            qubo = build_qubo_for_all_classes(U, Rm, alpha=ALPHA, beta=BETA, lam=LAM, k_ratio=k_ratio)
                        # qubo
                        rep.begin(protocol=f"{dataset}/T{T}/{response}", dataset=dataset,
                                  address_size=ADDRESS_SIZE, seed=seed, k=k_ratio, stage=f"qubo k={k_ratio}")
                        if not qd:
                            w = np.zeros((N_CLASSES, R), np.uint8); en = []
                            t0 = time.perf_counter()
                            for c in range(N_CLASSES):
                                res = solver.solve(qubo[c], num_vars=R, seed=1000 + c)
                                w[c] = res.weights; en.append(res.energy)
                            t_solve = time.perf_counter() - t0
                            yq, t_infq = measure(predict_sparse, model, Xte, w, BATCH, False)
                            accq = accuracy_score(yte, yq)
                            active = float(w.sum(1).mean()); red = 100 * (1 - active / R)
                            append_ckpt(ckpt, dict(dataset=dataset, T=T, response=response,
                                seed=seed, k_ratio=k_ratio, method="qubo", n_rams=R,
                                accuracy=round(accq, 4), n_rams_active=round(active, 2),
                                reduction_pct=round(red, 2), solve_time_s=round(t_solve, 2),
                                train_time_s=round(t_train, 4), inference_time_s=round(t_infq, 4)))
                            done.add(dk(dataset, T, response, seed, k_ratio, "qubo"))
                            rep.complete(info=f"qubo k={k_ratio} acc={accq:.4f}")
                            print(f"    k={k_ratio} qubo acc={accq:.4f} solve={t_solve:.1f}s")
                        else:
                            rep.complete(executed=False, info="qubo skip")
                        # random
                        rep.begin(protocol=f"{dataset}/T{T}/{response}", dataset=dataset,
                                  address_size=ADDRESS_SIZE, seed=seed, k=k_ratio, stage=f"random k={k_ratio}")
                        if not rd:
                            wr = random_baseline_weights(N_CLASSES, R, k_ratio, seed=seed)
                            yr, t_infr = measure(predict_sparse, model, Xte, wr, BATCH, False)
                            accr = accuracy_score(yte, yr)
                            ar = float(wr.sum(1).mean()); redr = 100 * (1 - ar / R)
                            append_ckpt(ckpt, dict(dataset=dataset, T=T, response=response,
                                seed=seed, k_ratio=k_ratio, method="random", n_rams=R,
                                accuracy=round(accr, 4), n_rams_active=round(ar, 2),
                                reduction_pct=round(redr, 2), solve_time_s=float("nan"),
                                train_time_s=round(t_train, 4), inference_time_s=round(t_infr, 4)))
                            done.add(dk(dataset, T, response, seed, k_ratio, "random"))
                            rep.complete(info=f"random k={k_ratio} acc={accr:.4f}")
                        else:
                            rep.complete(executed=False, info="random skip")
                print(f"  [{dataset}/T{T}/{response}] config wall = {(time.perf_counter()-cfg_t0)/60:.2f} min")

    rep.finish()
    summarize(ckpt, time.perf_counter() - t_global)


def summarize(ckpt: Path, total_runtime_s: float):
    df = pd.read_csv(ckpt)
    df.to_csv(OUT / "results_detailed.csv", index=False)
    rows = []
    for (dataset, T, response), g in df.groupby(["dataset", "T", "response"]):
        R = int(g["n_rams"].iloc[0])
        couplers = R * (R - 1) // 2
        base = g[g.method == "baseline"]["accuracy"]
        # per-seed total qubo solve time (sum over k), then mean over seeds
        qsolve = g[g.method == "qubo"].groupby("seed")["solve_time_s"].sum()
        row = dict(dataset=dataset, T=int(T), response=response, address_size=ADDRESS_SIZE,
                   d_eff=784 * int(T), n_rams=R, qubo_vars_total=R * N_CLASSES,
                   couplers_per_class=couplers,
                   baseline_acc=round(base.mean(), 4), baseline_std=round(base.std(), 4),
                   opt_time_per_seed_s=round(float(qsolve.mean()), 2))
        for k in sorted(g["k_ratio"].dropna().unique()):
            for m in ["qubo", "random"]:
                s = g[(g.k_ratio == k) & (g.method == m)]["accuracy"]
                row[f"{m}_acc_k{k:g}"] = round(s.mean(), 4)
                row[f"{m}_std_k{k:g}"] = round(s.std(), 4)
        rows.append(row)
    summ = pd.DataFrame(rows).sort_values(["dataset", "T", "response"])
    summ.to_csv(OUT / "results_summary.csv", index=False)
    meta = dict(address_size=ADDRESS_SIZE, seeds=SEEDS, k_ratios=K_RATIOS,
                alpha=ALPHA, beta=BETA, lam=LAM, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS,
                tau_base=TAU_BASE, total_runtime_min=round(total_runtime_s / 60, 2),
                generated_at=datetime.now().isoformat(timespec="seconds"))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("\n=== SUMMARY ===")
    cols = ["dataset", "T", "response", "n_rams", "qubo_vars_total", "couplers_per_class",
            "baseline_acc", "qubo_acc_k0.8", "opt_time_per_seed_s"]
    print(summ[cols].to_string(index=False))
    print(f"\nWrote {OUT.relative_to(_ROOT)}/results_summary.csv  (total {meta['total_runtime_min']} min)")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--T", type=int, nargs="+", default=None)
    p.add_argument("--responses", nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--k_ratios", type=float, nargs="+", default=None)
    p.add_argument("--fresh", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(parse())
