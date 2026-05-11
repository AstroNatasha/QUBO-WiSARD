#!/usr/bin/env python3
"""
QUBO-WiSARD full pipeline experiment.

Runs the complete pipeline:
  WiSARD training → activation tensor → utility → redundancy
  → QUBO assembly → solving → sparse inference → comparison

Usage
-----
python experiments/exp04_qubo_pipeline.py
python experiments/exp04_qubo_pipeline.py --dataset digits   # fast, no download
python experiments/exp04_qubo_pipeline.py --dataset emnist --k_ratio 0.8 --seed 1
"""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from qubo_wizard.activation import build_activation_tensor
from qubo_wizard.inference import predict_sparse, random_baseline_weights
from qubo_wizard.qubo import build_qubo_for_all_classes
from qubo_wizard.redundancy import compute_redundancy_matrix
from qubo_wizard.solver import SimulatedAnnealingSolver
from qubo_wizard.utility import compute_margin_utility
from qubo_wizard.wisard import WiSARD


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def measure(func, *args, **kwargs):
    tracemalloc.start()
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak / 1024 / 1024


def section(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def step(n: int, title: str) -> None:
    print(f"\n--- Step {n}: {title} ---")


# ------------------------------------------------------------------
# Data loaders
# ------------------------------------------------------------------

def load_digits_sklearn(cfg: dict):
    from sklearn.datasets import load_digits
    from sklearn.preprocessing import Binarizer

    data = load_digits()
    X = Binarizer(threshold=8).fit_transform(data.data).astype(np.uint8)
    y = data.target.astype(np.int64)
    val_split = cfg["dataset"]["val_split"]

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_split, random_state=42, stratify=y_tv,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_emnist(cfg: dict):
    from torchvision.datasets import EMNIST
    from torchvision import transforms
    from tqdm.auto import tqdm

    threshold  = cfg["dataset"]["threshold"]
    train_size = cfg["dataset"]["train_size"]
    test_size  = cfg["dataset"]["test_size"]
    val_split  = cfg["dataset"]["val_split"]
    data_dir   = _ROOT / "data" / "raw"

    transform = transforms.ToTensor()
    train_ds = EMNIST(root=data_dir, split="digits", train=True,  download=True, transform=transform)
    test_ds  = EMNIST(root=data_dir, split="digits", train=False, download=True, transform=transform)

    def ds_to_numpy(ds, n, name):
        X, y = [], []
        for i in tqdm(range(min(n, len(ds))), desc=f"Loading {name}", leave=False):
            img, label = ds[i]
            X.append(img.numpy().reshape(-1).astype(np.float32))
            y.append(label)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    X_tf, y_tall = ds_to_numpy(train_ds, train_size, "train")
    X_ef, y_test = ds_to_numpy(test_ds,  test_size,  "test")

    X_tall = (X_tf > threshold).astype(np.uint8)
    X_test = (X_ef > threshold).astype(np.uint8)

    X_train, X_val, y_train, y_val = train_test_split(
        X_tall, y_tall, test_size=val_split, random_state=42, stratify=y_tall,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    qcfg = cfg["qubo"]
    wcfg = cfg["wisard"]

    address_size = wcfg["address_size"]
    batch_size   = wcfg["batch_size"]
    seed         = args.seed if args.seed is not None else wcfg["seeds"][0]
    k_ratio      = args.k_ratio

    alpha = qcfg["alpha"]
    beta  = qcfg["beta"]
    lam   = qcfg["lam"]
    num_reads  = qcfg["num_reads"]
    num_sweeps = qcfg["num_sweeps"]

    section(f"QUBO-WiSARD Pipeline  |  dataset={args.dataset}  seed={seed}  k_ratio={k_ratio}")

    # ------------------------------------------------------------------
    # Step 1 — Data
    # ------------------------------------------------------------------
    step(1, "Loading data")
    if args.dataset == "emnist":
        X_train, X_val, X_test, y_train, y_val, y_test = load_emnist(cfg)
    else:
        X_train, X_val, X_test, y_train, y_val, y_test = load_digits_sklearn(cfg)

    n_classes = len(np.unique(y_train))
    print(f"  Train={X_train.shape}  Val={X_val.shape}  Test={X_test.shape}")
    print(f"  Classes: {np.unique(y_train).tolist()}")

    # ------------------------------------------------------------------
    # Step 2 — WiSARD baseline
    # ------------------------------------------------------------------
    step(2, "Training WiSARD baseline")
    model = WiSARD(input_size=X_train.shape[1], address_size=address_size, seed=seed)

    (_, t_train, _)  = measure(model.fit, X_train, y_train, verbose=True)
    y_pred_base, t_pred_base, _ = measure(model.predict, X_test, batch_size, True)
    acc_base = accuracy_score(y_test, y_pred_base)

    n_rams = model.n_rams
    k = max(1, int(k_ratio * n_rams))

    print(f"  n_rams   : {n_rams}")
    print(f"  k        : {k}  (k_ratio={k_ratio} × {n_rams})")
    print(f"  Accuracy : {acc_base:.4f}")
    print(f"  Train    : {t_train:.2f}s  |  Predict: {t_pred_base:.2f}s")

    # ------------------------------------------------------------------
    # Step 3 — Activation tensor
    # ------------------------------------------------------------------
    step(3, "Building activation tensor (on validation set)")
    A, t_act, _ = measure(build_activation_tensor, model, X_val)
    print(f"  Shape : {A.shape}  dtype={A.dtype}")
    print(f"  Time  : {t_act:.2f}s")

    # ------------------------------------------------------------------
    # Step 4 — Utility + redundancy
    # ------------------------------------------------------------------
    step(4, "Computing utility and redundancy")
    U, t_util, _ = measure(compute_margin_utility, A, y_val, normalize=True)
    R, t_red,  _ = measure(compute_redundancy_matrix, A, absolute=True)

    print(f"  U  {U.shape}  range=[{U.min():.3f}, {U.max():.3f}]  time={t_util:.3f}s")
    print(f"  R  {R.shape}  off-diag mean={R[R > 0].mean():.3f}  time={t_red:.3f}s")

    # ------------------------------------------------------------------
    # Step 5 — QUBO assembly
    # ------------------------------------------------------------------
    step(5, "Building QUBO matrices")
    qubo_by_class = build_qubo_for_all_classes(
        U, R, alpha=alpha, beta=beta, lam=lam, k_ratio=k_ratio,
    )
    n_terms = len(next(iter(qubo_by_class.values())))
    n_expected = n_rams + n_rams * (n_rams - 1) // 2
    print(f"  {len(qubo_by_class)} QUBOs  |  {n_terms} terms each  (expected {n_expected})")
    print(f"  alpha={alpha}  beta={beta}  lam={lam}  k={k}")

    # ------------------------------------------------------------------
    # Step 6 — Solve QUBO per class
    # ------------------------------------------------------------------
    step(6, "Solving QUBO for each class (SimulatedAnnealing)")
    solver = SimulatedAnnealingSolver(num_reads=num_reads, num_sweeps=num_sweeps)
    weights_qubo = np.zeros((n_classes, n_rams), dtype=np.uint8)

    solve_times = []
    for c_idx in range(n_classes):
        result = solver.solve(
            qubo_by_class[c_idx],
            num_vars=n_rams,
            seed=1000 + c_idx,  # deterministic per-class seed (matches notebook)
        )
        weights_qubo[c_idx] = result.weights
        solve_times.append(result.time_s)
        n_active = int(weights_qubo[c_idx].sum())
        print(f"  class {model.classes_[c_idx]:2d}: {n_active:3d}/{n_rams} RAMs  "
              f"energy={result.energy:8.2f}  time={result.time_s:.1f}s")

    t_solve_total = sum(solve_times)
    avg_active = weights_qubo.sum(axis=1).mean()
    print(f"\n  Total solve time : {t_solve_total:.1f}s")
    print(f"  Avg active RAMs  : {avg_active:.1f} / {n_rams}")

    # ------------------------------------------------------------------
    # Step 7 — Sparse inference (QUBO)
    # ------------------------------------------------------------------
    step(7, "QUBO sparse inference")
    y_pred_qubo, t_sparse, _ = measure(
        predict_sparse, model, X_test, weights_qubo, batch_size, True
    )
    acc_qubo = accuracy_score(y_test, y_pred_qubo)
    reduction = 100.0 * (1 - avg_active / n_rams)

    print(f"  Accuracy   : {acc_qubo:.4f}")
    print(f"  Reduction  : {reduction:.1f}%  ({avg_active:.1f}/{n_rams} RAMs avg)")
    print(f"  Time       : {t_sparse:.2f}s")

    # ------------------------------------------------------------------
    # Step 8 — Random baseline
    # ------------------------------------------------------------------
    step(8, "Random baseline (same k_ratio)")
    weights_rand = random_baseline_weights(n_classes, n_rams, k_ratio, seed=seed)
    y_pred_rand, t_rand, _ = measure(
        predict_sparse, model, X_test, weights_rand, batch_size, True
    )
    acc_rand = accuracy_score(y_test, y_pred_rand)
    avg_rand = weights_rand.sum(axis=1).mean()

    print(f"  Accuracy   : {acc_rand:.4f}")
    print(f"  Avg RAMs   : {avg_rand:.1f} / {n_rams}")
    print(f"  Time       : {t_rand:.2f}s")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    section("Comparison Summary")
    rows = [
        ("WiSARD Baseline", acc_base,  float(n_rams), 0.0,      t_pred_base),
        ("QUBO-WiSARD",     acc_qubo,  avg_active,    reduction, t_sparse),
        ("Random",          acc_rand,  avg_rand,      reduction, t_rand),
    ]
    header = f"  {'Method':<20} {'Accuracy':>10} {'Avg RAMs':>10} {'Reduction':>11} {'Predict(s)':>11}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, acc, rams, red, t in rows:
        print(f"  {name:<20} {acc:>10.4f} {rams:>10.1f} {red:>10.1f}% {t:>10.2f}s")

    delta_qubo   = acc_qubo - acc_base
    delta_random = acc_qubo - acc_rand
    print(f"\n  QUBO vs Baseline : {delta_qubo:+.4f}")
    print(f"  QUBO vs Random   : {delta_random:+.4f}")

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    record = {
        "dataset":         args.dataset,
        "seed":            seed,
        "address_size":    address_size,
        "n_rams":          n_rams,
        "k_ratio":         k_ratio,
        "k":               k,
        "alpha":           alpha,
        "beta":            beta,
        "lam":             lam,
        "num_reads":       num_reads,
        "num_sweeps":      num_sweeps,
        "train_size":      len(X_train),
        "val_size":        len(X_val),
        "test_size":       len(X_test),
        "baseline_acc":    round(acc_base,  4),
        "qubo_acc":        round(acc_qubo,  4),
        "random_acc":      round(acc_rand,  4),
        "qubo_vs_baseline": round(delta_qubo,   4),
        "qubo_vs_random":   round(delta_random, 4),
        "avg_rams_qubo":   round(avg_active, 2),
        "avg_rams_random": round(avg_rand,   2),
        "reduction_pct":   round(reduction,  2),
        "t_train_s":       round(t_train,     2),
        "t_activation_s":  round(t_act,       2),
        "t_utility_s":     round(t_util,      4),
        "t_redundancy_s":  round(t_red,       4),
        "t_solve_total_s": round(t_solve_total, 2),
        "t_sparse_s":      round(t_sparse,    2),
        "t_random_s":      round(t_rand,      2),
    }

    out_dir = _ROOT / cfg["results"]["csv_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"exp04_{args.dataset}_pipeline_{ts}.csv"
    pd.DataFrame([record]).to_csv(out_path, index=False)
    print(f"\n  Results saved to: {out_path.relative_to(_ROOT)}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QUBO-WiSARD full pipeline")
    parser.add_argument(
        "--dataset", choices=["emnist", "digits"], default="emnist",
        help="Dataset. Use 'digits' for a quick run (no download).",
    )
    parser.add_argument(
        "--config", type=Path, default=_ROOT / "configs" / "default.yaml",
    )
    parser.add_argument(
        "--k_ratio", type=float, default=0.8,
        help="Compression ratio: k = floor(k_ratio × n_rams).",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
