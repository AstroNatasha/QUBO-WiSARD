#!/usr/bin/env python3
"""
WiSARD baseline experiment — EMNIST digits (or sklearn digits as fallback).

Usage
-----
# From repo root (first: pip install -e ".[dev,emnist]")
python experiments/exp02_emnist_baseline.py
python experiments/exp02_emnist_baseline.py --dataset digits   # sklearn, no download
python experiments/exp02_emnist_baseline.py --seed 3
python experiments/exp02_emnist_baseline.py --config configs/default.yaml

Without pip install, the script adds src/ to sys.path automatically.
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
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# Allow running without pip install -e .
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from qubo_wizard.wisard import WiSARD


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------

def load_emnist(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from torchvision.datasets import EMNIST
    from torchvision import transforms
    from tqdm.auto import tqdm

    threshold = cfg["dataset"]["threshold"]
    train_size = cfg["dataset"]["train_size"]
    test_size = cfg["dataset"]["test_size"]
    val_split = cfg["dataset"]["val_split"]

    transform = transforms.ToTensor()
    data_dir = _ROOT / "data" / "raw"

    train_ds = EMNIST(root=data_dir, split="digits", train=True,  download=True, transform=transform)
    test_ds  = EMNIST(root=data_dir, split="digits", train=False, download=True, transform=transform)

    def ds_to_numpy(ds, max_size, name):
        n = min(max_size, len(ds))
        X, y = [], []
        for i in tqdm(range(n), desc=f"Loading {name}", leave=False):
            img, label = ds[i]
            X.append(img.numpy().reshape(-1).astype(np.float32))
            y.append(label)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    X_train_f, y_train_all = ds_to_numpy(train_ds, train_size, "train")
    X_test_f,  y_test      = ds_to_numpy(test_ds,  test_size,  "test")

    X_train_bin_all = (X_train_f > threshold).astype(np.uint8)
    X_test_bin      = (X_test_f  > threshold).astype(np.uint8)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_bin_all, y_train_all,
        test_size=val_split, random_state=42, stratify=y_train_all,
    )

    return X_train, X_val, X_test_bin, y_train, y_val, y_test


def load_digits_sklearn(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.datasets import load_digits
    from sklearn.preprocessing import Binarizer

    val_split = cfg["dataset"]["val_split"]

    data = load_digits()
    X = Binarizer(threshold=8).fit_transform(data.data).astype(np.uint8)
    y = data.target.astype(np.int64)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_split, random_state=42, stratify=y_trainval,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ------------------------------------------------------------------
# Benchmark helper
# ------------------------------------------------------------------

def measure(func, *args, **kwargs) -> tuple:
    tracemalloc.start()
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak / 1024 / 1024


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    address_size = cfg["wisard"]["address_size"]
    batch_size   = cfg["wisard"]["batch_size"]
    seeds        = [args.seed] if args.seed is not None else cfg["wisard"]["seeds"]

    print("=" * 70)
    print("QUBO-WiSARD — WiSARD Baseline Experiment")
    print("=" * 70)
    print(f"Dataset    : {args.dataset}")
    print(f"Config     : {args.config}")
    print(f"Seeds      : {seeds}")
    print(f"Addr. size : {address_size}")
    print()

    # Load data once (same split for all seeds)
    print("Loading data...")
    if args.dataset == "emnist":
        X_train, X_val, X_test, y_train, y_val, y_test = load_emnist(cfg)
    else:
        X_train, X_val, X_test, y_train, y_val, y_test = load_digits_sklearn(cfg)

    print(f"  Train : {X_train.shape}")
    print(f"  Val   : {X_val.shape}")
    print(f"  Test  : {X_test.shape}")
    print(f"  Classes: {np.unique(y_train)}")
    print()

    records = []

    for seed in seeds:
        print(f"--- Seed {seed} ---")

        model = WiSARD(
            input_size=X_train.shape[1],
            address_size=address_size,
            seed=seed,
        )

        _, t_train, mem_train = measure(model.fit, X_train, y_train, verbose=True)

        y_pred, t_pred, mem_pred = measure(
            model.predict, X_test, batch_size, True
        )

        acc = accuracy_score(y_test, y_pred)

        print(f"  Accuracy    : {acc:.4f}")
        print(f"  Train time  : {t_train:.2f}s")
        print(f"  Predict time: {t_pred:.2f}s")
        print(f"  Peak memory : {mem_pred:.1f} MB")
        print(f"  RAMs        : {model.n_rams}")
        print()

        records.append({
            "dataset":       args.dataset,
            "address_size":  address_size,
            "seed":          seed,
            "n_rams":        model.n_rams,
            "train_size":    len(X_train),
            "val_size":      len(X_val),
            "test_size":     len(X_test),
            "accuracy":      acc,
            "train_time_s":  round(t_train, 4),
            "predict_time_s": round(t_pred, 4),
            "train_memory_mb": round(mem_train, 2),
            "predict_memory_mb": round(mem_pred, 2),
        })

    # Summary
    df = pd.DataFrame(records)
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print(df[["seed", "accuracy", "train_time_s", "predict_time_s", "n_rams"]].to_string(index=False))
    print(f"\nAccuracy: {df['accuracy'].mean():.4f} ± {df['accuracy'].std():.4f}")

    if len(records) > 0:
        print("\nClassification report (last seed):")
        print(classification_report(y_test, y_pred, zero_division=0))

    # Save CSV
    out_dir = _ROOT / cfg["results"]["csv_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"exp02_{args.dataset}_baseline_{ts}.csv"
    df.to_csv(out_path, index=False)
    print(f"\nResults saved to: {out_path.relative_to(_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WiSARD baseline experiment")
    parser.add_argument(
        "--dataset", choices=["emnist", "digits"], default="emnist",
        help="Dataset to use. 'digits' uses sklearn (no download required).",
    )
    parser.add_argument(
        "--config", type=Path, default=_ROOT / "configs" / "default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Single seed override. If omitted, uses all seeds from config.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
