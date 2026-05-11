#!/usr/bin/env python3
"""
Validate QUBO component pipeline: activation tensor, utility, redundancy.

Trains WiSARD on sklearn digits (default) or EMNIST, then builds and
validates all three components without solving any QUBO.

Usage
-----
python experiments/exp03_validate_qubo_components.py
python experiments/exp03_validate_qubo_components.py --dataset emnist
python experiments/exp03_validate_qubo_components.py --seed 42
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from qubo_wizard.activation import build_activation_tensor
from qubo_wizard.redundancy import compute_redundancy_matrix
from qubo_wizard.utility import compute_margin_utility
from qubo_wizard.wisard import WiSARD


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
# Data loaders
# ------------------------------------------------------------------

def load_digits_sklearn(cfg: dict):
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


def load_emnist(cfg: dict):
    from torchvision.datasets import EMNIST
    from torchvision import transforms
    from tqdm.auto import tqdm

    threshold  = cfg["dataset"]["threshold"]
    train_size = cfg["dataset"]["train_size"]
    test_size  = cfg["dataset"]["test_size"]
    val_split  = cfg["dataset"]["val_split"]

    transform = transforms.ToTensor()
    data_dir  = _ROOT / "data" / "raw"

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

    X_train_all = (X_train_f > threshold).astype(np.uint8)
    X_test_bin  = (X_test_f  > threshold).astype(np.uint8)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_all, y_train_all,
        test_size=val_split, random_state=42, stratify=y_train_all,
    )
    return X_train, X_val, X_test_bin, y_train, y_val, y_test


# ------------------------------------------------------------------
# Validation checks
# ------------------------------------------------------------------

def check(name: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    msg = f"  [{status}] {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    return condition


def validate_activation_tensor(A, n_val, n_classes, n_rams):
    print("\n--- Activation tensor ---")
    print(f"  shape : {A.shape}")
    print(f"  dtype : {A.dtype}")
    print(f"  min   : {A.min():.4f}")
    print(f"  max   : {A.max():.4f}")
    print(f"  mean  : {A.mean():.4f}")

    ok = True
    ok &= check("shape", A.shape == (n_val, n_classes, n_rams),
                f"expected ({n_val}, {n_classes}, {n_rams}), got {A.shape}")
    ok &= check("dtype float32", A.dtype == np.float32)
    ok &= check("no NaN", not np.isnan(A).any())
    ok &= check("no negative values", (A >= 0).all())
    return ok


def validate_utility(U, n_classes, n_rams):
    print("\n--- Utility matrix ---")
    print(f"  shape : {U.shape}")
    print(f"  dtype : {U.dtype}")
    print(f"  min   : {U.min():.4f}")
    print(f"  max   : {U.max():.4f}")

    ok = True
    ok &= check("shape", U.shape == (n_classes, n_rams),
                f"expected ({n_classes}, {n_rams}), got {U.shape}")
    ok &= check("no NaN", not np.isnan(U).any())
    ok &= check("normalized in [0, 1]",
                float(U.min()) >= -1e-6 and float(U.max()) <= 1.0 + 1e-6,
                f"range [{U.min():.4f}, {U.max():.4f}]")
    return ok


def validate_redundancy(R, n_rams):
    print("\n--- Redundancy matrix ---")
    print(f"  shape      : {R.shape}")
    print(f"  dtype      : {R.dtype}")
    print(f"  min        : {R.min():.4f}")
    print(f"  max        : {R.max():.4f}")
    print(f"  mean (off-diag): {R[R > 0].mean():.4f}")
    print(f"  diagonal sum   : {np.diag(R).sum():.4f}")

    ok = True
    ok &= check("shape", R.shape == (n_rams, n_rams),
                f"expected ({n_rams}, {n_rams}), got {R.shape}")
    ok &= check("symmetric", np.allclose(R, R.T, atol=1e-5))
    ok &= check("zero diagonal", np.allclose(np.diag(R), 0, atol=1e-6))
    ok &= check("no NaN", not np.isnan(R).any())
    ok &= check("values in [0, 1]",
                float(R.min()) >= -1e-6 and float(R.max()) <= 1.0 + 1e-6,
                f"range [{R.min():.4f}, {R.max():.4f}]")
    return ok


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    address_size = cfg["wisard"]["address_size"]
    seed = args.seed if args.seed is not None else cfg["wisard"]["seeds"][0]

    print("=" * 70)
    print("QUBO-WiSARD — Component Validation")
    print("=" * 70)
    print(f"Dataset     : {args.dataset}")
    print(f"Seed        : {seed}")
    print(f"Addr. size  : {address_size}")
    print()

    # --- Data ---
    print("Loading data...")
    if args.dataset == "emnist":
        X_train, X_val, X_test, y_train, y_val, y_test = load_emnist(cfg)
    else:
        X_train, X_val, X_test, y_train, y_val, y_test = load_digits_sklearn(cfg)

    print(f"  Train : {X_train.shape}  Val : {X_val.shape}  Test : {X_test.shape}")

    n_classes = len(np.unique(y_train))

    # --- WiSARD ---
    print("\nTraining WiSARD...")
    model = WiSARD(input_size=X_train.shape[1], address_size=address_size, seed=seed)
    model.fit(X_train, y_train, verbose=True)
    print(f"  n_rams  : {model.n_rams}")
    print(f"  memory  : {model.memory.shape}  dtype={model.memory.dtype}")

    # --- Activation tensor ---
    print("\nBuilding activation tensor on validation set...")
    t0 = time.perf_counter()
    A = build_activation_tensor(model, X_val)
    t_act = time.perf_counter() - t0
    print(f"  Done in {t_act:.2f}s")

    # --- Utility ---
    print("\nComputing utility (normalized)...")
    t0 = time.perf_counter()
    U = compute_margin_utility(A, y_val, normalize=True)
    t_util = time.perf_counter() - t0
    print(f"  Done in {t_util:.4f}s")

    # --- Redundancy ---
    print("\nComputing redundancy matrix...")
    t0 = time.perf_counter()
    R = compute_redundancy_matrix(A, absolute=True)
    t_red = time.perf_counter() - t0
    print(f"  Done in {t_red:.4f}s")

    # --- Validation ---
    print("\n" + "=" * 70)
    print("Validation checks")
    print("=" * 70)

    ok_A = validate_activation_tensor(A, len(X_val), n_classes, model.n_rams)
    ok_U = validate_utility(U, n_classes, model.n_rams)
    ok_R = validate_redundancy(R, model.n_rams)

    all_ok = ok_A and ok_U and ok_R
    print("\n" + ("=" * 70))
    print("Result:", "ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")

    # --- Stats summary ---
    stats = {
        "dataset":         args.dataset,
        "seed":            seed,
        "address_size":    address_size,
        "n_rams":          model.n_rams,
        "n_classes":       n_classes,
        "train_size":      len(X_train),
        "val_size":        len(X_val),
        "A_shape":         str(A.shape),
        "A_min":           round(float(A.min()), 4),
        "A_max":           round(float(A.max()), 4),
        "A_mean":          round(float(A.mean()), 4),
        "U_min":           round(float(U.min()), 4),
        "U_max":           round(float(U.max()), 4),
        "U_mean":          round(float(U.mean()), 4),
        "R_off_diag_mean": round(float(R[R > 0].mean()), 4),
        "R_max":           round(float(R.max()), 4),
        "time_activation_s": round(t_act, 4),
        "time_utility_s":    round(t_util, 4),
        "time_redundancy_s": round(t_red, 4),
        "all_checks_passed": all_ok,
    }

    out_dir = _ROOT / cfg["results"]["csv_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"exp03_{args.dataset}_components_{ts}.csv"
    pd.DataFrame([stats]).to_csv(out_path, index=False)
    print(f"\nStats saved to: {out_path.relative_to(_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate QUBO component pipeline")
    parser.add_argument(
        "--dataset", choices=["emnist", "digits"], default="digits",
        help="Dataset. 'digits' uses sklearn (no download required).",
    )
    parser.add_argument(
        "--config", type=Path, default=_ROOT / "configs" / "default.yaml",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
