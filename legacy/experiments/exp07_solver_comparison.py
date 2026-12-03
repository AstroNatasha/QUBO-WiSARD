#!/usr/bin/env python3
"""
exp07_solver_comparison.py

Solver robustness study: compare three annealing backends on the same QUBO.

Scientific objective:
    Demonstrate that the QUBO formulation is compatible with multiple
    annealing-based backends, reinforcing the connection to Ising/QUBO
    optimisation and quantum-inspired computing (CBCTQ).

Solvers compared (all receive IDENTICAL QUBO matrices per class):
    neal_sa      — dwave-neal SimulatedAnnealingSampler  (reference backend)
    openjij_sa   — OpenJij SASampler  (SA, C++ backend, same algorithm as neal)
    openjij_sqa  — OpenJij SQASampler (Simulated Quantum Annealing;
                     path-integral MC of the transverse-field Ising model
                     via Suzuki-Trotter expansion)

Metrics per solver:
    accuracy          — classification accuracy on EMNIST test set
    solver_energy     — QUBO objective value (lower = better solution)
    solver_time       — wall-clock solve time (all 10 classes, 1 seed)
    n_rams_active     — average active RAMs per class

The comparison answers:
    • Are dwave-neal and OpenJij SA consistent?  (reproducibility check)
    • Does SQA find different energies?          (landscape exploration)
    • Do energy differences translate to accuracy differences?  (robustness)
    • Is the formulation backend-agnostic?       (portability claim)

Usage
-----
    python experiments/exp07_solver_comparison.py
    python experiments/exp07_solver_comparison.py --k_ratios 0.8
    python experiments/exp07_solver_comparison.py --seeds 1 2 3
    python experiments/exp07_solver_comparison.py --fresh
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
from qubo_wizard.inference import predict_sparse
from qubo_wizard.qubo import build_qubo_for_all_classes
from qubo_wizard.redundancy import compute_redundancy_matrix
from qubo_wizard.solver import (
    OpenJijSASolver,
    OpenJijSQASolver,
    SimulatedAnnealingSolver,
)
from qubo_wizard.utility import compute_margin_utility
from qubo_wizard.wisard import WiSARD


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

SOLVER_NAMES = ["neal_sa", "openjij_sa", "openjij_sqa"]
CHECKPOINT_NAME = "exp07_checkpoint.csv"


# ------------------------------------------------------------------
# Checkpoint helpers  (same pattern as exp05/exp06)
# ------------------------------------------------------------------

def _done_key(seed: int, k_ratio: float, method: str) -> tuple:
    return (seed, float("nan") if k_ratio is None else float(k_ratio), method)


def load_checkpoint(path: Path) -> tuple[pd.DataFrame, set]:
    if not path.exists():
        return pd.DataFrame(), set()
    df = pd.read_csv(path)
    done: set = set()
    for _, row in df.iterrows():
        k = float("nan") if pd.isna(row["k_ratio"]) else float(row["k_ratio"])
        done.add((int(row["seed"]), k, str(row["method"])))
    return df, done


def is_done(done: set, seed: int, k_ratio, method: str) -> bool:
    if k_ratio is None:
        return any(s == seed and pd.isna(k) and m == method for s, k, m in done)
    return _done_key(seed, k_ratio, method) in done


def append_checkpoint(path: Path, row: dict) -> None:
    df_row = pd.DataFrame([row])
    write_header = not path.exists()
    df_row.to_csv(path, mode="a", header=write_header, index=False)


# ------------------------------------------------------------------
# Data loading  (identical to exp05/exp06)
# ------------------------------------------------------------------

def load_emnist(cfg: dict) -> tuple:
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
        for i in tqdm(range(min(n, len(ds))), desc=f"  Loading {name}", leave=False):
            img, lbl = ds[i]
            X.append(img.numpy().reshape(-1).astype(np.float32))
            y.append(lbl)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    X_tf, y_tall = ds_to_numpy(train_ds, train_size, "train")
    X_ef, y_test = ds_to_numpy(test_ds,  test_size,  "test")

    X_tall = (X_tf > threshold).astype(np.uint8)
    X_test = (X_ef > threshold).astype(np.uint8)

    X_train, X_val, y_train, y_val = train_test_split(
        X_tall, y_tall,
        test_size=val_split, random_state=42, stratify=y_tall,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ------------------------------------------------------------------
# Timing helper
# ------------------------------------------------------------------

def measure(func, *args, **kwargs):
    tracemalloc.start()
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    tracemalloc.stop()
    return result, elapsed


# ------------------------------------------------------------------
# Summary computation
# ------------------------------------------------------------------

def compute_solver_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    baselines = df[df["method"] == "baseline"].set_index("seed")["accuracy"]
    rows = []

    b = df[df["method"] == "baseline"]
    if not b.empty:
        rows.append({
            "k_ratio":         float("nan"),
            "method":          "baseline",
            "acc_mean":        b["accuracy"].mean(),
            "acc_std":         b["accuracy"].std(),
            "delta_mean":      0.0,
            "delta_std":       0.0,
            "n_rams_mean":     b["n_rams_active"].mean(),
            "reduction_pct":   0.0,
            "energy_mean":     float("nan"),
            "energy_std":      float("nan"),
            "solve_time_mean": float("nan"),
            "inf_time_mean":   b["inference_time_s"].mean(),
        })

    for k_ratio in sorted(df["k_ratio"].dropna().unique()):
        for method in SOLVER_NAMES:
            sub = df[(df["k_ratio"] == k_ratio) & (df["method"] == method)]
            if sub.empty:
                continue
            deltas = sub["accuracy"].values - sub["seed"].map(baselines).values
            rows.append({
                "k_ratio":         k_ratio,
                "method":          method,
                "acc_mean":        sub["accuracy"].mean(),
                "acc_std":         sub["accuracy"].std(),
                "delta_mean":      deltas.mean(),
                "delta_std":       deltas.std(),
                "n_rams_mean":     sub["n_rams_active"].mean(),
                "reduction_pct":   sub["reduction_pct"].mean(),
                "energy_mean":     sub["solver_energy_mean"].mean(),
                "energy_std":      sub["solver_energy_mean"].std(),
                "solve_time_mean": sub["solve_time_s"].mean(),
                "inf_time_mean":   sub["inference_time_s"].mean(),
            })

    return pd.DataFrame(rows)


def print_solver_summary(summary: pd.DataFrame, n_seeds: int) -> None:
    print()
    print("=" * 100)
    print(f"  SOLVER COMPARISON SUMMARY  (n_seeds={n_seeds})")
    print("=" * 100)
    print(f"  {'k':>5}  {'solver':>15}  {'acc':>8}  {'std':>7}  "
          f"{'Δbase':>7}  {'energy':>10}  {'time(s)':>8}  {'RAMs':>5}")
    print("  " + "-" * 96)
    for _, row in summary.iterrows():
        k     = "  —" if pd.isna(row["k_ratio"]) else f"{row['k_ratio']:.2f}"
        d     = "       —" if row["method"] == "baseline" else f"{row['delta_mean']:+.4f}"
        eng   = "         —" if np.isnan(row["energy_mean"]) else f"{row['energy_mean']:>10.2f}"
        t_sol = "       —" if np.isnan(row["solve_time_mean"]) else f"{row['solve_time_mean']:>8.1f}"
        print(f"  {k:>5}  {row['method']:>15}  {row['acc_mean']:>8.4f}  "
              f"{row['acc_std']:>7.4f}  {d:>7}  {eng}  {t_sol}  "
              f"{row['n_rams_mean']:>5.1f}")
    print("=" * 100)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cfg  = load_config(args.config)
    qcfg = cfg["qubo"]
    wcfg = cfg["wisard"]

    address_size = wcfg["address_size"]
    batch_size   = wcfg["batch_size"]
    seeds        = args.seeds    if args.seeds    else wcfg["seeds"]
    k_ratios     = args.k_ratios if args.k_ratios else [0.8]
    alpha        = qcfg["alpha"]
    beta         = qcfg["beta"]
    lam          = qcfg["lam"]
    num_reads    = qcfg["num_reads"]
    num_sweeps   = qcfg["num_sweeps"]

    ckpt_path = _ROOT / "results" / "csv" / CHECKPOINT_NAME

    if args.fresh and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"Deleted checkpoint: {ckpt_path.relative_to(_ROOT)}")

    print("=" * 70)
    print("  QUBO-WiSARD — Solver Comparison  (exp07)")
    print("=" * 70)
    print(f"  Solvers   : {SOLVER_NAMES}")
    print(f"  seeds     : {seeds}")
    print(f"  k_ratios  : {k_ratios}")
    print(f"  α={alpha}  β={beta}  λ={lam}  |  "
          f"num_reads={num_reads}  num_sweeps={num_sweeps}")
    print(f"  checkpoint: {ckpt_path.relative_to(_ROOT)}")
    print()
    print("  NOTE: All solvers receive IDENTICAL QUBO matrices per class.")
    print("        Differences in outcome reflect solver behaviour only.")

    _, done = load_checkpoint(ckpt_path)
    if done:
        print(f"  Resuming — {len(done)} result(s) already in checkpoint.\n")

    print("\nLoading EMNIST...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_emnist(cfg)
    n_classes = len(np.unique(y_train))
    n_train, n_val, n_test = len(X_train), len(X_val), len(X_test)
    print(f"  Train={X_train.shape}  Val={X_val.shape}  Test={X_test.shape}\n")

    # Instantiate all three solvers with identical hyperparameters
    solvers = {
        "neal_sa":     SimulatedAnnealingSolver(num_reads=num_reads, num_sweeps=num_sweeps),
        "openjij_sa":  OpenJijSASolver(num_reads=num_reads, num_sweeps=num_sweeps),
        "openjij_sqa": OpenJijSQASolver(num_reads=num_reads, num_sweeps=num_sweeps),
    }

    t_start = time.perf_counter()

    for seed in seeds:
        print(f"\n{'─' * 70}")
        print(f"  Seed {seed}")
        print(f"{'─' * 70}")

        # ── 1. Train WiSARD ───────────────────────────────────────────────────
        model = WiSARD(
            input_size=X_train.shape[1],
            address_size=address_size,
            seed=seed,
        )
        _, t_train = measure(model.fit, X_train, y_train, verbose=True)
        n_rams = model.n_rams

        # ── 2. Baseline ───────────────────────────────────────────────────────
        if not is_done(done, seed, None, "baseline"):
            y_base, t_inf_base = measure(model.predict, X_test, batch_size, True)
            acc_base = accuracy_score(y_test, y_base)

            append_checkpoint(ckpt_path, {
                "seed": seed, "k_ratio": float("nan"), "method": "baseline",
                "n_rams": n_rams, "k": float("nan"),
                "accuracy": round(acc_base, 4), "n_rams_active": n_rams,
                "reduction_pct": 0.0,
                "solver_energy_mean": float("nan"),
                "solver_energy_std": float("nan"),
                "solve_time_s": float("nan"),
                "inference_time_s": round(t_inf_base, 4),
                "train_time_s": round(t_train, 4),
                "act_time_s": float("nan"),
                "util_time_s": float("nan"),
                "red_time_s": float("nan"),
                "alpha": float("nan"), "beta": float("nan"), "lam": float("nan"),
                "num_reads": float("nan"), "num_sweeps": float("nan"),
                "train_size": n_train, "val_size": n_val, "test_size": n_test,
            })
            done.add(_done_key(seed, None, "baseline"))
            print(f"  [baseline]  acc={acc_base:.4f}  "
                  f"train={t_train:.2f}s  predict={t_inf_base:.2f}s")
        else:
            df_ckpt, _ = load_checkpoint(ckpt_path)
            row_b = df_ckpt[
                (df_ckpt["seed"] == seed) & (df_ckpt["method"] == "baseline")
            ]
            acc_base = float(row_b["accuracy"].iloc[0]) if not row_b.empty else float("nan")
            print(f"  [baseline]  already done  (acc={acc_base:.4f})")

        # ── 3. Activation tensor + U + R (shared across solvers) ─────────────
        need_any = any(
            not is_done(done, seed, k, s)
            for k in k_ratios
            for s in SOLVER_NAMES
        )

        if need_any:
            A, t_act  = measure(build_activation_tensor, model, X_val)
            U, t_util = measure(compute_margin_utility, A, y_val, normalize=True)
            R, t_red  = measure(compute_redundancy_matrix, A, absolute=True)
            print(f"  [A/U/R]  t_act={t_act:.2f}s  "
                  f"t_util={t_util:.3f}s  t_red={t_red:.3f}s")
        else:
            A = U = R = None
            t_act = t_util = t_red = float("nan")

        # ── 4. k_ratio loop ───────────────────────────────────────────────────
        for k_ratio in k_ratios:
            k = max(1, int(k_ratio * n_rams))
            print(f"\n  ── k_ratio={k_ratio}  k={k}/{n_rams} ──")

            # Build QUBO matrices ONCE — identical input for all solvers
            qubo_by_class = build_qubo_for_all_classes(
                U, R, alpha=alpha, beta=beta, lam=lam, k_ratio=k_ratio,
            )

            # ── Solve with each solver ─────────────────────────────────────────
            for solver_name, solver in solvers.items():
                if is_done(done, seed, k_ratio, solver_name):
                    df_ckpt, _ = load_checkpoint(ckpt_path)
                    row_s = df_ckpt[
                        (df_ckpt["seed"] == seed) &
                        (df_ckpt["k_ratio"] == k_ratio) &
                        (df_ckpt["method"] == solver_name)
                    ]
                    if not row_s.empty:
                        print(f"    {solver_name:<15} already done  "
                              f"(acc={row_s['accuracy'].iloc[0]:.4f})")
                    continue

                weights = np.zeros((n_classes, n_rams), dtype=np.uint8)
                energies: list[float] = []
                t_solve_0 = time.perf_counter()

                for c_idx in range(n_classes):
                    res = solver.solve(
                        qubo_by_class[c_idx],
                        num_vars=n_rams,
                        seed=1000 + c_idx,
                    )
                    weights[c_idx] = res.weights
                    energies.append(res.energy)

                t_solve = time.perf_counter() - t_solve_0

                y_pred, t_inf = measure(
                    predict_sparse, model, X_test, weights, batch_size, True
                )
                acc     = accuracy_score(y_test, y_pred)
                avg_act = float(weights.sum(axis=1).mean())
                red_pct = 100.0 * (1 - avg_act / n_rams)

                append_checkpoint(ckpt_path, {
                    "seed": seed, "k_ratio": k_ratio, "method": solver_name,
                    "n_rams": n_rams, "k": k,
                    "accuracy": round(acc, 4),
                    "n_rams_active": round(avg_act, 2),
                    "reduction_pct": round(red_pct, 2),
                    "solver_energy_mean": round(float(np.mean(energies)), 4),
                    "solver_energy_std":  round(float(np.std(energies)),  4),
                    "solve_time_s":       round(t_solve, 2),
                    "inference_time_s":   round(t_inf, 4),
                    "train_time_s":       round(t_train, 4),
                    "act_time_s":         round(t_act, 4),
                    "util_time_s":        round(t_util, 4),
                    "red_time_s":         round(t_red, 4),
                    "alpha": alpha, "beta": beta, "lam": lam,
                    "num_reads": num_reads, "num_sweeps": num_sweeps,
                    "train_size": n_train, "val_size": n_val, "test_size": n_test,
                })
                done.add(_done_key(seed, k_ratio, solver_name))

                print(f"    {solver_name:<15}  acc={acc:.4f}  "
                      f"Δ={acc - acc_base:+.4f}  "
                      f"energy={np.mean(energies):.2f}±{np.std(energies):.2f}  "
                      f"RAMs={avg_act:.1f}  solve={t_solve:.1f}s")

    # --- Final summary --------------------------------------------------------
    t_total = time.perf_counter() - t_start
    print(f"\n\nAll done.  Total wall time: {t_total / 60:.1f} min")

    df_final, _ = load_checkpoint(ckpt_path)
    summary = compute_solver_summary(df_final)
    print_solver_summary(summary, n_seeds=len(seeds))

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = _ROOT / cfg["results"]["csv_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    detail_path  = out_dir / f"exp07_solver_comparison_detailed_{ts}.csv"
    summary_path = out_dir / f"exp07_solver_comparison_summary_{ts}.csv"

    df_final.to_csv(detail_path,  index=False)
    summary.to_csv(summary_path,  index=False)

    print(f"\n  Detailed  : {detail_path.relative_to(_ROOT)}")
    print(f"  Summary   : {summary_path.relative_to(_ROOT)}")
    print(f"  Checkpoint: {ckpt_path.relative_to(_ROOT)}")


# ------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Solver comparison: dwave-neal vs OpenJij SA vs OpenJij SQA"
    )
    p.add_argument("--config",   type=Path,  default=_ROOT / "configs" / "default.yaml")
    p.add_argument("--seeds",    type=int,   nargs="+", default=None)
    p.add_argument("--k_ratios", type=float, nargs="+", default=None,
                   help="k_ratios (default: [0.8])")
    p.add_argument("--fresh", action="store_true",
                   help="Delete checkpoint and start from scratch.")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
