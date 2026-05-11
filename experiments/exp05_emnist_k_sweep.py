#!/usr/bin/env python3
"""
QUBO-WiSARD — multi-seed, multi-k experiment on EMNIST digits.

Reproduces the main table from the paper:
    WiSARD baseline vs QUBO-WiSARD vs random selection
    seeds = [1, 2, 3, 4, 5],  k_ratios = [0.6, 0.8, 0.9]

Resumable: a checkpoint CSV accumulates results. If interrupted, re-running
the script automatically skips completed (seed, k_ratio, method) triples.

Usage
-----
python experiments/exp05_emnist_k_sweep.py
python experiments/exp05_emnist_k_sweep.py --seeds 1 2 3  --k_ratios 0.8 0.9
python experiments/exp05_emnist_k_sweep.py --fresh          # discard checkpoint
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
# Checkpoint helpers
# ------------------------------------------------------------------

_CKPT_KEY = ("seed", "k_ratio", "method")   # columns that uniquely identify a row

def _done_key(seed: int, k_ratio, method: str) -> tuple:
    return (seed, float("nan") if k_ratio is None else float(k_ratio), method)


def load_checkpoint(path: Path) -> tuple[pd.DataFrame, set]:
    """Load checkpoint CSV and return (DataFrame, set of done keys)."""
    if not path.exists():
        return pd.DataFrame(), set()
    df = pd.read_csv(path)
    done = set()
    for _, row in df.iterrows():
        k = float("nan") if pd.isna(row["k_ratio"]) else float(row["k_ratio"])
        done.add((int(row["seed"]), k, str(row["method"])))
    return df, done


def is_done(done: set, seed: int, k_ratio, method: str) -> bool:
    key = _done_key(seed, k_ratio, method)
    # NaN != NaN so we need a manual check for baseline rows
    if k_ratio is None:
        return any(
            s == seed and pd.isna(k) and m == method
            for s, k, m in done
        )
    return key in done


def append_checkpoint(path: Path, row: dict) -> None:
    """Append one result row to the checkpoint file (atomic per row)."""
    df_row = pd.DataFrame([row])
    write_header = not path.exists()
    df_row.to_csv(path, mode="a", header=write_header, index=False)


# ------------------------------------------------------------------
# Data loading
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

def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-(k_ratio, method) aggregates over seeds.

    delta = accuracy - baseline_accuracy for the same seed.
    Baseline rows have k_ratio = NaN.
    """
    if df.empty:
        return pd.DataFrame()

    # Build per-seed baseline lookup
    baselines = (
        df[df["method"] == "baseline"]
        .set_index("seed")["accuracy"]
    )

    rows = []

    # Baseline summary (k_ratio = NaN)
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
            "solve_time_mean": float("nan"),
            "inf_time_mean":   b["inference_time_s"].mean(),
        })

    # QUBO and random per k_ratio
    for k_ratio in sorted(df["k_ratio"].dropna().unique()):
        for method in ["qubo", "random"]:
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
                "solve_time_mean": sub["solve_time_s"].mean() if "solve_time_s" in sub else float("nan"),
                "inf_time_mean":   sub["inference_time_s"].mean(),
            })

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Print summary table
# ------------------------------------------------------------------

def print_summary(summary: pd.DataFrame, n_seeds: int) -> None:
    print()
    print("=" * 76)
    print(f"  SUMMARY TABLE  (n_seeds={n_seeds})")
    print("=" * 76)
    print(f"  {'k_ratio':>7}  {'method':>8}  {'acc_mean':>8}  {'acc_std':>7}  "
          f"{'delta':>7}  {'±':>6}  {'RAMs':>5}  {'reduction':>9}")
    print("  " + "-" * 72)

    for _, row in summary.iterrows():
        k = "  —" if pd.isna(row["k_ratio"]) else f"{row['k_ratio']:.2f}"
        delta_str = "  —" if row["method"] == "baseline" else f"{row['delta_mean']:+.4f}"
        delta_std = "  —" if row["method"] == "baseline" else f"{row['delta_std']:.4f}"
        red_str   = "   —" if row["method"] == "baseline" else f"{row['reduction_pct']:.1f}%"
        print(
            f"  {k:>7}  {row['method']:>8}  {row['acc_mean']:>8.4f}  "
            f"{row['acc_std']:>7.4f}  {delta_str:>7}  {delta_std:>6}  "
            f"{row['n_rams_mean']:>5.1f}  {red_str:>9}"
        )
    print("=" * 76)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    qcfg = cfg["qubo"]
    wcfg = cfg["wisard"]

    address_size = wcfg["address_size"]
    batch_size   = wcfg["batch_size"]
    seeds        = args.seeds    if args.seeds    else wcfg["seeds"]
    k_ratios     = args.k_ratios if args.k_ratios else qcfg["k_ratios"]
    alpha        = qcfg["alpha"]
    beta         = qcfg["beta"]
    lam          = qcfg["lam"]
    num_reads    = qcfg["num_reads"]
    num_sweeps   = qcfg["num_sweeps"]

    ckpt_path = _ROOT / "results" / "csv" / "exp05_checkpoint.csv"

    if args.fresh and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"Deleted checkpoint: {ckpt_path.relative_to(_ROOT)}")

    print("=" * 70)
    print("  QUBO-WiSARD — Multi-seed Multi-k Sweep")
    print("=" * 70)
    print(f"  seeds     : {seeds}")
    print(f"  k_ratios  : {k_ratios}")
    print(f"  addr_size : {address_size}  |  num_reads={num_reads}  num_sweeps={num_sweeps}")
    print(f"  checkpoint: {ckpt_path.relative_to(_ROOT)}")

    # --- Load checkpoint ---
    _, done = load_checkpoint(ckpt_path)
    n_done = len(done)
    if n_done:
        print(f"  Resuming — {n_done} result(s) already in checkpoint.\n")

    # --- Load EMNIST once ---
    print("\nLoading EMNIST...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_emnist(cfg)
    n_classes = len(np.unique(y_train))
    print(f"  Train={X_train.shape}  Val={X_val.shape}  Test={X_test.shape}\n")

    solver = SimulatedAnnealingSolver(num_reads=num_reads, num_sweeps=num_sweeps)

    # --- Main loop ---
    total = len(seeds) * (1 + len(k_ratios) * 2)  # baseline + qubo + random per k
    completed = n_done
    t_start = time.perf_counter()

    for seed in seeds:
        print(f"\n{'─' * 70}")
        print(f"  Seed {seed}")
        print(f"{'─' * 70}")

        # ── 1. Train WiSARD ──────────────────────────────────────────────────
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

            row_base = {
                "seed":             seed,
                "k_ratio":          float("nan"),
                "method":           "baseline",
                "n_rams":           n_rams,
                "k":                float("nan"),
                "accuracy":         round(acc_base,  4),
                "n_rams_active":    n_rams,
                "reduction_pct":    0.0,
                "solver_energy_mean": float("nan"),
                "solve_time_s":     float("nan"),
                "inference_time_s": round(t_inf_base, 4),
                "train_time_s":     round(t_train, 4),
                "act_time_s":       float("nan"),
                "util_time_s":      float("nan"),
                "red_time_s":       float("nan"),
            }
            append_checkpoint(ckpt_path, row_base)
            done.add(_done_key(seed, None, "baseline"))
            completed += 1
            print(f"  [baseline] acc={acc_base:.4f}  RAMs={n_rams}  "
                  f"train={t_train:.2f}s  predict={t_inf_base:.2f}s")
        else:
            # Still need baseline acc for delta reporting; read from checkpoint
            df_ckpt, _ = load_checkpoint(ckpt_path)
            row_b = df_ckpt[(df_ckpt["seed"] == seed) & (df_ckpt["method"] == "baseline")]
            acc_base = float(row_b["accuracy"].iloc[0]) if not row_b.empty else float("nan")
            print(f"  [baseline] already done  (acc={acc_base:.4f})")

        # ── 3. Activation tensor + U + R (shared across k_ratios) ────────────
        need_any = any(
            not is_done(done, seed, k, m)
            for k in k_ratios
            for m in ("qubo", "random")
        )

        if need_any:
            A, t_act   = measure(build_activation_tensor, model, X_val)
            U, t_util  = measure(compute_margin_utility, A, y_val, normalize=True)
            R, t_red   = measure(compute_redundancy_matrix, A, absolute=True)
            print(f"  [A/U/R]  A{A.shape}  t_act={t_act:.2f}s  "
                  f"t_util={t_util:.3f}s  t_red={t_red:.3f}s")
        else:
            A = U = R = None
            t_act = t_util = t_red = float("nan")

        # ── 4. k_ratio loop ───────────────────────────────────────────────────
        for k_ratio in k_ratios:
            k = max(1, int(k_ratio * n_rams))

            qubo_done   = is_done(done, seed, k_ratio, "qubo")
            random_done = is_done(done, seed, k_ratio, "random")

            if qubo_done and random_done:
                print(f"  [k={k_ratio}] already done — skip")
                continue

            print(f"\n  ── k_ratio={k_ratio}  k={k}/{n_rams} ──")

            # Build QUBO matrices (fast)
            qubo_by_class = build_qubo_for_all_classes(
                U, R, alpha=alpha, beta=beta, lam=lam, k_ratio=k_ratio,
            )

            # ── QUBO solve ───────────────────────────────────────────────────
            if not qubo_done:
                weights_q = np.zeros((n_classes, n_rams), dtype=np.uint8)
                energies  = []
                t_solve_0 = time.perf_counter()

                for c_idx in range(n_classes):
                    res = solver.solve(
                        qubo_by_class[c_idx],
                        num_vars=n_rams,
                        seed=1000 + c_idx,
                    )
                    weights_q[c_idx] = res.weights
                    energies.append(res.energy)

                t_solve = time.perf_counter() - t_solve_0

                y_qubo, t_inf_q = measure(
                    predict_sparse, model, X_test, weights_q, batch_size, True
                )
                acc_qubo = accuracy_score(y_test, y_qubo)
                avg_active = float(weights_q.sum(axis=1).mean())
                reduction  = 100.0 * (1 - avg_active / n_rams)

                row_q = {
                    "seed":             seed,
                    "k_ratio":          k_ratio,
                    "method":           "qubo",
                    "n_rams":           n_rams,
                    "k":                k,
                    "accuracy":         round(acc_qubo,  4),
                    "n_rams_active":    round(avg_active, 2),
                    "reduction_pct":    round(reduction,  2),
                    "solver_energy_mean": round(float(np.mean(energies)), 4),
                    "solve_time_s":     round(t_solve,   2),
                    "inference_time_s": round(t_inf_q,   4),
                    "train_time_s":     round(t_train,   4),
                    "act_time_s":       round(t_act,     4),
                    "util_time_s":      round(t_util,    4),
                    "red_time_s":       round(t_red,     4),
                }
                append_checkpoint(ckpt_path, row_q)
                done.add(_done_key(seed, k_ratio, "qubo"))
                completed += 1

                delta_q = acc_qubo - acc_base
                print(f"    qubo   acc={acc_qubo:.4f}  delta={delta_q:+.4f}  "
                      f"RAMs={avg_active:.1f}/{n_rams}  solve={t_solve:.1f}s")

            # ── Random baseline ───────────────────────────────────────────────
            if not random_done:
                weights_r = random_baseline_weights(n_classes, n_rams, k_ratio, seed=seed)
                y_rand, t_inf_r = measure(
                    predict_sparse, model, X_test, weights_r, batch_size, True
                )
                acc_rand = accuracy_score(y_test, y_rand)
                avg_rand = float(weights_r.sum(axis=1).mean())
                red_rand = 100.0 * (1 - avg_rand / n_rams)

                row_r = {
                    "seed":             seed,
                    "k_ratio":          k_ratio,
                    "method":           "random",
                    "n_rams":           n_rams,
                    "k":                k,
                    "accuracy":         round(acc_rand, 4),
                    "n_rams_active":    round(avg_rand,  2),
                    "reduction_pct":    round(red_rand,  2),
                    "solver_energy_mean": float("nan"),
                    "solve_time_s":     float("nan"),
                    "inference_time_s": round(t_inf_r,  4),
                    "train_time_s":     round(t_train,  4),
                    "act_time_s":       float("nan"),
                    "util_time_s":      float("nan"),
                    "red_time_s":       float("nan"),
                }
                append_checkpoint(ckpt_path, row_r)
                done.add(_done_key(seed, k_ratio, "random"))
                completed += 1

                delta_r = acc_rand - acc_base
                print(f"    random acc={acc_rand:.4f}  delta={delta_r:+.4f}  "
                      f"RAMs={avg_rand:.1f}/{n_rams}")

    # --- Final summary ---
    t_total = time.perf_counter() - t_start
    print(f"\n\nAll done.  Total wall time: {t_total/60:.1f} min")

    df_final, _ = load_checkpoint(ckpt_path)
    summary = compute_summary(df_final)
    print_summary(summary, n_seeds=len(seeds))

    # Save final CSVs
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = _ROOT / cfg["results"]["csv_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    detail_path  = out_dir / f"exp05_emnist_k_sweep_detailed_{ts}.csv"
    summary_path = out_dir / f"exp05_emnist_k_sweep_summary_{ts}.csv"

    df_final.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"\n  Detailed : {detail_path.relative_to(_ROOT)}")
    print(f"  Summary  : {summary_path.relative_to(_ROOT)}")
    print(f"  Checkpoint kept at: {ckpt_path.relative_to(_ROOT)}")


# ------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QUBO-WiSARD multi-seed multi-k sweep on EMNIST digits"
    )
    parser.add_argument(
        "--config", type=Path, default=_ROOT / "configs" / "default.yaml",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Seeds to run (overrides config). E.g. --seeds 1 2 3",
    )
    parser.add_argument(
        "--k_ratios", type=float, nargs="+", default=None,
        help="k_ratios to sweep (overrides config). E.g. --k_ratios 0.6 0.8",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Delete checkpoint and start from scratch.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
