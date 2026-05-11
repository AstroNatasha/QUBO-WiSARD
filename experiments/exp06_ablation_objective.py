#!/usr/bin/env python3
"""
exp06_ablation_objective.py

Ablation study of the QUBO objective function components.

Five methods compared at the same sparsity level k = floor(κ × n_rams):

  baseline             WiSARD with all RAMs (no selection)
  random               Uniformly random k-RAM selection per class
  utility_only         Greedy top-k by discriminative utility (no solver)
                         E(w) = -α Σ U_r w_r  — exact argmin via sorting
  utility_cardinality  QUBO: utility + cardinality only (β=0)
                         E(w) = -α Σ U_r w_r + λ(Σ w_r - k)²
  full_qubo            Full QUBO: all three terms
                         E(w) = -α Σ U_r w_r + β Σ R_rs w_r w_s + λ(Σ w_r - k)²

Scientific questions:
  Q1. Does the redundancy term improve accuracy over cardinality-only QUBO?
      → Compare utility_cardinality vs full_qubo
  Q2. Does the full formulation outperform all simplified variants?
      → Compare all 5 methods
  Q3. Is the QUBO gain purely from sparsity or from inter-RAM interactions?
      → Compare random vs utility_only vs full_qubo (same k, different strategy)

Ablation chain (incremental gain of each component):
  baseline → random                   : cost of compression (sparsity effect)
  random → utility_only               : discriminative utility
  utility_only → utility_cardinality  : cardinality constraint enforcement
  utility_cardinality → full_qubo     : redundancy penalization

Usage
-----
  python experiments/exp06_ablation_objective.py
  python experiments/exp06_ablation_objective.py --k_ratios 0.8
  python experiments/exp06_ablation_objective.py --seeds 1 2 3 --k_ratios 0.6 0.8 0.9
  python experiments/exp06_ablation_objective.py --fresh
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
from qubo_wizard.qubo import build_qubo_matrix
from qubo_wizard.redundancy import compute_redundancy_matrix
from qubo_wizard.solver import SimulatedAnnealingSolver
from qubo_wizard.utility import compute_margin_utility
from qubo_wizard.wisard import WiSARD


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

METHODS = [
    "baseline",
    "random",
    "utility_only",
    "utility_cardinality",
    "full_qubo",
]

CHECKPOINT_NAME = "exp06_checkpoint.csv"


# ------------------------------------------------------------------
# Checkpoint helpers  (same pattern as exp05)
# ------------------------------------------------------------------

def _done_key(seed: int, k_ratio, method: str) -> tuple:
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
# Data loading  (identical to exp05)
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
# Greedy top-k selection  (utility_only)
# ------------------------------------------------------------------

def greedy_utility_weights(U: np.ndarray, k: int) -> np.ndarray:
    """
    Select top-k RAMs per class by discriminative utility score.

    This is the exact argmin of E(w) = -α Σ U_r w_r subject to Σ w_r = k
    (linear objective, no off-diagonal interactions → greedy is optimal).

    Parameters
    ----------
    U : ndarray [n_classes, n_rams]  normalised to [0, 1]
    k : int  number of RAMs to select per class

    Returns
    -------
    weights : ndarray [n_classes, n_rams] uint8
    """
    n_classes, n_rams = U.shape
    weights = np.zeros((n_classes, n_rams), dtype=np.uint8)
    for c in range(n_classes):
        top_k = np.argsort(-U[c])[:k]
        weights[c, top_k] = 1
    return weights


# ------------------------------------------------------------------
# Per-class QUBO solve helper
# ------------------------------------------------------------------

def _solve_all_classes(
    U: np.ndarray,
    R: np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    k: int,
    solver: SimulatedAnnealingSolver,
    n_classes: int,
    n_rams: int,
) -> tuple[np.ndarray, list[float], float]:
    """Build + solve QUBO for all classes. Returns (weights, energies, elapsed_s)."""
    weights = np.zeros((n_classes, n_rams), dtype=np.uint8)
    energies: list[float] = []
    t0 = time.perf_counter()
    for c_idx in range(n_classes):
        Q = build_qubo_matrix(U[c_idx], R, alpha=alpha, beta=beta, lam=lam, k=k)
        res = solver.solve(Q, num_vars=n_rams, seed=1000 + c_idx)
        weights[c_idx] = res.weights
        energies.append(res.energy)
    return weights, energies, time.perf_counter() - t0


# ------------------------------------------------------------------
# Summary computation  (exp06 version, mirrors exp05 structure)
# ------------------------------------------------------------------

def compute_ablation_summary(df: pd.DataFrame) -> pd.DataFrame:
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
        for method in [m for m in METHODS if m != "baseline"]:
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


def print_ablation_summary(summary: pd.DataFrame, n_seeds: int) -> None:
    print()
    print("=" * 94)
    print(f"  ABLATION SUMMARY  (n_seeds={n_seeds})")
    print("=" * 94)
    print(f"  {'k':>5}  {'method':>22}  {'acc':>8}  {'std':>7}  "
          f"{'Δbase':>7}  {'±':>6}  {'RAMs':>5}  {'red%':>6}")
    print("  " + "-" * 90)
    for _, row in summary.iterrows():
        k = "  —" if pd.isna(row["k_ratio"]) else f"{row['k_ratio']:.2f}"
        d = "   —" if row["method"] == "baseline" else f"{row['delta_mean']:+.4f}"
        ds = "   —" if row["method"] == "baseline" else f"{row['delta_std']:.4f}"
        r  = "  —" if row["method"] == "baseline" else f"{row['reduction_pct']:.1f}%"
        print(f"  {k:>5}  {row['method']:>22}  {row['acc_mean']:>8.4f}  "
              f"{row['acc_std']:>7.4f}  {d:>7}  {ds:>6}  "
              f"{row['n_rams_mean']:>5.1f}  {r:>6}")
    print("=" * 94)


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
    k_ratios     = args.k_ratios if args.k_ratios else qcfg["k_ratios"]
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
    print("  QUBO-WiSARD — Ablation Study: Objective Function Components")
    print("=" * 70)
    print(f"  Methods   : {METHODS}")
    print(f"  seeds     : {seeds}")
    print(f"  k_ratios  : {k_ratios}")
    print(f"  α={alpha}  β={beta}  λ={lam}  |  "
          f"num_reads={num_reads}  num_sweeps={num_sweeps}")
    print(f"  checkpoint: {ckpt_path.relative_to(_ROOT)}")

    _, done = load_checkpoint(ckpt_path)
    if done:
        print(f"  Resuming — {len(done)} result(s) already in checkpoint.\n")

    print("\nLoading EMNIST...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_emnist(cfg)
    n_classes = len(np.unique(y_train))
    n_train, n_val, n_test = len(X_train), len(X_val), len(X_test)
    print(f"  Train={X_train.shape}  Val={X_val.shape}  Test={X_test.shape}\n")

    solver  = SimulatedAnnealingSolver(num_reads=num_reads, num_sweeps=num_sweeps)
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

        # ── 2. Baseline (all RAMs) ────────────────────────────────────────────
        if not is_done(done, seed, None, "baseline"):
            y_base, t_inf_base = measure(model.predict, X_test, batch_size, True)
            acc_base = accuracy_score(y_test, y_base)

            append_checkpoint(ckpt_path, {
                "seed": seed, "k_ratio": float("nan"), "method": "baseline",
                "n_rams": n_rams, "k": float("nan"),
                "accuracy": round(acc_base, 4), "n_rams_active": n_rams,
                "reduction_pct": 0.0,
                "solver_energy_mean": float("nan"), "solve_time_s": float("nan"),
                "inference_time_s": round(t_inf_base, 4),
                "train_time_s": round(t_train, 4),
                "act_time_s": float("nan"), "util_time_s": float("nan"),
                "red_time_s": float("nan"),
                "alpha_used": float("nan"), "beta_used": float("nan"),
                "lam_used": float("nan"), "num_reads": float("nan"),
                "num_sweeps": float("nan"),
                "train_size": n_train, "val_size": n_val, "test_size": n_test,
            })
            done.add(_done_key(seed, None, "baseline"))
            print(f"  [baseline]  acc={acc_base:.4f}  RAMs={n_rams}  "
                  f"train={t_train:.2f}s  predict={t_inf_base:.2f}s")
        else:
            df_ckpt, _ = load_checkpoint(ckpt_path)
            row_b = df_ckpt[
                (df_ckpt["seed"] == seed) & (df_ckpt["method"] == "baseline")
            ]
            acc_base = float(row_b["accuracy"].iloc[0]) if not row_b.empty else float("nan")
            print(f"  [baseline]  already done  (acc={acc_base:.4f})")

        # ── 3. Activation tensor + U + R  (shared across k_ratios) ───────────
        non_baseline = [m for m in METHODS if m != "baseline"]
        need_any = any(
            not is_done(done, seed, k, m)
            for k in k_ratios
            for m in non_baseline
        )

        if need_any:
            A, t_act  = measure(build_activation_tensor, model, X_val)
            U, t_util = measure(compute_margin_utility, A, y_val, normalize=True)
            R, t_red  = measure(compute_redundancy_matrix, A, absolute=True)
            print(f"  [A/U/R]  A{A.shape}  t_act={t_act:.2f}s  "
                  f"t_util={t_util:.3f}s  t_red={t_red:.3f}s")
        else:
            A = U = R = None
            t_act = t_util = t_red = float("nan")

        # ── 4. k_ratio loop ───────────────────────────────────────────────────
        for k_ratio in k_ratios:
            k = max(1, int(k_ratio * n_rams))
            print(f"\n  ── k_ratio={k_ratio}  k={k}/{n_rams} ──")

            # ── Random ────────────────────────────────────────────────────────
            if not is_done(done, seed, k_ratio, "random"):
                weights_r = random_baseline_weights(n_classes, n_rams, k_ratio, seed=seed)
                y_rand, t_inf_r = measure(
                    predict_sparse, model, X_test, weights_r, batch_size, True
                )
                acc_rand = accuracy_score(y_test, y_rand)
                avg_r = float(weights_r.sum(axis=1).mean())
                red_r = 100.0 * (1 - avg_r / n_rams)

                append_checkpoint(ckpt_path, {
                    "seed": seed, "k_ratio": k_ratio, "method": "random",
                    "n_rams": n_rams, "k": k,
                    "accuracy": round(acc_rand, 4), "n_rams_active": round(avg_r, 2),
                    "reduction_pct": round(red_r, 2),
                    "solver_energy_mean": float("nan"), "solve_time_s": float("nan"),
                    "inference_time_s": round(t_inf_r, 4),
                    "train_time_s": round(t_train, 4),
                    "act_time_s": float("nan"), "util_time_s": float("nan"),
                    "red_time_s": float("nan"),
                    "alpha_used": float("nan"), "beta_used": float("nan"),
                    "lam_used": float("nan"), "num_reads": float("nan"),
                    "num_sweeps": float("nan"),
                    "train_size": n_train, "val_size": n_val, "test_size": n_test,
                })
                done.add(_done_key(seed, k_ratio, "random"))
                print(f"    random               acc={acc_rand:.4f}  "
                      f"Δ={acc_rand - acc_base:+.4f}  RAMs={avg_r:.1f}")

            # ── Utility only (greedy top-k) ────────────────────────────────────
            if not is_done(done, seed, k_ratio, "utility_only"):
                t0_g = time.perf_counter()
                weights_u = greedy_utility_weights(U, k)
                t_greedy  = time.perf_counter() - t0_g

                # Energy under the utility-only objective: E = -α Σ U_r w_r
                energies_u = [
                    float(-alpha * U[c, weights_u[c] == 1].sum())
                    for c in range(n_classes)
                ]

                y_util, t_inf_u = measure(
                    predict_sparse, model, X_test, weights_u, batch_size, True
                )
                acc_util = accuracy_score(y_test, y_util)
                avg_u = float(weights_u.sum(axis=1).mean())
                red_u = 100.0 * (1 - avg_u / n_rams)

                append_checkpoint(ckpt_path, {
                    "seed": seed, "k_ratio": k_ratio, "method": "utility_only",
                    "n_rams": n_rams, "k": k,
                    "accuracy": round(acc_util, 4), "n_rams_active": round(avg_u, 2),
                    "reduction_pct": round(red_u, 2),
                    "solver_energy_mean": round(float(np.mean(energies_u)), 4),
                    "solve_time_s": round(t_greedy, 6),
                    "inference_time_s": round(t_inf_u, 4),
                    "train_time_s": round(t_train, 4),
                    "act_time_s": round(t_act, 4), "util_time_s": round(t_util, 4),
                    "red_time_s": float("nan"),
                    "alpha_used": alpha, "beta_used": 0.0, "lam_used": 0.0,
                    "num_reads": float("nan"), "num_sweeps": float("nan"),
                    "train_size": n_train, "val_size": n_val, "test_size": n_test,
                })
                done.add(_done_key(seed, k_ratio, "utility_only"))
                print(f"    utility_only         acc={acc_util:.4f}  "
                      f"Δ={acc_util - acc_base:+.4f}  RAMs={avg_u:.1f}  "
                      f"t={t_greedy:.4f}s")

            # ── Utility + Cardinality  (β=0 QUBO) ─────────────────────────────
            if not is_done(done, seed, k_ratio, "utility_cardinality"):
                weights_uc, energies_uc, t_solve_uc = _solve_all_classes(
                    U, R, alpha=alpha, beta=0.0, lam=lam, k=k,
                    solver=solver, n_classes=n_classes, n_rams=n_rams,
                )
                y_uc, t_inf_uc = measure(
                    predict_sparse, model, X_test, weights_uc, batch_size, True
                )
                acc_uc = accuracy_score(y_test, y_uc)
                avg_uc = float(weights_uc.sum(axis=1).mean())
                red_uc = 100.0 * (1 - avg_uc / n_rams)

                append_checkpoint(ckpt_path, {
                    "seed": seed, "k_ratio": k_ratio, "method": "utility_cardinality",
                    "n_rams": n_rams, "k": k,
                    "accuracy": round(acc_uc, 4), "n_rams_active": round(avg_uc, 2),
                    "reduction_pct": round(red_uc, 2),
                    "solver_energy_mean": round(float(np.mean(energies_uc)), 4),
                    "solve_time_s": round(t_solve_uc, 2),
                    "inference_time_s": round(t_inf_uc, 4),
                    "train_time_s": round(t_train, 4),
                    "act_time_s": round(t_act, 4), "util_time_s": round(t_util, 4),
                    "red_time_s": round(t_red, 4),
                    "alpha_used": alpha, "beta_used": 0.0, "lam_used": lam,
                    "num_reads": num_reads, "num_sweeps": num_sweeps,
                    "train_size": n_train, "val_size": n_val, "test_size": n_test,
                })
                done.add(_done_key(seed, k_ratio, "utility_cardinality"))
                print(f"    utility_cardinality  acc={acc_uc:.4f}  "
                      f"Δ={acc_uc - acc_base:+.4f}  RAMs={avg_uc:.1f}  "
                      f"solve={t_solve_uc:.1f}s  energy={np.mean(energies_uc):.2f}")

            # ── Full QUBO ─────────────────────────────────────────────────────
            if not is_done(done, seed, k_ratio, "full_qubo"):
                weights_fq, energies_fq, t_solve_fq = _solve_all_classes(
                    U, R, alpha=alpha, beta=beta, lam=lam, k=k,
                    solver=solver, n_classes=n_classes, n_rams=n_rams,
                )
                y_fq, t_inf_fq = measure(
                    predict_sparse, model, X_test, weights_fq, batch_size, True
                )
                acc_fq = accuracy_score(y_test, y_fq)
                avg_fq = float(weights_fq.sum(axis=1).mean())
                red_fq = 100.0 * (1 - avg_fq / n_rams)

                append_checkpoint(ckpt_path, {
                    "seed": seed, "k_ratio": k_ratio, "method": "full_qubo",
                    "n_rams": n_rams, "k": k,
                    "accuracy": round(acc_fq, 4), "n_rams_active": round(avg_fq, 2),
                    "reduction_pct": round(red_fq, 2),
                    "solver_energy_mean": round(float(np.mean(energies_fq)), 4),
                    "solve_time_s": round(t_solve_fq, 2),
                    "inference_time_s": round(t_inf_fq, 4),
                    "train_time_s": round(t_train, 4),
                    "act_time_s": round(t_act, 4), "util_time_s": round(t_util, 4),
                    "red_time_s": round(t_red, 4),
                    "alpha_used": alpha, "beta_used": beta, "lam_used": lam,
                    "num_reads": num_reads, "num_sweeps": num_sweeps,
                    "train_size": n_train, "val_size": n_val, "test_size": n_test,
                })
                done.add(_done_key(seed, k_ratio, "full_qubo"))
                print(f"    full_qubo            acc={acc_fq:.4f}  "
                      f"Δ={acc_fq - acc_base:+.4f}  RAMs={avg_fq:.1f}  "
                      f"solve={t_solve_fq:.1f}s  energy={np.mean(energies_fq):.2f}")

    # --- Final summary --------------------------------------------------------
    t_total = time.perf_counter() - t_start
    print(f"\n\nAll done.  Total wall time: {t_total / 60:.1f} min")

    df_final, _ = load_checkpoint(ckpt_path)
    summary = compute_ablation_summary(df_final)
    print_ablation_summary(summary, n_seeds=len(seeds))

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = _ROOT / cfg["results"]["csv_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    detail_path  = out_dir / f"exp06_ablation_objective_detailed_{ts}.csv"
    summary_path = out_dir / f"exp06_ablation_objective_summary_{ts}.csv"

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
        description="Ablation study of the QUBO objective function components"
    )
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "default.yaml")
    p.add_argument("--seeds",    type=int,   nargs="+", default=None,
                   help="Seeds to run (overrides config).")
    p.add_argument("--k_ratios", type=float, nargs="+", default=None,
                   help="k_ratios to sweep (overrides config).")
    p.add_argument("--fresh", action="store_true",
                   help="Delete checkpoint and start from scratch.")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
