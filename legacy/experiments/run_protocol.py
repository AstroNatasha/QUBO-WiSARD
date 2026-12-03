#!/usr/bin/env python3
"""
QUBO-WiSARD — self-contained protocol runner with live progress reporting.

Runs the SAME experiment as exp05 (WiSARD baseline vs Random selection vs
QUBO-WiSARD, multi-seed, multi-k) but parameterised by a protocol directory that
holds its own config.yaml and receives its own results. This lets every protocol
of the Dataset x address_size factorial coexist for direct comparison — none
overwrites the others.

The QUBO formulation, objective function and solver are imported unchanged from
the library; only the dataset and address_size differ between protocols.

Progress monitoring
-------------------
A ProgressReporter writes, after every experiment:
  - a progress JSON file (protocol, dataset, address_size, seed, k, stage,
    completed/total, percentage, ETA);
  - a line to a log file;
and prints the PID + log/json locations before starting, plus a final DONE line.

Usage
-----
python experiments/run_protocol.py --protocol emnist_address28
python experiments/run_protocol.py --protocol mnist_address10 --seeds 1 --k_ratios 0.8
python experiments/run_protocol.py --protocol mnist_address10 --fresh
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
# Progress reporting
# ------------------------------------------------------------------

def _fmt_eta(seconds) -> str:
    if seconds is None:
        return "n/a"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def experiments_in(seeds, k_ratios) -> int:
    """baseline (1) + qubo+random per k_ratio, per seed."""
    return len(seeds) * (1 + len(k_ratios) * 2)


class ProgressReporter:
    """Writes live progress to JSON + log files and stdout. Shared across one or
    more protocols (the orchestrator passes the same reporter to each run_one)."""

    def __init__(self, total: int, progress_paths, log_path, title: str):
        self.total = int(total)
        self.progress_paths = [Path(p) for p in progress_paths]
        self.log_path = Path(log_path)
        self.title = title
        self.completed = 0     # incl. skipped (resume)
        self.executed = 0      # actually computed this run (for ETA rate)
        self.t0 = time.perf_counter()
        self.started_at = datetime.now()
        self.current: dict = {}
        self.pid = os.getpid()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        for p in self.progress_paths:
            p.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, msg: str) -> None:
        line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def _eta(self):
        if self.executed == 0:
            return None
        elapsed = time.perf_counter() - self.t0
        rate = elapsed / self.executed
        return rate * (self.total - self.completed)

    def _write(self, status: str) -> None:
        eta = self._eta()
        data = {
            "title": self.title, "pid": self.pid, "status": status,
            "protocol": self.current.get("protocol"),
            "dataset": self.current.get("dataset"),
            "address_size": self.current.get("address_size"),
            "current_seed": self.current.get("seed"),
            "current_k": self.current.get("k"),
            "stage": self.current.get("stage"),
            "completed": self.completed, "total": self.total,
            "percentage": round(100.0 * self.completed / self.total, 2) if self.total else 0.0,
            "executed_this_run": self.executed,
            "elapsed_s": round(time.perf_counter() - self.t0, 1),
            "eta_s": round(eta, 1) if eta is not None else None,
            "eta_human": _fmt_eta(eta),
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        txt = json.dumps(data, indent=2)
        for p in self.progress_paths:
            p.write_text(txt)

    def announce(self) -> None:
        print("\n" + "=" * 80)
        print(f"  PROGRESS MONITORING — {self.title}")
        print("=" * 80)
        print(f"  PID            : {self.pid}")
        print(f"  Progress JSON  : {self.progress_paths[0]}")
        print(f"  Progress log   : {self.log_path}")
        print(f"  Total experiments: {self.total}")
        print(f"  Monitor with   : watch -n2 cat {self.progress_paths[0]}")
        print(f"                   tail -f {self.log_path}")
        print("=" * 80)
        self._log(f"START {self.title} pid={self.pid} total={self.total}")
        self._write("starting")

    def begin(self, *, protocol, dataset, address_size, seed, k, stage) -> None:
        self.current = {"protocol": protocol, "dataset": dataset,
                        "address_size": address_size, "seed": seed, "k": k, "stage": stage}
        self._log(f"BEGIN {protocol} a={address_size} seed={seed} k={k} stage={stage} "
                  f"[{self.completed}/{self.total}]")
        self._write("running")

    def complete(self, *, executed: bool = True, info: str = "") -> None:
        self.completed += 1
        if executed:
            self.executed += 1
        eta = self._eta()
        pct = 100.0 * self.completed / self.total if self.total else 0.0
        self._log(f"DONE  {self.current.get('stage')} {info} "
                  f"[{self.completed}/{self.total} {pct:.1f}%] eta={_fmt_eta(eta)}")
        self._write("running")
        print(f"    » progress {self.completed}/{self.total} ({pct:.1f}%)  ETA {_fmt_eta(eta)}")

    def finish(self) -> None:
        ts = datetime.now().isoformat(timespec="seconds")
        self.current["stage"] = "finished"
        self._log(f"DONE-ALL {self.title} completed={self.completed}/{self.total} at {ts}")
        self._write("done")
        print(f"\n  ✅ DONE — {self.title}  ({self.completed}/{self.total})  at {ts}")


# ------------------------------------------------------------------
# Data loading — EMNIST digits OR MNIST, selected by cfg["dataset"]["name"]
# ------------------------------------------------------------------

def load_dataset(cfg: dict) -> tuple:
    """Load and binarise EMNIST-digits or MNIST according to the config.

    Both datasets are 28x28 (784 input bits) with 10 classes, so the rest of the
    pipeline is identical. The only difference is which torchvision class is used.
    """
    from torchvision import transforms
    from tqdm.auto import tqdm

    name       = cfg["dataset"]["name"].lower()
    threshold  = cfg["dataset"]["threshold"]
    train_size = cfg["dataset"]["train_size"]
    test_size  = cfg["dataset"]["test_size"]
    val_split  = cfg["dataset"]["val_split"]
    data_dir   = _ROOT / "data" / "raw"

    transform = transforms.ToTensor()

    if name in ("emnist_digits", "emnist"):
        from torchvision.datasets import EMNIST
        train_ds = EMNIST(root=data_dir, split="digits", train=True,  download=True, transform=transform)
        test_ds  = EMNIST(root=data_dir, split="digits", train=False, download=True, transform=transform)
    elif name == "mnist":
        from torchvision.datasets import MNIST
        train_ds = MNIST(root=data_dir, train=True,  download=True, transform=transform)
        test_ds  = MNIST(root=data_dir, train=False, download=True, transform=transform)
    else:
        raise ValueError(f"Unknown dataset name: {cfg['dataset']['name']!r} "
                         f"(expected 'emnist_digits' or 'mnist')")

    def ds_to_numpy(ds, n, desc):
        X, y = [], []
        for i in tqdm(range(min(n, len(ds))), desc=f"  Loading {desc}", leave=False):
            img, lbl = ds[i]
            X.append(img.numpy().reshape(-1).astype(np.float32))
            y.append(lbl)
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
# Checkpoint helpers (resumable)
# ------------------------------------------------------------------

def load_checkpoint(path: Path) -> tuple[pd.DataFrame, set]:
    if not path.exists():
        return pd.DataFrame(), set()
    df = pd.read_csv(path)
    done = set()
    for _, row in df.iterrows():
        k = float("nan") if pd.isna(row["k_ratio"]) else float(row["k_ratio"])
        done.add((int(row["seed"]), k, str(row["method"])))
    return df, done


def is_done(done: set, seed: int, k_ratio, method: str) -> bool:
    if k_ratio is None:
        return any(s == seed and pd.isna(k) and m == method for s, k, m in done)
    return (seed, float(k_ratio), method) in done


def append_checkpoint(path: Path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def _key(seed, k_ratio, method):
    return (seed, float("nan") if k_ratio is None else float(k_ratio), method)


def measure(func, *args, **kwargs):
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - t0


# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------

def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    baselines = df[df["method"] == "baseline"].set_index("seed")["accuracy"]
    rows = []
    b = df[df["method"] == "baseline"]
    if not b.empty:
        rows.append({
            "k_ratio": float("nan"), "method": "baseline",
            "acc_mean": b["accuracy"].mean(), "acc_std": b["accuracy"].std(),
            "delta_mean": 0.0, "delta_std": 0.0,
            "n_rams_mean": b["n_rams_active"].mean(), "reduction_pct": 0.0,
            "solve_time_mean": float("nan"), "train_time_mean": b["train_time_s"].mean(),
            "inf_time_mean": b["inference_time_s"].mean(),
        })
    for k_ratio in sorted(df["k_ratio"].dropna().unique()):
        for method in ["qubo", "random"]:
            sub = df[(df["k_ratio"] == k_ratio) & (df["method"] == method)]
            if sub.empty:
                continue
            deltas = sub["accuracy"].values - sub["seed"].map(baselines).values
            rows.append({
                "k_ratio": k_ratio, "method": method,
                "acc_mean": sub["accuracy"].mean(), "acc_std": sub["accuracy"].std(),
                "delta_mean": deltas.mean(), "delta_std": deltas.std(),
                "n_rams_mean": sub["n_rams_active"].mean(),
                "reduction_pct": sub["reduction_pct"].mean(),
                "solve_time_mean": sub["solve_time_s"].mean() if "solve_time_s" in sub else float("nan"),
                "train_time_mean": sub["train_time_s"].mean(),
                "inf_time_mean": sub["inference_time_s"].mean(),
            })
    return pd.DataFrame(rows)


def print_summary(summary: pd.DataFrame, n_seeds: int) -> None:
    print("\n" + "=" * 80)
    print(f"  SUMMARY  (n_seeds={n_seeds})")
    print("=" * 80)
    print(f"  {'k':>5}  {'method':>8}  {'acc':>8}  {'std':>7}  {'delta':>8}  "
          f"{'RAMs':>5}  {'reduc':>7}  {'solve_s':>8}")
    print("  " + "-" * 74)
    for _, r in summary.iterrows():
        k = "  —" if pd.isna(r["k_ratio"]) else f"{r['k_ratio']:.2f}"
        delta = "  —" if r["method"] == "baseline" else f"{r['delta_mean']:+.4f}"
        red = "   —" if r["method"] == "baseline" else f"{r['reduction_pct']:.1f}%"
        solve = "  —" if pd.isna(r["solve_time_mean"]) else f"{r['solve_time_mean']:.2f}"
        print(f"  {k:>5}  {r['method']:>8}  {r['acc_mean']:>8.4f}  {r['acc_std']:>7.4f}  "
              f"{delta:>8}  {r['n_rams_mean']:>5.1f}  {red:>7}  {solve:>8}")
    print("=" * 80)


# ------------------------------------------------------------------
# Core: run one protocol (optionally reporting into a shared reporter)
# ------------------------------------------------------------------

def run_one(protocol: str, seeds=None, k_ratios=None, fresh: bool = False,
            reporter: ProgressReporter | None = None) -> dict:
    proto_dir = _ROOT / "experiments" / protocol
    cfg_path = proto_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    wcfg, qcfg = cfg["wisard"], cfg["qubo"]
    address_size = wcfg["address_size"]
    batch_size   = wcfg["batch_size"]
    seeds        = seeds    if seeds    else wcfg["seeds"]
    k_ratios     = k_ratios if k_ratios else qcfg["k_ratios"]
    alpha, beta, lam = qcfg["alpha"], qcfg["beta"], qcfg["lam"]
    num_reads, num_sweeps = qcfg["num_reads"], qcfg["num_sweeps"]
    dataset_name = cfg["dataset"]["name"]

    out_dir = proto_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.csv"
    if fresh and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"Deleted checkpoint: {ckpt_path}")

    print("\n" + "=" * 80)
    print(f"  PROTOCOL: {protocol}")
    print("=" * 80)
    print(f"  dataset   : {dataset_name}")
    print(f"  addr_size : {address_size}")
    print(f"  seeds     : {seeds}")
    print(f"  k_ratios  : {k_ratios}")
    print(f"  solver    : SA num_reads={num_reads} num_sweeps={num_sweeps}")

    _, done = load_checkpoint(ckpt_path)

    print("\nLoading dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_dataset(cfg)
    n_classes = len(np.unique(y_train))
    input_size = X_train.shape[1]
    print(f"  Train={X_train.shape}  Val={X_val.shape}  Test={X_test.shape}  classes={n_classes}")

    solver = SimulatedAnnealingSolver(num_reads=num_reads, num_sweeps=num_sweeps)
    t_start = time.perf_counter()
    n_rams_global = None

    def rep_begin(seed, k, stage):
        if reporter:
            reporter.begin(protocol=protocol, dataset=dataset_name,
                           address_size=address_size, seed=seed, k=k, stage=stage)

    def rep_complete(executed=True, info=""):
        if reporter:
            reporter.complete(executed=executed, info=info)

    for seed in seeds:
        print(f"\n{'─'*70}\n  Seed {seed}\n{'─'*70}")
        model = WiSARD(input_size=input_size, address_size=address_size, seed=seed)
        _, t_train = measure(model.fit, X_train, y_train, verbose=False)
        n_rams = model.n_rams
        n_rams_global = n_rams
        print(f"  trained: n_rams={n_rams}  train_time={t_train:.2f}s  mem={model.memory!r}")

        # Baseline
        rep_begin(seed, None, "baseline")
        if not is_done(done, seed, None, "baseline"):
            y_base, t_inf = measure(model.predict, X_test, batch_size, False)
            acc = accuracy_score(y_test, y_base)
            append_checkpoint(ckpt_path, {
                "seed": seed, "k_ratio": float("nan"), "method": "baseline",
                "n_rams": n_rams, "k": float("nan"), "accuracy": round(acc, 4),
                "n_rams_active": n_rams, "reduction_pct": 0.0,
                "solve_time_s": float("nan"), "inference_time_s": round(t_inf, 4),
                "train_time_s": round(t_train, 4),
            })
            done.add(_key(seed, None, "baseline"))
            print(f"  [baseline] acc={acc:.4f}  RAMs={n_rams}  predict={t_inf:.2f}s")
            acc_base = acc
            rep_complete(True, f"baseline acc={acc:.4f}")
        else:
            df_c, _ = load_checkpoint(ckpt_path)
            rb = df_c[(df_c["seed"] == seed) & (df_c["method"] == "baseline")]
            acc_base = float(rb["accuracy"].iloc[0]) if not rb.empty else float("nan")
            print(f"  [baseline] already done (acc={acc_base:.4f})")
            rep_complete(False, "baseline skip")

        # Shared A/U/R
        need = any(not is_done(done, seed, k, m) for k in k_ratios for m in ("qubo", "random"))
        if need:
            A, _ = measure(build_activation_tensor, model, X_val)
            U, _ = measure(lambda: compute_margin_utility(A, y_val, normalize=True))
            R, _ = measure(lambda: compute_redundancy_matrix(A, absolute=True))
        else:
            A = U = R = None

        for k_ratio in k_ratios:
            k = max(1, int(k_ratio * n_rams))
            qubo_by_class = None
            if not (is_done(done, seed, k_ratio, "qubo") and is_done(done, seed, k_ratio, "random")):
                qubo_by_class = build_qubo_for_all_classes(U, R, alpha=alpha, beta=beta, lam=lam, k_ratio=k_ratio)
                print(f"\n  ── k={k_ratio}  ({k}/{n_rams} RAMs) ──")

            # QUBO
            rep_begin(seed, k_ratio, f"qubo k={k_ratio}")
            if not is_done(done, seed, k_ratio, "qubo"):
                weights_q = np.zeros((n_classes, n_rams), dtype=np.uint8)
                energies = []
                t0 = time.perf_counter()
                for c in range(n_classes):
                    res = solver.solve(qubo_by_class[c], num_vars=n_rams, seed=1000 + c)
                    weights_q[c] = res.weights
                    energies.append(res.energy)
                t_solve = time.perf_counter() - t0
                y_q, t_inf_q = measure(predict_sparse, model, X_test, weights_q, batch_size, False)
                acc_q = accuracy_score(y_test, y_q)
                avg_active = float(weights_q.sum(axis=1).mean())
                reduction = 100.0 * (1 - avg_active / n_rams)
                append_checkpoint(ckpt_path, {
                    "seed": seed, "k_ratio": k_ratio, "method": "qubo",
                    "n_rams": n_rams, "k": k, "accuracy": round(acc_q, 4),
                    "n_rams_active": round(avg_active, 2), "reduction_pct": round(reduction, 2),
                    "solve_time_s": round(t_solve, 2), "inference_time_s": round(t_inf_q, 4),
                    "train_time_s": round(t_train, 4),
                })
                done.add(_key(seed, k_ratio, "qubo"))
                print(f"    qubo   acc={acc_q:.4f}  delta={acc_q-acc_base:+.4f}  "
                      f"RAMs={avg_active:.1f}/{n_rams}  solve={t_solve:.1f}s")
                rep_complete(True, f"qubo k={k_ratio} acc={acc_q:.4f}")
            else:
                rep_complete(False, f"qubo k={k_ratio} skip")

            # Random
            rep_begin(seed, k_ratio, f"random k={k_ratio}")
            if not is_done(done, seed, k_ratio, "random"):
                weights_r = random_baseline_weights(n_classes, n_rams, k_ratio, seed=seed)
                y_r, t_inf_r = measure(predict_sparse, model, X_test, weights_r, batch_size, False)
                acc_r = accuracy_score(y_test, y_r)
                avg_r = float(weights_r.sum(axis=1).mean())
                red_r = 100.0 * (1 - avg_r / n_rams)
                append_checkpoint(ckpt_path, {
                    "seed": seed, "k_ratio": k_ratio, "method": "random",
                    "n_rams": n_rams, "k": k, "accuracy": round(acc_r, 4),
                    "n_rams_active": round(avg_r, 2), "reduction_pct": round(red_r, 2),
                    "solve_time_s": float("nan"), "inference_time_s": round(t_inf_r, 4),
                    "train_time_s": round(t_train, 4),
                })
                done.add(_key(seed, k_ratio, "random"))
                print(f"    random acc={acc_r:.4f}  delta={acc_r-acc_base:+.4f}  RAMs={avg_r:.1f}/{n_rams}")
                rep_complete(True, f"random k={k_ratio} acc={acc_r:.4f}")
            else:
                rep_complete(False, f"random k={k_ratio} skip")

    t_total = time.perf_counter() - t_start
    print(f"\n{protocol}: wall time {t_total/60:.2f} min")

    df_final, _ = load_checkpoint(ckpt_path)
    summary = compute_summary(df_final)
    print_summary(summary, n_seeds=len(seeds))

    df_final.to_csv(out_dir / "results_detailed.csv", index=False)
    summary.to_csv(out_dir / "results_summary.csv", index=False)

    n_rams = n_rams_global
    meta = {
        "protocol": protocol, "dataset": dataset_name, "address_size": address_size,
        "input_size": input_size, "n_classes": n_classes,
        "n_rams_per_class": n_rams, "qubo_variables_per_class": n_rams,
        "qubo_total_variables": n_rams * n_classes,
        "qubo_couplers_per_class": n_rams * (n_rams - 1) // 2,
        "addresses_per_ram": 2 ** address_size,
        "dense_memory_bytes": n_classes * n_rams * (2 ** address_size) * 2,
        "search_space_per_class_log2": n_rams,
        "k_ratios": list(k_ratios), "seeds": list(seeds),
        "solver": {"type": "simulated_annealing", "num_reads": num_reads, "num_sweeps": num_sweeps},
        "wall_time_min": round(t_total / 60, 3),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"  Detailed : {(out_dir/'results_detailed.csv').relative_to(_ROOT)}")
    print(f"  Summary  : {(out_dir/'results_summary.csv').relative_to(_ROOT)}")
    print(f"  Meta     : {(out_dir/'meta.json').relative_to(_ROOT)}")
    return meta


# ------------------------------------------------------------------
# CLI (single protocol)
# ------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    proto_dir = _ROOT / "experiments" / args.protocol
    with open(proto_dir / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    seeds = args.seeds if args.seeds else cfg["wisard"]["seeds"]
    k_ratios = args.k_ratios if args.k_ratios else cfg["qubo"]["k_ratios"]

    out_dir = proto_dir / "results"
    reporter = ProgressReporter(
        total=experiments_in(seeds, k_ratios),
        progress_paths=[out_dir / "progress.json"],
        log_path=out_dir / "run.log",
        title=args.protocol,
    )
    reporter.announce()
    run_one(args.protocol, seeds=seeds, k_ratios=k_ratios, fresh=args.fresh, reporter=reporter)
    reporter.finish()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QUBO-WiSARD protocol runner")
    p.add_argument("--protocol", required=True,
                   help="Protocol dir under experiments/ (e.g. emnist_address28, mnist_address10)")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--k_ratios", type=float, nargs="+", default=None)
    p.add_argument("--fresh", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
