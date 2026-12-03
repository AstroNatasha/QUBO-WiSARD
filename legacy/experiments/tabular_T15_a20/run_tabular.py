#!/usr/bin/env python3
"""
Tabular QUBO-WiSARD benchmark — protocol T=15, address_size=20.

SEPARATE from the MNIST/EMNIST image protocol. This experiment applies the
QUBO-WiSARD pipeline to low-dimensional tabular datasets using the configuration
derived in experiments/tabular_feasibility/ (Leandro Santiago's guidance):

    binary WiSARD response, bleach=1
    uniform thermometer encoding, T=15
    address_size = 20
    sparse RAM backend (SparseRAMMemory, the WiSARD default)
    kappa in {0.6, 0.8, 0.9}
    seeds [1,2,3,4,5]
    alpha=3.0, beta=0.2, lambda=1.5
    simulated annealing, num_reads=500, num_sweeps=2000  (same as image experiments)

The QUBO formulation, utility (margin) and redundancy (|corr|) definitions are
imported UNCHANGED from src/qubo_wizard/. Nothing is tuned per dataset.

Datasets (OpenML): PenDigits, Letter Recognition, Satimage.

Tabular thermometer
-------------------
Tabular features are neither in [0,1] nor comparable across columns, so each
feature is min-max scaled to [0,1] using TRAIN statistics only, then expanded
with a *uniform* thermometer of T ordered bits at interior thresholds
    tau_i = (i+1)/(T+1),  i = 0..T-1
(bit_i = 1 iff x > tau_i). Interior thresholds avoid the degenerate always-0 /
always-1 bits that tau=0 or tau=1 would produce. The scaler is fit on train and
frozen for val/test (no leakage). Effective dimensionality is n_features * T,
identical to the structural feasibility table.

Outputs
-------
Per dataset (experiments/tabular_T15_a20/<Dataset>/):
    results_detailed.csv, results_summary.csv, meta.json, report.md
Global (experiments/tabular_T15_a20/):
    tabular_summary.csv, tabular_summary.tex, tabular_report.md,
    benchmark.log, progress.json

Usage:
    .venv/bin/python experiments/tabular_T15_a20/run_tabular.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from qubo_wizard.activation import build_activation_tensor
from qubo_wizard.inference import predict_sparse, random_baseline_weights
from qubo_wizard.qubo import build_qubo_for_all_classes
from qubo_wizard.redundancy import compute_redundancy_matrix
from qubo_wizard.solver import SimulatedAnnealingSolver
from qubo_wizard.utility import compute_margin_utility
from qubo_wizard.wisard import WiSARD

# --------------------------------------------------------------------------
# Fixed tabular protocol (identical across all datasets — no per-dataset tuning)
# --------------------------------------------------------------------------
T = 15
ADDRESS_SIZE = 20
RESPONSE = "binary"
BLEACH = 1
SEEDS = [1, 2, 3, 4, 5]
K_RATIOS = [0.6, 0.8, 0.9]
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
SOLVER_BASE_SEED = 1000            # per-class solver seed = SOLVER_BASE_SEED + c
TEST_SIZE = 0.25
VAL_SPLIT = 0.2
SPLIT_SEED = 42                    # fixed split; seeds vary only the WiSARD mapping
BATCH = 512
R_MIN_GATE = 10                    # stop a dataset if RAMs/class < 10

DATASETS = {
    "PenDigits":         ("pendigits", 1),
    "LetterRecognition": ("letter", 1),
    "Satimage":          ("satimage", 1),
}

OUT = _ROOT / "experiments" / "tabular_T15_a20"
CACHE = _ROOT / "data" / "cache"


# --------------------------------------------------------------------------
# Logging / progress (self-contained; does not touch image experiment files)
# --------------------------------------------------------------------------
class Reporter:
    def __init__(self, total: int, log_path: Path, progress_path: Path, title: str):
        self.total = total
        self.done = 0
        self.log_path = log_path
        self.progress_path = progress_path
        self.title = title
        self.t0 = time.perf_counter()
        log_path.write_text("")  # fresh log for this run

    def _ts(self) -> str:
        return datetime.now().isoformat(timespec="seconds")

    def log(self, msg: str) -> None:
        line = f"[{self._ts()}] {msg}"
        print(line)
        with self.log_path.open("a") as f:
            f.write(line + "\n")

    def step(self, msg: str) -> None:
        self.done += 1
        pct = 100.0 * self.done / self.total if self.total else 100.0
        elapsed = time.perf_counter() - self.t0
        self.log(f"[{self.done}/{self.total} {pct:.1f}%] {msg}")
        self.progress_path.write_text(json.dumps(dict(
            title=self.title, done=self.done, total=self.total,
            pct=round(pct, 2), elapsed_s=round(elapsed, 1),
            updated_at=self._ts(),
        ), indent=2))

    def finish(self) -> None:
        self.log(f"DONE-ALL {self.title} completed={self.done}/{self.total} "
                 f"wall={(time.perf_counter()-self.t0)/60:.2f} min")


def measure(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0


# --------------------------------------------------------------------------
# Data + tabular thermometer
# --------------------------------------------------------------------------
def thermometer_tabular(Xn: np.ndarray, T: int) -> np.ndarray:
    """Uniform thermometer on min-max-scaled input Xn in [0,1]. T bits/feature."""
    taus = (np.arange(T) + 1.0) / (T + 1.0)           # interior thresholds
    bits = (Xn[..., None] > taus).astype(np.uint8)     # [N, d, T]
    return bits.reshape(Xn.shape[0], -1)               # [N, d*T]


def load_splits(oml_name: str, version: int):
    """Fetch dataset, integer-encode labels, stratified train/val/test split,
    per-feature min-max scaling fit on train, thermometer T=15 encoding."""
    d = fetch_openml(oml_name, version=version, as_frame=False,
                     parser="liac-arff", data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))   # -> ints 0..C-1
    n_samples, n_features = X.shape
    n_classes = int(len(np.unique(y)))

    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SPLIT, random_state=SPLIT_SEED, stratify=y_tv)

    # Per-feature min-max scaler fit on TRAIN only, frozen for val/test.
    mins = X_tr.min(axis=0)
    span = X_tr.max(axis=0) - mins
    span[span == 0] = 1.0                              # guard constant features

    def enc(Xarr):
        Xn = np.clip((Xarr - mins) / span, 0.0, 1.0)
        return thermometer_tabular(Xn, T)

    Xtr_b, Xval_b, Xte_b = enc(X_tr), enc(X_val), enc(X_te)
    dims = dict(n_samples=n_samples, n_features=n_features, n_classes=n_classes,
                d_eff=int(Xtr_b.shape[1]),
                n_train=int(len(y_tr)), n_val=int(len(y_val)), n_test=int(len(y_te)))
    return (Xtr_b, Xval_b, Xte_b, y_tr, y_val, y_te), dims


# --------------------------------------------------------------------------
# Per-dataset run
# --------------------------------------------------------------------------
def run_dataset(name: str, oml_name: str, version: int, rep: Reporter) -> dict:
    ds_dir = OUT / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    rep.log(f"===== dataset {name} (openml={oml_name} v{version}) =====")

    (Xtr, Xval, Xte, ytr, yval, yte), dims = load_splits(oml_name, version)
    d_eff = dims["d_eff"]
    R_expected = d_eff // ADDRESS_SIZE
    couplers = R_expected * (R_expected - 1) // 2

    rep.log(f"  VERIFY {name}: samples={dims['n_samples']} features={dims['n_features']} "
            f"classes={dims['n_classes']} | d_eff(T={T})={d_eff} "
            f"RAMs/class(a={ADDRESS_SIZE})={R_expected} vars/class={R_expected} "
            f"couplers/class={couplers} | train={dims['n_train']} val={dims['n_val']} test={dims['n_test']}")

    if R_expected < R_MIN_GATE:
        rep.log(f"  SKIP {name}: RAMs/class R={R_expected} < {R_MIN_GATE} — degenerate; not run.")
        return dict(dataset=name, status="skipped",
                    reason=f"R={R_expected} < {R_MIN_GATE}", dims=dims,
                    R=R_expected, couplers_per_class=couplers, rows=[])

    solver = SimulatedAnnealingSolver(num_reads=NUM_READS, num_sweeps=NUM_SWEEPS)
    rows: list[dict] = []
    ds_t0 = time.perf_counter()

    for seed in SEEDS:
        model = WiSARD(input_size=d_eff, address_size=ADDRESS_SIZE, seed=seed,
                       response=RESPONSE, bleach=BLEACH)
        (_, t_train) = measure(model.fit, Xtr, ytr, False)
        R = model.n_rams
        n_classes = len(model.classes_)
        assert R == R_expected, f"R mismatch {R}!={R_expected}"

        # ---- Full WiSARD baseline ----
        yb, t_inf_b = measure(model.predict, Xte, BATCH, False)
        acc_base = accuracy_score(yte, yb)
        rows.append(dict(dataset=name, seed=seed, method="baseline",
                         k_ratio=np.nan, k=R, n_rams=R,
                         qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
                         accuracy=round(acc_base, 4), rams_kept=float(R),
                         ram_reduction_pct=0.0, qubo_opt_time_s=np.nan,
                         train_time_s=round(t_train, 4), act_time_s=np.nan,
                         util_time_s=np.nan, red_time_s=np.nan,
                         inference_time_s=round(t_inf_b, 4),
                         total_runtime_s=round(t_train + t_inf_b, 4)))
        rep.step(f"{name} seed{seed} baseline acc={acc_base:.4f} (R={R})")

        # ---- shared activation / utility / redundancy (computed once per seed) ----
        A, t_act = measure(build_activation_tensor, model, Xval)
        U, t_util = measure(lambda: compute_margin_utility(A, yval, normalize=True))
        Rm, t_red = measure(lambda: compute_redundancy_matrix(A, absolute=True))

        for k_ratio in K_RATIOS:
            k = max(1, int(k_ratio * R))
            qubo = build_qubo_for_all_classes(U, Rm, alpha=ALPHA, beta=BETA,
                                              lam=LAM, k_ratio=k_ratio)
            # ---- QUBO-WiSARD ----
            w = np.zeros((n_classes, R), np.uint8)
            energies = []
            t0 = time.perf_counter()
            for c in range(n_classes):
                res = solver.solve(qubo[c], num_vars=R, seed=SOLVER_BASE_SEED + c)
                w[c] = res.weights
                energies.append(res.energy)
            t_solve = time.perf_counter() - t0
            yq, t_inf_q = measure(predict_sparse, model, Xte, w, BATCH, False)
            acc_q = accuracy_score(yte, yq)
            active_q = float(w.sum(1).mean())
            red_q = 100.0 * (1.0 - active_q / R)

            # ---- Random RAM selection (same k) ----
            wr = random_baseline_weights(n_classes, R, k_ratio, seed=seed)
            yr, t_inf_r = measure(predict_sparse, model, Xte, wr, BATCH, False)
            acc_r = accuracy_score(yte, yr)
            active_r = float(wr.sum(1).mean())
            red_r = 100.0 * (1.0 - active_r / R)

            shared = t_act + t_util + t_red
            rows.append(dict(dataset=name, seed=seed, method="qubo",
                             k_ratio=k_ratio, k=k, n_rams=R,
                             qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
                             accuracy=round(acc_q, 4), rams_kept=round(active_q, 3),
                             ram_reduction_pct=round(red_q, 3),
                             qubo_opt_time_s=round(t_solve, 4),
                             train_time_s=round(t_train, 4), act_time_s=round(t_act, 4),
                             util_time_s=round(t_util, 5), red_time_s=round(t_red, 5),
                             inference_time_s=round(t_inf_q, 4),
                             total_runtime_s=round(t_train + shared + t_solve + t_inf_q, 4),
                             energy_mean=round(float(np.mean(energies)), 4)))
            rows.append(dict(dataset=name, seed=seed, method="random",
                             k_ratio=k_ratio, k=k, n_rams=R,
                             qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
                             accuracy=round(acc_r, 4), rams_kept=round(active_r, 3),
                             ram_reduction_pct=round(red_r, 3),
                             qubo_opt_time_s=np.nan,
                             train_time_s=round(t_train, 4), act_time_s=np.nan,
                             util_time_s=np.nan, red_time_s=np.nan,
                             inference_time_s=round(t_inf_r, 4),
                             total_runtime_s=round(t_train + t_inf_r, 4)))
            rep.step(f"{name} seed{seed} k={k_ratio} qubo={acc_q:.4f} "
                     f"random={acc_r:.4f} gain={acc_q-acc_r:+.4f} solve={t_solve:.2f}s")

    ds_wall = time.perf_counter() - ds_t0
    return dict(dataset=name, status="completed", dims=dims, R=R_expected,
                couplers_per_class=couplers, rows=rows, wall_s=ds_wall)


# --------------------------------------------------------------------------
# Per-dataset aggregation / writers
# --------------------------------------------------------------------------
def summarize_dataset(res: dict) -> pd.DataFrame:
    """One row per (k_ratio): baseline/random/qubo means, gain, loss."""
    df = pd.DataFrame(res["rows"])
    base_mean = df[df.method == "baseline"]["accuracy"].mean()
    base_std = df[df.method == "baseline"]["accuracy"].std()
    R = res["R"]
    couplers = res["couplers_per_class"]
    out = []
    for k_ratio in K_RATIOS:
        q = df[(df.method == "qubo") & (df.k_ratio == k_ratio)]
        r = df[(df.method == "random") & (df.k_ratio == k_ratio)]
        gain = q["accuracy"].mean() - r["accuracy"].mean()
        loss = base_mean - q["accuracy"].mean()
        out.append(dict(
            dataset=res["dataset"], n_classes=res["dims"]["n_classes"],
            n_features=res["dims"]["n_features"], d_eff=res["dims"]["d_eff"],
            address_size=ADDRESS_SIZE, T=T, k_ratio=k_ratio,
            rams_per_class=R, qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
            full_acc_mean=round(base_mean, 4), full_acc_std=round(base_std, 4),
            random_acc_mean=round(r["accuracy"].mean(), 4),
            random_acc_std=round(r["accuracy"].std(), 4),
            qubo_acc_mean=round(q["accuracy"].mean(), 4),
            qubo_acc_std=round(q["accuracy"].std(), 4),
            qubo_gain_over_random=round(gain, 4),
            acc_loss_vs_full=round(loss, 4),
            ram_reduction_pct=round(q["ram_reduction_pct"].mean(), 2),
            rams_kept=round(q["rams_kept"].mean(), 2),
            qubo_opt_time_s_mean=round(q["qubo_opt_time_s"].mean(), 3),
        ))
    return pd.DataFrame(out)


def write_dataset_outputs(res: dict) -> pd.DataFrame:
    ds_dir = OUT / res["dataset"]
    ds_dir.mkdir(parents=True, exist_ok=True)

    if res["status"] == "skipped":
        meta = dict(dataset=res["dataset"], status="skipped", reason=res["reason"],
                    protocol=_protocol_dict(), dims=res["dims"],
                    generated_at=datetime.now().isoformat(timespec="seconds"))
        (ds_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (ds_dir / "report.md").write_text(
            f"# {res['dataset']} — SKIPPED\n\n"
            f"RAMs per class R = {res['R']} < {R_MIN_GATE} under the T={T}, "
            f"address_size={ADDRESS_SIZE} protocol. The QUBO would be degenerate, "
            f"so the dataset was not run (per the R<10 stop rule).\n")
        return pd.DataFrame()

    df = pd.DataFrame(res["rows"])
    df.to_csv(ds_dir / "results_detailed.csv", index=False)
    summ = summarize_dataset(res)
    summ.to_csv(ds_dir / "results_summary.csv", index=False)

    meta = dict(dataset=res["dataset"], status="completed", protocol=_protocol_dict(),
                dims=res["dims"], rams_per_class=res["R"],
                qubo_vars_per_class=res["R"],
                qubo_couplers_per_class=res["couplers_per_class"],
                dataset_wall_s=round(res["wall_s"], 2),
                generated_at=datetime.now().isoformat(timespec="seconds"))
    (ds_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (ds_dir / "report.md").write_text(_dataset_report(res, summ))
    return summ


def _protocol_dict() -> dict:
    return dict(encoding="uniform thermometer", T=T, address_size=ADDRESS_SIZE,
                response=RESPONSE, bleach=BLEACH, backend="sparse",
                seeds=SEEDS, k_ratios=K_RATIOS, alpha=ALPHA, beta=BETA, lam=LAM,
                solver="simulated_annealing", num_reads=NUM_READS,
                num_sweeps=NUM_SWEEPS, test_size=TEST_SIZE, val_split=VAL_SPLIT,
                split_seed=SPLIT_SEED)


def _dataset_report(res: dict, summ: pd.DataFrame) -> str:
    d = res["dims"]
    lines = [
        f"# {res['dataset']} — Tabular QUBO-WiSARD (T={T}, address_size={ADDRESS_SIZE})",
        "",
        "**Protocol (fixed, not tuned):** binary response, uniform thermometer "
        f"T={T}, address_size={ADDRESS_SIZE}, sparse backend, "
        f"kappa={K_RATIOS}, seeds={SEEDS}, alpha={ALPHA}, beta={BETA}, lambda={LAM}, "
        f"SA num_reads={NUM_READS}, num_sweeps={NUM_SWEEPS}.",
        "",
        "## Verified structure (from loaded data)",
        "",
        f"- samples: {d['n_samples']}  (train {d['n_train']} / val {d['n_val']} / test {d['n_test']})",
        f"- raw features: {d['n_features']}",
        f"- classes: {d['n_classes']}",
        f"- effective binary dim after T={T}: {d['d_eff']}",
        f"- RAMs per class: {res['R']}",
        f"- QUBO variables per class: {res['R']}",
        f"- QUBO couplers per class: {res['couplers_per_class']}",
        "",
        "## Results (mean over 5 seeds)",
        "",
        "| kappa | Full | Random | QUBO | QUBO gain vs Random | Acc loss vs Full | RAM reduction | opt time/seed (s) |",
        "|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for _, r in summ.iterrows():
        lines.append(
            f"| {r['k_ratio']:.1f} | {r['full_acc_mean']:.4f} | {r['random_acc_mean']:.4f} | "
            f"{r['qubo_acc_mean']:.4f} | {r['qubo_gain_over_random']:+.4f} | "
            f"{r['acc_loss_vs_full']:+.4f} | {r['ram_reduction_pct']:.1f}% | "
            f"{r['qubo_opt_time_s_mean']:.2f} |")
    beats = (summ["qubo_gain_over_random"] > 0).sum()
    lines += [
        "",
        f"**QUBO beats Random at {beats}/{len(summ)} kappa settings** "
        f"(mean gain {summ['qubo_gain_over_random'].mean():+.4f}).",
        "",
        "Full detail per seed in [`results_detailed.csv`](results_detailed.csv); "
        "aggregated in [`results_summary.csv`](results_summary.csv).",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Global writers
# --------------------------------------------------------------------------
def write_global(all_summ: pd.DataFrame, results: list[dict], total_wall_s: float):
    all_summ.to_csv(OUT / "tabular_summary.csv", index=False)
    _write_tex(all_summ)
    _write_global_report(all_summ, results, total_wall_s)


def _write_tex(df: pd.DataFrame):
    lines = [
        r"% Tabular QUBO-WiSARD benchmark (T=15, address_size=20). Auto-generated.",
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Tabular QUBO-WiSARD benchmark (uniform thermometer $T=15$, "
        r"address\_size $=20$, binary response, SA 500$\times$2000, 5 seeds). "
        r"Accuracy is mean over seeds; gain is QUBO$-$Random at the same $\kappa$.}",
        r"\label{tab:tabular-t15-a20}",
        r"\begin{tabular}{llrrrrrrr}", r"\toprule",
        r"Dataset & $\kappa$ & $R$ & Full & Random & QUBO & Gain & Loss & Red.\% \\",
        r"\midrule",
    ]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r["dataset"] != prev:
            lines.append(r"\midrule")
        ds = r["dataset"].replace("_", r"\_") if r["dataset"] != prev else ""
        prev = r["dataset"]
        lines.append(
            f"{ds} & {r['k_ratio']:.1f} & {r['rams_per_class']} & "
            f"{r['full_acc_mean']:.3f} & {r['random_acc_mean']:.3f} & "
            f"{r['qubo_acc_mean']:.3f} & {r['qubo_gain_over_random']:+.3f} & "
            f"{r['acc_loss_vs_full']:+.3f} & {r['ram_reduction_pct']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "tabular_summary.tex").write_text("\n".join(lines))


def _write_global_report(df: pd.DataFrame, results: list[dict], total_wall_s: float):
    completed = [r["dataset"] for r in results if r["status"] == "completed"]
    skipped = [(r["dataset"], r["reason"]) for r in results if r["status"] == "skipped"]
    beats = int((df["qubo_gain_over_random"] > 0).sum())
    n_cfg = len(df)
    lines = [
        "# Tabular QUBO-WiSARD Benchmark — T=15, address_size=20",
        "",
        "**This is the tabular protocol. It is kept separate from the MNIST/EMNIST "
        "image protocol; do not merge the two summaries without a clear label.**",
        "",
        "## Protocol (fixed across all datasets — not tuned per dataset)",
        "",
        f"- encoding: uniform thermometer, T={T} (per-feature min-max scaling fit on train)",
        f"- address_size: {ADDRESS_SIZE}",
        f"- response: binary (bleach={BLEACH}); backend: sparse RAM",
        f"- kappa: {K_RATIOS}; seeds: {SEEDS}",
        f"- QUBO: alpha={ALPHA}, beta={BETA}, lambda={LAM} (formulation unchanged)",
        f"- solver: simulated annealing, num_reads={NUM_READS}, num_sweeps={NUM_SWEEPS}",
        f"- split: test {TEST_SIZE:.0%}, val {VAL_SPLIT:.0%} of train, stratified, seed {SPLIT_SEED}",
        "",
        "## Datasets and verified structure",
        "",
        "| Dataset | samples | features | classes | d_eff (T=15) | RAMs/class | couplers/class | status |",
        "|---|--:|--:|--:|--:|--:|--:|---|",
    ]
    for r in results:
        d = r["dims"]
        lines.append(
            f"| {r['dataset']} | {d['n_samples']} | {d['n_features']} | {d['n_classes']} | "
            f"{d['d_eff']} | {r['R']} | {r['couplers_per_class']} | {r['status']} |")
    lines += [
        "",
        "## Results (mean over 5 seeds)",
        "",
        "| Dataset | kappa | R | Full | Random | QUBO | Gain vs Random | Loss vs Full | RAM red. | opt/seed (s) |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['k_ratio']:.1f} | {r['rams_per_class']} | "
            f"{r['full_acc_mean']:.4f} | {r['random_acc_mean']:.4f} | {r['qubo_acc_mean']:.4f} | "
            f"{r['qubo_gain_over_random']:+.4f} | {r['acc_loss_vs_full']:+.4f} | "
            f"{r['ram_reduction_pct']:.1f}% | {r['qubo_opt_time_s_mean']:.2f} |")
    lines += [
        "",
        "## Summary",
        "",
        f"- Completed datasets: {', '.join(completed) if completed else 'none'}",
        f"- Skipped datasets: {', '.join(f'{n} ({why})' for n, why in skipped) if skipped else 'none'}",
        f"- QUBO beats Random at **{beats}/{n_cfg}** (dataset, kappa) settings; "
        f"mean gain {df['qubo_gain_over_random'].mean():+.4f}.",
        f"- Mean QUBO accuracy loss vs Full WiSARD: {df['acc_loss_vs_full'].mean():+.4f}.",
        f"- Total wall-clock: {total_wall_s/60:.2f} min.",
        "",
        "Figures in [`figures/`](figures/). Global data in "
        "[`tabular_summary.csv`](tabular_summary.csv) / "
        "[`tabular_summary.tex`](tabular_summary.tex). Per-dataset detail under "
        "each dataset subdirectory.",
        "",
    ]
    (OUT / "tabular_report.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # total steps: per dataset, per seed: 1 baseline + len(K)*1 combined qubo+random step
    total = len(DATASETS) * len(SEEDS) * (1 + len(K_RATIOS))
    rep = Reporter(total, OUT / "benchmark.log", OUT / "progress.json",
                   title="tabular-T15-a20")
    rep.log(f"BEGIN tabular benchmark T={T} address_size={ADDRESS_SIZE} "
            f"datasets={list(DATASETS)} seeds={SEEDS} kappa={K_RATIOS}")

    t_global = time.perf_counter()
    results = []
    all_summ = []
    for name, (oml, ver) in DATASETS.items():
        res = run_dataset(name, oml, ver, rep)
        results.append(res)
        summ = write_dataset_outputs(res)
        if not summ.empty:
            all_summ.append(summ)

    total_wall = time.perf_counter() - t_global
    all_df = pd.concat(all_summ, ignore_index=True) if all_summ else pd.DataFrame()
    write_global(all_df, results, total_wall)
    rep.finish()

    print("\n=== GLOBAL SUMMARY ===")
    if not all_df.empty:
        cols = ["dataset", "k_ratio", "rams_per_class", "full_acc_mean",
                "random_acc_mean", "qubo_acc_mean", "qubo_gain_over_random",
                "acc_loss_vs_full", "ram_reduction_pct"]
        print(all_df[cols].to_string(index=False))
    # emit machine-readable final status for the caller
    print("\n__RESULT_JSON__ " + json.dumps(dict(
        completed=[r["dataset"] for r in results if r["status"] == "completed"],
        skipped=[r["dataset"] for r in results if r["status"] == "skipped"],
        total_wall_min=round(total_wall / 60, 2),
        qubo_beats_random=int((all_df["qubo_gain_over_random"] > 0).sum()) if not all_df.empty else 0,
        n_configs=int(len(all_df)),
    )))


if __name__ == "__main__":
    main()
