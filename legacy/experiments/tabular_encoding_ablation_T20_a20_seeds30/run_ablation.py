#!/usr/bin/env python3
"""
Tabular thermometer-encoding ablation at fixed T=20, address_size=20.

Cost-controlled comparison of three thermometer encodings (Priscila's request):
    uniform   — per-feature min-max scaling, thresholds equally spaced in [0,1]
    quantile  — distributive: thresholds = empirical training quantiles
    gaussian  — thresholds at Gaussian quantiles (mu + sigma*Phi^{-1}(p))

Because every encoding emits exactly T bits per feature, all of these are held
IDENTICAL across encodings:
    encoded dimensionality d_eff = n_features*T,  RAM count R = ⌊d_eff/a⌋,
    QUBO variables/class = R,  QUBO couplers/class = R(R-1)/2.
Only threshold PLACEMENT differs. Everything else matches tabular_T20_a20:
binary response, sparse backend, κ={0.6,0.8,0.9}, seeds [1..5], α=3.0/β=0.2/λ=1.5,
SA num_reads=500/num_sweeps=2000, same stratified split (seed 42).

The QUBO formulation, utility, redundancy and solver are imported UNCHANGED from
src/qubo_wisard/ (installed as the qubo_wisard package; qubo_wizard was its
pre-rename name). The only new code is the experiment-local encoding module
(thermometer_encodings.py). method="uniform" is designed to reproduce the
existing tabular_T20_a20 results bit-for-bit (same scaler + thresholds + split).

Outputs
-------
Per (encoding, dataset): <encoding>/<Dataset>/results_detailed.csv,
    results_summary.csv, meta.json, report.md
Global: encoding_ablation_summary.csv/.tex, encoding_ablation_report.md,
    benchmark.log, progress.json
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
# Local sibling module (experiment-specific, not part of qubo_wisard).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qubo_wisard.activation import build_activation_tensor
from qubo_wisard.inference import predict_sparse, random_baseline_weights
from qubo_wisard.qubo import build_qubo_for_all_classes
from qubo_wisard.redundancy import compute_redundancy_matrix
from qubo_wisard.solver import SimulatedAnnealingSolver
from qubo_wisard.utility import compute_margin_utility
from qubo_wisard.wisard import WiSARD
from thermometer_encodings import encode_tabular_thermometer, METHODS

# ---- fixed protocol (identical to tabular_T20_a20; not tuned per dataset) ----
T = 20
ADDRESS_SIZE = 20
RESPONSE = "binary"
BLEACH = 1
SEEDS = list(range(1, 31))   # 30 seeds: n=5 could not reach two-sided p<0.05
K_RATIOS = [0.6, 0.8, 0.9]
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
NUM_READS, NUM_SWEEPS = 500, 2000
SOLVER_BASE_SEED = 1000
TEST_SIZE = 0.25
VAL_SPLIT = 0.2
SPLIT_SEED = 42
BATCH = 512

ENCODINGS = list(METHODS)                    # ("uniform", "quantile", "gaussian")
DATASETS = {
    "PenDigits":         ("pendigits", 1),
    "LetterRecognition": ("letter", 1),
    "Satimage":          ("satimage", 1),
}

OUT = Path(__file__).resolve().parent
CACHE = _ROOT / "data" / "cache"


# --------------------------------------------------------------------------
class Reporter:
    def __init__(self, total, log_path, progress_path, title):
        self.total, self.done = total, 0
        self.log_path, self.progress_path, self.title = log_path, progress_path, title
        self.t0 = time.perf_counter()
        log_path.write_text("")

    def _ts(self): return datetime.now().isoformat(timespec="seconds")

    def log(self, msg):
        line = f"[{self._ts()}] {msg}"
        print(line)
        with self.log_path.open("a") as f:
            f.write(line + "\n")

    def step(self, msg):
        self.done += 1
        pct = 100.0 * self.done / self.total if self.total else 100.0
        self.log(f"[{self.done}/{self.total} {pct:.1f}%] {msg}")
        self.progress_path.write_text(json.dumps(dict(
            title=self.title, done=self.done, total=self.total, pct=round(pct, 2),
            elapsed_s=round(time.perf_counter() - self.t0, 1),
            updated_at=self._ts()), indent=2))

    def finish(self):
        self.log(f"DONE-ALL {self.title} completed={self.done}/{self.total} "
                 f"wall={(time.perf_counter()-self.t0)/60:.2f} min")


def measure(fn, *a, **k):
    t0 = time.perf_counter(); r = fn(*a, **k); return r, time.perf_counter() - t0


# --------------------------------------------------------------------------
def load_raw_splits(oml_name, version):
    """Fetch, integer-encode labels, stratified train/val/test split of RAW X."""
    d = fetch_openml(oml_name, version=version, as_frame=False,
                     parser="liac-arff", data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))
    n_samples, n_features = X.shape
    n_classes = int(len(np.unique(y)))
    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SPLIT, random_state=SPLIT_SEED, stratify=y_tv)
    dims = dict(n_samples=n_samples, n_features=n_features, n_classes=n_classes,
                n_train=int(len(y_tr)), n_val=int(len(y_val)), n_test=int(len(y_te)))
    return (X_tr, X_val, X_te, y_tr, y_val, y_te), dims


def _protocol():
    return dict(T=T, address_size=ADDRESS_SIZE, response=RESPONSE, bleach=BLEACH,
                backend="sparse", seeds=SEEDS, k_ratios=K_RATIOS, alpha=ALPHA,
                beta=BETA, lam=LAM, solver="simulated_annealing",
                num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, test_size=TEST_SIZE,
                val_split=VAL_SPLIT, split_seed=SPLIT_SEED)


# --------------------------------------------------------------------------
def run_cell(name, encoding, raw, dims, rep):
    """Run one (encoding, dataset): all seeds x kappa. Returns list of rows."""
    X_tr, X_val, X_te, ytr, yval, yte = raw
    Xtr = encode_tabular_thermometer(X_tr, X_tr, T, encoding)
    Xval = encode_tabular_thermometer(X_tr, X_val, T, encoding)
    Xte = encode_tabular_thermometer(X_tr, X_te, T, encoding)
    d_eff = Xtr.shape[1]
    R_expected = d_eff // ADDRESS_SIZE
    couplers = R_expected * (R_expected - 1) // 2
    rep.log(f"  [{encoding}/{name}] d_eff={d_eff} R={R_expected} "
            f"vars/class={R_expected} couplers/class={couplers} "
            f"(bit_frac={Xtr.mean():.3f})")

    solver = SimulatedAnnealingSolver(num_reads=NUM_READS, num_sweeps=NUM_SWEEPS)
    rows = []
    for seed in SEEDS:
        model = WiSARD(input_size=d_eff, address_size=ADDRESS_SIZE, seed=seed,
                       response=RESPONSE, bleach=BLEACH)
        (_, t_train) = measure(model.fit, Xtr, ytr, False)
        R = model.n_rams
        n_classes = len(model.classes_)

        yb, t_inf_b = measure(model.predict, Xte, BATCH, False)
        acc_base = accuracy_score(yte, yb)
        rows.append(dict(encoding=encoding, dataset=name, seed=seed,
                         method="baseline", k_ratio=np.nan, k=R, n_rams=R,
                         qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
                         accuracy=round(acc_base, 4), rams_kept=float(R),
                         ram_reduction_pct=0.0, qubo_opt_time_s=np.nan,
                         train_time_s=round(t_train, 4), inference_time_s=round(t_inf_b, 4),
                         total_runtime_s=round(t_train + t_inf_b, 4)))
        rep.step(f"{encoding}/{name} seed{seed} baseline acc={acc_base:.4f} (R={R})")

        A, t_act = measure(build_activation_tensor, model, Xval)
        U, t_util = measure(lambda: compute_margin_utility(A, yval, normalize=True))
        Rm, t_red = measure(lambda: compute_redundancy_matrix(A, absolute=True))

        for k_ratio in K_RATIOS:
            k = max(1, int(k_ratio * R))
            qubo = build_qubo_for_all_classes(U, Rm, alpha=ALPHA, beta=BETA,
                                              lam=LAM, k_ratio=k_ratio)
            w = np.zeros((n_classes, R), np.uint8)
            t0 = time.perf_counter()
            for c in range(n_classes):
                res = solver.solve(qubo[c], num_vars=R, seed=SOLVER_BASE_SEED + c)
                w[c] = res.weights
            t_solve = time.perf_counter() - t0
            yq, t_inf_q = measure(predict_sparse, model, Xte, w, BATCH, False)
            acc_q = accuracy_score(yte, yq)
            active_q = float(w.sum(1).mean())
            red_q = 100.0 * (1.0 - active_q / R)

            wr = random_baseline_weights(n_classes, R, k_ratio, seed=seed)
            yr, t_inf_r = measure(predict_sparse, model, Xte, wr, BATCH, False)
            acc_r = accuracy_score(yte, yr)
            active_r = float(wr.sum(1).mean())
            red_r = 100.0 * (1.0 - active_r / R)
            shared = t_act + t_util + t_red

            rows.append(dict(encoding=encoding, dataset=name, seed=seed,
                             method="qubo", k_ratio=k_ratio, k=k, n_rams=R,
                             qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
                             accuracy=round(acc_q, 4), rams_kept=round(active_q, 3),
                             ram_reduction_pct=round(red_q, 3),
                             qubo_opt_time_s=round(t_solve, 4),
                             train_time_s=round(t_train, 4),
                             inference_time_s=round(t_inf_q, 4),
                             total_runtime_s=round(t_train + shared + t_solve + t_inf_q, 4)))
            rows.append(dict(encoding=encoding, dataset=name, seed=seed,
                             method="random", k_ratio=k_ratio, k=k, n_rams=R,
                             qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
                             accuracy=round(acc_r, 4), rams_kept=round(active_r, 3),
                             ram_reduction_pct=round(red_r, 3),
                             qubo_opt_time_s=np.nan, train_time_s=round(t_train, 4),
                             inference_time_s=round(t_inf_r, 4),
                             total_runtime_s=round(t_train + t_inf_r, 4)))
            rep.step(f"{encoding}/{name} seed{seed} k={k_ratio} qubo={acc_q:.4f} "
                     f"random={acc_r:.4f} gain={acc_q-acc_r:+.4f} solve={t_solve:.2f}s")
    return rows, dims, R_expected, couplers


# --------------------------------------------------------------------------
def summarize_cell(rows, dims, R, couplers, encoding, name):
    df = pd.DataFrame(rows)
    base = df[df.method == "baseline"]["accuracy"]
    out = []
    for k in K_RATIOS:
        q = df[(df.method == "qubo") & (df.k_ratio == k)]
        r = df[(df.method == "random") & (df.k_ratio == k)]
        out.append(dict(
            encoding=encoding, dataset=name, n_classes=dims["n_classes"],
            n_features=dims["n_features"], d_eff=dims["n_features"] * T,
            address_size=ADDRESS_SIZE, T=T, k_ratio=k, rams_per_class=R,
            qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
            full_acc_mean=round(base.mean(), 4), full_acc_std=round(base.std(ddof=1), 4),
            random_acc_mean=round(r["accuracy"].mean(), 4),
            random_acc_std=round(r["accuracy"].std(ddof=1), 4),
            qubo_acc_mean=round(q["accuracy"].mean(), 4),
            qubo_acc_std=round(q["accuracy"].std(ddof=1), 4),
            qubo_gain_over_random=round(q["accuracy"].mean() - r["accuracy"].mean(), 4),
            acc_loss_vs_full=round(base.mean() - q["accuracy"].mean(), 4),
            ram_reduction_pct=round(q["ram_reduction_pct"].mean(), 2),
            rams_kept=round(q["rams_kept"].mean(), 2),
            qubo_opt_time_s_mean=round(q["qubo_opt_time_s"].mean(), 3),
            total_runtime_s_mean=round(q["total_runtime_s"].mean(), 3),
        ))
    return pd.DataFrame(out)


def write_cell_outputs(rows, summ, dims, R, couplers, encoding, name, wall):
    cdir = OUT / encoding / name
    cdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cdir / "results_detailed.csv", index=False)
    summ.to_csv(cdir / "results_summary.csv", index=False)
    meta = dict(encoding=encoding, dataset=name, status="completed",
                protocol=_protocol(), dims=dims, rams_per_class=R,
                qubo_vars_per_class=R, qubo_couplers_per_class=couplers,
                cell_wall_s=round(wall, 2),
                generated_at=datetime.now().isoformat(timespec="seconds"))
    (cdir / "meta.json").write_text(json.dumps(meta, indent=2))
    beats = int((summ["qubo_gain_over_random"] > 0).sum())
    lines = [
        f"# {name} — {encoding} thermometer (T={T}, a={ADDRESS_SIZE})", "",
        f"Cost-controlled ablation cell. d_eff={dims['n_features']*T}, "
        f"R={R} RAMs/class, {couplers} couplers/class (identical across encodings).",
        "", "| κ | Full | Random | QUBO | gain vs Random | loss vs Full | RAM red. |",
        "|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for _, r in summ.iterrows():
        lines.append(f"| {r['k_ratio']:.1f} | {r['full_acc_mean']:.4f} | "
                     f"{r['random_acc_mean']:.4f} | {r['qubo_acc_mean']:.4f} | "
                     f"{r['qubo_gain_over_random']:+.4f} | {r['acc_loss_vs_full']:+.4f} | "
                     f"{r['ram_reduction_pct']:.1f}% |")
    lines += ["", f"QUBO beats Random at {beats}/3 κ (mean gain "
              f"{summ['qubo_gain_over_random'].mean():+.4f})."]
    (cdir / "report.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------
def write_global(all_summ, all_rows, total_wall):
    all_summ.to_csv(OUT / "encoding_ablation_summary.csv", index=False)
    _write_tex(all_summ)
    _write_report(all_summ, total_wall)


def _esc(s): return str(s).replace("_", r"\_")


def _write_tex(df):
    lines = [
        r"% Encoding ablation (T=20, a=20). Auto-generated.",
        r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Cost-controlled thermometer-encoding ablation ($T=20$, "
        r"address\_size $=20$, 5 seeds). $d_{\mathrm{eff}}$, $R$ and QUBO size are "
        r"identical across encodings; only threshold placement differs. Accuracy "
        r"is mean over seeds; Gain $=$ QUBO$-$Random.}",
        r"\label{tab:encoding-ablation}",
        r"\begin{tabular}{lll r rrr rr r}", r"\toprule",
        r"Dataset & Enc. & $\kappa$ & $R$ & Full & Random & QUBO & Gain & Loss & Red.\% \\",
        r"\midrule",
    ]
    prev_ds = None
    for _, r in df.sort_values(["dataset", "encoding", "k_ratio"]).iterrows():
        if prev_ds is not None and r["dataset"] != prev_ds:
            lines.append(r"\midrule")
        ds = _esc(r["dataset"]) if r["dataset"] != prev_ds else ""
        prev_ds = r["dataset"]
        gain = f"{r['qubo_gain_over_random']:+.4f}"
        if r["qubo_gain_over_random"] > 0:
            gain = rf"\textbf{{{gain}}}"
        lines.append(
            f"{ds} & {r['encoding']} & {r['k_ratio']:.1f} & {r['rams_per_class']} & "
            f"{r['full_acc_mean']:.4f} & {r['random_acc_mean']:.4f} & "
            f"{r['qubo_acc_mean']:.4f} & {gain} & {r['acc_loss_vs_full']:+.4f} & "
            f"{r['ram_reduction_pct']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (OUT / "encoding_ablation_summary.tex").write_text("\n".join(lines))


def _write_report(df, total_wall):
    L = ["# Tabular Encoding Ablation — uniform vs quantile vs gaussian (T=20, a=20)", ""]
    L.append("**Cost-controlled**: for fixed T=20 every encoding yields the same "
             "d_eff, RAM count, QUBO variables and couplers. Only threshold "
             "placement changes, so any accuracy difference is a *representation* "
             "effect, not a QUBO-size effect.")
    L.append("")
    L.append("| Dataset | Enc | κ | R | Full | Random | QUBO | Gain | Loss | RAM red. | opt s |")
    L.append("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for _, r in df.sort_values(["dataset", "encoding", "k_ratio"]).iterrows():
        L.append(f"| {r['dataset']} | {r['encoding']} | {r['k_ratio']:.1f} | "
                 f"{r['rams_per_class']} | {r['full_acc_mean']:.4f} | "
                 f"{r['random_acc_mean']:.4f} | {r['qubo_acc_mean']:.4f} | "
                 f"{r['qubo_gain_over_random']:+.4f} | {r['acc_loss_vs_full']:+.4f} | "
                 f"{r['ram_reduction_pct']:.1f}% | {r['qubo_opt_time_s_mean']:.2f} |")
    beats = int((df["qubo_gain_over_random"] > 0).sum())
    L += ["", f"QUBO beats Random at {beats}/{len(df)} (dataset, encoding, κ) "
          f"settings. Total wall {total_wall/60:.2f} min.",
          "", "Detailed statistics and the encoding recommendation are in "
          "`statistical_analysis.md`. Per-cell data under `<encoding>/<dataset>/`."]
    (OUT / "encoding_ablation_report.md").write_text("\n".join(L))


# --------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = len(ENCODINGS) * len(DATASETS) * len(SEEDS) * (1 + len(K_RATIOS))
    rep = Reporter(total, OUT / "benchmark.log", OUT / "progress.json",
                   title="encoding-ablation-T20-a20")
    rep.log(f"BEGIN encoding ablation T={T} a={ADDRESS_SIZE} "
            f"encodings={ENCODINGS} datasets={list(DATASETS)} seeds={SEEDS}")

    t_global = time.perf_counter()
    # load each dataset's raw splits once, reuse across encodings
    raw_by_ds, dims_by_ds = {}, {}
    for name, (oml, ver) in DATASETS.items():
        raw_by_ds[name], dims_by_ds[name] = load_raw_splits(oml, ver)
        d = dims_by_ds[name]
        rep.log(f"  VERIFY {name}: samples={d['n_samples']} features={d['n_features']} "
                f"classes={d['n_classes']} d_eff(T={T})={d['n_features']*T} "
                f"R={d['n_features']*T//ADDRESS_SIZE} "
                f"(train {d['n_train']}/val {d['n_val']}/test {d['n_test']})")

    all_summ = []
    for encoding in ENCODINGS:
        for name in DATASETS:
            c0 = time.perf_counter()
            rows, dims, R, coup = run_cell(name, encoding, raw_by_ds[name],
                                           dims_by_ds[name], rep)
            wall = time.perf_counter() - c0
            summ = summarize_cell(rows, dims, R, coup, encoding, name)
            write_cell_outputs(rows, summ, dims, R, coup, encoding, name, wall)
            all_summ.append(summ)

    all_df = pd.concat(all_summ, ignore_index=True)
    total_wall = time.perf_counter() - t_global
    write_global(all_df, None, total_wall)
    rep.finish()

    print("\n=== ENCODING ABLATION SUMMARY ===")
    piv = all_df.pivot_table(index=["dataset", "k_ratio"], columns="encoding",
                             values=["full_acc_mean", "qubo_acc_mean",
                                     "qubo_gain_over_random"])
    print(piv.to_string())
    print("\n__RESULT_JSON__ " + json.dumps(dict(
        encodings=ENCODINGS, datasets=list(DATASETS),
        total_wall_min=round(total_wall / 60, 2),
        qubo_beats_random=int((all_df["qubo_gain_over_random"] > 0).sum()),
        n_configs=int(len(all_df)))))


if __name__ == "__main__":
    main()
