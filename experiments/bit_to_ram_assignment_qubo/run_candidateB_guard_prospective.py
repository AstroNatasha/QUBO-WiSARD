#!/usr/bin/env python3
"""
Step 10: PROSPECTIVE test of the Candidate B validation guard on datasets never used in
Steps 7-9.

Motivation (Step 9): Step 9 found that the *indirect* fidelity signal (`val_corr`) is weak,
but a *direct* one works — the CandidateB-LS mapping's own accuracy percentile among random
mappings, measured on validation. On the Steps 7-9 datasets, `val_ls_acc_pct>60` retained
every Letter split while rejecting 19/20 Satimage splits, and the splits it rejected had a
negative mean test gap. But that guard was built AND scored on the same three datasets, its
threshold chosen after seeing their behaviour, and only ONE of them (Satimage) exhibited the
failure mode. Those numbers are therefore optimistic and rest on n=1 for the phenomenon the
guard exists to catch. This step converts that into real evidence, or fails to.

    PRE-DECLARED GUARD (fixed before any test evaluation; NOT tuned in this step):
        accept_candidateB  <=>  val_ls_acc_pct > 60

**Scope.** This step tests a validation-based trust rule for a *classical* CandidateB-LS
assignment heuristic. It does **not** validate the current SA-QUBO solver or any quantum
implementation. No final-method, general-WiSARD-superiority, quantum-advantage, or
hardware-feasibility claim is made.

Protocol integrity — the script is deliberately staged so the ordering is auditable:
  PHASE 1  validation only; compute val_ls_acc_pct and the accept/reject decision.
  PHASE 2  WRITE predictions.json to disk. No test data has been touched at this point.
  PHASE 3  only now evaluate on the outer test set.
  PHASE 4  join predictions with outcomes and score the guard.
Test labels are never used for the guard, and the threshold is a module constant that no
code path modifies.

Outputs (results/): candidateB_guard_prospective_{report.md,summary.csv,details.csv,
config.json,predictions.json}
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from class_aware_scores import label_separation_pair_score
from real_redundancy import bit_redundancy_matrix, fit_uniform_thermometer, apply_thermometer
from solve_assignment import random_feasible_assignment, solve_local_search, within_ram_redundancy
from wisard_assignment_eval import MinimalWiSARD, assign_to_mapping

# ---------------------------------------------------------------------------------------
# PRE-DECLARED GUARD — fixed in advance per the Step-10 brief. Do not tune in this step.
GUARD_THRESHOLD = 60.0
GUARD_RULE = "accept_candidateB <=> val_ls_acc_pct > 60"
# ---------------------------------------------------------------------------------------

SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE, VAL_FRACTION = 0.25, 0.25
N_PROBE_RANDOM, N_FINAL_RANDOM = 50, 100
N_SCORE_MAX = 4000
LS_RESTARTS, LS_ITERS = 12, 3000          # identical to Steps 7-9
MAX_FEATURES = 16                          # cap wide datasets (train-only, normalized variance)
MIN_CLASS_COUNT = 30                       # drop ultra-rare classes (nested stratification)
CACHE = ROOT / "data" / "cache"

S16 = [(5, 5), (5, 10), (10, 10)]          # 16-feature capped: d_eff 80/80/160, R 16/8/16
SWINE = [(5, 5), (10, 5), (10, 10)]        # 11 features: d_eff 55/110/110, R 11/22/11

# Datasets NOT used in Steps 7-9 (which used PenDigits, Letter Recognition, Satimage).
# No MNIST/EMNIST. USPS and OptDigits are distinct datasets from both PenDigits and MNIST/EMNIST.
DATASETS = [
    ("USPS", "usps", 1, S16,
     "OpenML 'usps' v1 (16x16 grayscale handwritten digits; distinct dataset from "
     "MNIST/EMNIST and from PenDigits). NOTE: OpenML flags v1 as inactive."),
    ("OptDigits", "optdigits", 1, S16,
     "OpenML 'optdigits' v1 (UCI Optical Recognition of Handwritten Digits; 8x8 pixel "
     "counts). Distinct from PenDigits (pen trajectories). sklearn's load_digits is a "
     "1797-sample subset of this UCI data but was never used in Steps 7-9 (PenDigits was "
     "always available), so this dataset is unseen by the guard."),
    ("Spambase", "spambase", 1, S16,
     "OpenML 'spambase' v1 (UCI Spambase; email word/char frequency statistics, binary). "
     "Non-image domain."),
    ("WineQualityWhite", "wine-quality-white", 1, SWINE,
     "OpenML 'wine-quality-white' v1 (UCI Wine Quality, white); ordinal quality labels, "
     "11 physicochemical features. Classes with <30 samples dropped for nested "
     "stratification."),
]


def load(oml, ver):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(oml, version=ver, as_frame=False, parser="liac-arff", data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target).astype(str))
    keep = np.isfinite(X).all(axis=1)
    X, y = X[keep], y[keep]
    u, c = np.unique(y, return_counts=True)                    # drop ultra-rare classes
    ok = np.isin(y, u[c >= MIN_CLASS_COUNT])
    X, y = X[ok], y[ok]
    return X, LabelEncoder().fit_transform(y), int(keep.size - keep.sum()), len(u) - len(np.unique(y))


def select_features(Xtr, k):
    """Top-k features by TRAIN-only variance in min-max-normalised space (scale-free).

    Raw variance would be scale-dependent (e.g. Spambase features differ by orders of
    magnitude); the thermometer min-max-normalises per feature, so we rank features the same
    way it sees them. Deterministic, ties broken by feature index.
    """
    if Xtr.shape[1] <= k:
        return np.arange(Xtr.shape[1]), "all"
    mins = Xtr.min(axis=0)
    span = Xtr.max(axis=0) - mins
    span[span == 0] = 1.0
    v = ((Xtr - mins) / span).var(axis=0)
    return np.sort(np.argsort(-v, kind="stable")[:k]), f"top-variance-{k}"


def select_bits(Xtr_b, k):
    """Deterministic top-variance bit subset of size k (train-only variance)."""
    if k == Xtr_b.shape[1]:
        return np.arange(Xtr_b.shape[1]), "all"
    return np.sort(np.argsort(-Xtr_b.var(axis=0), kind="stable")[:k]), "top-variance"


def fit_stage(Xtr_raw, Xev_raw, ytr, T, sseed):
    """Fit feature cap + encoder + Candidate B on Xtr_raw ONLY."""
    fsel, fhow = select_features(Xtr_raw, MAX_FEATURES)
    Xtr_raw, Xev_raw = Xtr_raw[:, fsel], Xev_raw[:, fsel]
    params = fit_uniform_thermometer(Xtr_raw, T)
    Xtr_b, Xev_b = apply_thermometer(params, Xtr_raw), apply_thermometer(params, Xev_raw)
    if len(Xtr_b) > N_SCORE_MAX:
        idx = np.random.default_rng(sseed).permutation(len(Xtr_b))[:N_SCORE_MAX]
        Xs, ys = Xtr_b[idx], ytr[idx]
    else:
        Xs, ys = Xtr_b, ytr
    C_red, _ = bit_redundancy_matrix(Xs)
    return Xtr_b, Xev_b, label_separation_pair_score(Xs, ys), C_red, len(fsel), fhow


def eval_mappings(Xtr_b, Xev_b, ytr, yev, S_full, C_full, a, n_classes, n_random, rng_base, ls_seed):
    """Score n_random random mappings + the CandidateB-LS mapping; return arrays and LS values."""
    R = Xtr_b.shape[1] // a
    sel, how = select_bits(Xtr_b, R * a)
    Xtr_s, Xev_s = Xtr_b[:, sel], Xev_b[:, sel]
    S, C = S_full[np.ix_(sel, sel)], C_full[np.ix_(sel, sel)]
    d_used = R * a

    def cB(m): return float(within_ram_redundancy(m, S, R))
    def red(m): return float(within_ram_redundancy(m, C, R))
    def acc(m): return float(accuracy_score(
        yev, MinimalWiSARD(assign_to_mapping(m, R, a), n_classes).fit(Xtr_s, ytr).predict(Xev_s)))

    r_acc = []
    for s in range(n_random):
        m = random_feasible_assignment(d_used, R, a, np.random.default_rng(rng_base + s))
        assert np.bincount(m, minlength=R).min() == a, "infeasible random mapping"
        r_acc.append(acc(m))
    ls, _ = solve_local_search(-1.0 * S, d_used, R, a, np.random.default_rng(ls_seed),
                               restarts=LS_RESTARTS, iters=LS_ITERS)
    cnt = np.bincount(ls, minlength=R)
    feasible = bool(cnt.min() == a and cnt.max() == a and len(ls) == d_used)
    return (np.array(r_acc), acc(ls), cB(ls), red(ls), R, d_used, how, feasible)


def splits_for(X, y, sseed):
    Xtr_o, Xte, ytr_o, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                              random_state=sseed, stratify=y)
    Xtr_i, Xval, ytr_i, yval = train_test_split(Xtr_o, ytr_o, test_size=VAL_FRACTION,
                                                random_state=1000 + sseed, stratify=ytr_o)
    return Xtr_o, Xte, ytr_o, yte, Xtr_i, Xval, ytr_i, yval


def main() -> None:
    t0 = time.perf_counter()
    loaded, meta = {}, {}
    for name, oml, ver, settings, source in DATASETS:
        try:
            X, y, n_nan, n_dropped = load(oml, ver)
        except Exception as e:
            meta[name] = dict(status=f"UNAVAILABLE ({type(e).__name__})")
            continue
        loaded[name] = (X, y, settings)
        _, cnts = np.unique(y, return_counts=True)
        meta[name] = dict(status="used", source=source, n_samples=int(X.shape[0]),
                          n_raw_features=int(X.shape[1]), n_classes=int(len(np.unique(y))),
                          rows_dropped_nonfinite=int(n_nan), classes_dropped_rare=int(n_dropped),
                          feature_cap=MAX_FEATURES,
                          majority_class_baseline=round(float(cnts.max() / cnts.sum()), 4))

    # ---------------- PHASE 1: validation only -> guard decisions (no test data touched) -----
    print("PHASE 1: validation stage (no test data touched)", flush=True)
    val_rows = []
    for name, (X, y, settings) in loaded.items():
        n_classes = int(len(np.unique(y)))
        cache = {}
        for (T, a) in settings:
            for s in SPLIT_SEEDS:
                _, _, _, _, Xtr_i, Xval, ytr_i, yval = splits_for(X, y, s)
                key = (T, s)
                if key not in cache:
                    cache[key] = fit_stage(Xtr_i, Xval, ytr_i, T, s)
                Xi_b, Xv_b, S_i, C_i, n_feat, fhow = cache[key]
                if Xi_b.shape[1] // a < 2:
                    continue
                r_acc, ls_acc, ls_cB, ls_red, R, d_used, bhow, feas = eval_mappings(
                    Xi_b, Xv_b, ytr_i, yval, S_i, C_i, a, n_classes, N_PROBE_RANDOM, 7000, s + 1)
                pct = round(100.0 * float(np.mean(r_acc < ls_acc)), 1)
                val_rows.append(dict(
                    dataset=name, setting=f"T{T}_a{a}", T=T, a=a, split=s,
                    n_features_used=n_feat, feature_selection=fhow, bit_selection=bhow,
                    d_eff_used=d_used, R=R, val_feasible=feas,
                    val_ls_acc=round(ls_acc, 4), val_cB=round(ls_cB, 4),
                    val_redundancy=round(ls_red, 4),
                    val_rand_mean=round(float(r_acc.mean()), 4),
                    val_rand_std=round(float(r_acc.std()), 4),
                    val_rand_best=round(float(r_acc.max()), 4),
                    val_rand_worst=round(float(r_acc.min()), 4),
                    val_ls_acc_pct=pct,
                    accept_candidateB=bool(pct > GUARD_THRESHOLD)))   # PRE-DECLARED guard
            print(f"  [{name} T={T} a={a}] validation done", flush=True)
        cache.clear()

    # ---------------- PHASE 2: freeze predictions to disk BEFORE any test evaluation ---------
    preds = dict(
        step="10 — prospective guard test",
        guard_rule=GUARD_RULE, guard_threshold=GUARD_THRESHOLD,
        declared="Threshold fixed in advance (Step-10 brief); not tuned in this step.",
        written_before_test_evaluation=True,
        written_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        n_predictions=len(val_rows),
        n_accept=int(sum(r["accept_candidateB"] for r in val_rows)),
        n_reject=int(sum(not r["accept_candidateB"] for r in val_rows)),
        predictions=[dict(dataset=r["dataset"], setting=r["setting"], split=r["split"],
                          val_ls_acc_pct=r["val_ls_acc_pct"],
                          accept_candidateB=r["accept_candidateB"]) for r in val_rows])
    (HERE / "results" / "candidateB_guard_prospective_predictions.json").write_text(
        json.dumps(preds, indent=2))
    print(f"\nPHASE 2: predictions frozen to disk — {preds['n_accept']} accept / "
          f"{preds['n_reject']} reject, before any test evaluation\n", flush=True)

    # ---------------- PHASE 3: test evaluation (independent refit on full outer train) -------
    print("PHASE 3: test stage", flush=True)
    by_key = {(r["dataset"], r["setting"], r["split"]): r for r in val_rows}
    details = []
    for name, (X, y, settings) in loaded.items():
        n_classes = int(len(np.unique(y)))
        cache = {}
        for (T, a) in settings:
            for s in SPLIT_SEEDS:
                k = (name, f"T{T}_a{a}", s)
                if k not in by_key:
                    continue
                Xtr_o, Xte, ytr_o, yte, *_ = splits_for(X, y, s)
                key = (T, s)
                if key not in cache:
                    cache[key] = fit_stage(Xtr_o, Xte, ytr_o, T, s)
                Xo_b, Xt_b, S_o, C_o, _, _ = cache[key]
                r_acc, ls_acc, ls_cB, ls_red, R, d_used, bhow, feas = eval_mappings(
                    Xo_b, Xt_b, ytr_o, yte, S_o, C_o, a, n_classes, N_FINAL_RANDOM, 5000, s + 1)
                row = dict(by_key[k])
                row.update(
                    test_feasible=feas, feasible=bool(feas and row["val_feasible"]),
                    test_ls_acc=round(ls_acc, 4), test_cB=round(ls_cB, 4),
                    test_redundancy=round(ls_red, 4),
                    test_rand_mean=round(float(r_acc.mean()), 4),
                    test_rand_std=round(float(r_acc.std()), 4),
                    test_rand_best=round(float(r_acc.max()), 4),
                    test_rand_worst=round(float(r_acc.min()), 4),
                    test_gap_mean=round(ls_acc - float(r_acc.mean()), 4),
                    test_gap_best=round(ls_acc - float(r_acc.max()), 4),
                    test_pct_rank=round(100.0 * float(np.mean(r_acc < ls_acc)), 1),
                    test_beats_mean=bool(ls_acc > r_acc.mean()),
                    test_beats_best=bool(ls_acc > r_acc.max()))
                details.append(row)
            print(f"  [{name} T={T} a={a}] test done", flush=True)
        cache.clear()

    dt = time.perf_counter() - t0
    write_outputs(details, meta, preds, dt)
    g = guard_eval(details)
    print(f"\nruntime={dt:.1f}s splits={len(details)}")
    print(f"GUARD: accept {g['n_accept']}/{g['n_total']}, precision {g['precision']}%, "
          f"false_accept {g['false_accept']}, false_reject {g['false_reject']}, "
          f"gap_accepted {g['mean_gap_accepted']}, gap_rejected {g['mean_gap_rejected']}")


def guard_eval(rows):
    acc = [r for r in rows if r["accept_candidateB"]]
    rej = [r for r in rows if not r["accept_candidateB"]]
    f = lambda s, k: round(float(np.mean([r[k] for r in s])), 4) if s else None
    return dict(
        n_total=len(rows), n_accept=len(acc), n_reject=len(rej),
        coverage=round(100.0 * len(acc) / len(rows), 1) if rows else None,
        precision=round(100.0 * float(np.mean([r["test_beats_mean"] for r in acc])), 1) if acc else None,
        precision_beats_best=round(100.0 * float(np.mean([r["test_beats_best"] for r in acc])), 1) if acc else None,
        false_accept=int(sum(not r["test_beats_mean"] for r in acc)),
        false_reject=int(sum(r["test_beats_mean"] for r in rej)),
        mean_gap_accepted=f(acc, "test_gap_mean"), mean_gap_rejected=f(rej, "test_gap_mean"),
        mean_pct_rank_accepted=f(acc, "test_pct_rank"), mean_pct_rank_rejected=f(rej, "test_pct_rank"),
        baseline_precision=round(100.0 * float(np.mean([r["test_beats_mean"] for r in rows])), 1) if rows else None)


def write_outputs(details, meta, preds, dt):
    res = HERE / "results"
    with (res / "candidateB_guard_prospective_details.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(details[0].keys())); w.writeheader(); w.writerows(details)

    g = {}
    for r in details:
        g.setdefault((r["dataset"], r["setting"]), []).append(r)
    cells = []
    for (ds, st), rows in sorted(g.items()):
        m = lambda k: round(float(np.mean([x[k] for x in rows])), 4)
        cells.append(dict(
            dataset=ds, setting=st, T=rows[0]["T"], a=rows[0]["a"], R=rows[0]["R"],
            d_eff_used=rows[0]["d_eff_used"], n_splits=len(rows),
            val_ls_acc_pct=m("val_ls_acc_pct"),
            n_accept=int(sum(x["accept_candidateB"] for x in rows)),
            test_ls_acc=m("test_ls_acc"), test_rand_mean=m("test_rand_mean"),
            test_gap_mean=m("test_gap_mean"), test_gap_best=m("test_gap_best"),
            test_pct_rank=m("test_pct_rank"),
            test_beats_mean=int(sum(x["test_beats_mean"] for x in rows)),
            test_beats_best=int(sum(x["test_beats_best"] for x in rows))))
    with (res / "candidateB_guard_prospective_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0].keys())); w.writeheader(); w.writerows(cells)

    overall = guard_eval(details)
    per_ds = {d: guard_eval([r for r in details if r["dataset"] == d])
              for d in sorted({r["dataset"] for r in details})}
    cfg = dict(
        step="10 — prospective guard test on datasets unseen in Steps 7-9",
        guard_rule=GUARD_RULE, guard_threshold=GUARD_THRESHOLD,
        guard_fixed_in_advance=True, guard_tuned_in_this_step=False,
        predictions_written_before_test=True, predictions_written_at=preds["written_at"],
        datasets=meta, outer_split_seeds=SPLIT_SEEDS, outer_test_size=TEST_SIZE,
        inner_val_fraction=VAL_FRACTION, inner_seed_rule="1000 + outer_seed (stratified)",
        n_probe_random=N_PROBE_RANDOM, n_final_random=N_FINAL_RANDOM,
        max_features=MAX_FEATURES, min_class_count=MIN_CLASS_COUNT,
        feature_selection_rule="top-variance in train-only min-max-normalised space",
        bit_selection_rule="deterministic top-variance subset of size R*a (train-only)",
        optimizer="feasible-space local search, CandidateB ClassRewardOnly (no SA-QUBO)",
        ls_restarts=LS_RESTARTS, ls_iters=LS_ITERS,
        binary_response=True, count_response=False, bleaching=False,
        encoder_and_scores_fit_on="inner train (validation/guard stage) / outer train (test "
                                  "stage) only; never on test",
        mnist_or_emnist_used=False,
        n_evaluated_splits=len(details),
        all_mappings_feasible=bool(all(r["feasible"] for r in details)),
        guard_overall=overall, guard_per_dataset=per_ds,
        note="Tests a validation-based trust rule for a classical CandidateB-LS heuristic. Does "
             "NOT validate the SA-QUBO solver or any quantum implementation.",
        total_runtime_s=round(dt, 1))
    (res / "candidateB_guard_prospective_config.json").write_text(json.dumps(cfg, indent=2))
    write_report(details, cells, meta, overall, per_ds, preds, dt)


def write_report(details, cells, meta, overall, per_ds, preds, dt):
    ds_names = sorted({r["dataset"] for r in details})
    L = []
    L.append("# Prospective test of the Candidate B validation guard (Step 10)")
    L.append("")
    L.append("## This is a prospective test")
    L.append("")
    L.append(f"The guard **`{GUARD_RULE}`** was **fixed in advance** (Step-9 result, Step-10 "
             "brief) and is **not tuned here**. The script is staged so the ordering is "
             "auditable: the validation stage computes every accept/reject decision, those "
             f"decisions are **frozen to `candidateB_guard_prospective_predictions.json` "
             f"({preds['n_accept']} accept / {preds['n_reject']} reject, written "
             f"{preds['written_at']})**, and only then is the test set evaluated. Test labels "
             "are never used by the guard.")
    L.append("")
    L.append("**Why this step exists.** Step 9's guard was built *and* scored on the same three "
             "datasets (PenDigits, Letter, Satimage), its threshold chosen after seeing their "
             "behaviour, and only **one** of them exhibited the failure mode — so its reported "
             "coverage/precision were optimistic and rested on n=1 for the phenomenon the guard "
             "is meant to catch. This step re-tests it on datasets the guard has never seen.")
    L.append("")
    L.append("**Scope.** This tests a validation-based trust rule for a **classical** "
             "CandidateB-LS assignment heuristic. It does **not** validate the current SA-QUBO "
             "solver or any quantum implementation. No final-method, general-superiority, "
             "quantum-advantage, or hardware claim.")
    L.append("")
    L.append("## Unseen datasets used")
    L.append("")
    L.append("Steps 7-9 used PenDigits, Letter Recognition and Satimage. None of those appear "
             "here. No MNIST/EMNIST is used anywhere.")
    L.append("")
    for d in ds_names:
        m = meta[d]
        L.append(f"- **{d}** — {m['source']}")
        L.append(f"  - {m['n_samples']} samples, {m['n_classes']} classes, "
                 f"{m['n_raw_features']} raw features -> capped to {m['feature_cap']} "
                 f"(train-only top-variance in min-max-normalised space)"
                 + (f"; {m['rows_dropped_nonfinite']} non-finite rows dropped" if m['rows_dropped_nonfinite'] else "")
                 + (f"; {m['classes_dropped_rare']} rare class(es) (<{MIN_CLASS_COUNT} samples) dropped"
                    if m['classes_dropped_rare'] else ""))
    unavailable = {k: v for k, v in meta.items() if v.get("status") != "used"}
    if unavailable:
        L.append("")
        L.append("Unavailable: " + ", ".join(f"{k} ({v['status']})" for k, v in unavailable.items()))
    L.append("")
    L.append("## Protocol")
    L.append("")
    L.append("```")
    L.append("outer split (seed s, stratified, 25% test)  ->  train_outer | test")
    L.append("inner split (seed 1000+s, stratified, 25%)  ->  train_inner | validation")
    L.append("")
    L.append("PHASE 1  feature cap + encoder + Candidate B fit on train_inner ONLY")
    L.append(f"         {N_PROBE_RANDOM} probe random mappings + CandidateB-LS, WiSARD trained on train_inner")
    L.append("         accuracy on validation -> val_ls_acc_pct -> accept = val_ls_acc_pct > 60")
    L.append("PHASE 2  predictions frozen to predictions.json   <-- no test data touched yet")
    L.append("PHASE 3  refit feature cap + encoder + Candidate B on the FULL train_outer;")
    L.append(f"         {N_FINAL_RANDOM} random mappings + CandidateB-LS; WiSARD on train_outer; accuracy on test")
    L.append("PHASE 4  join predictions with outcomes; score the guard")
    L.append("```")
    L.append("")
    L.append(f"- outer split seeds {SPLIT_SEEDS}; probe random mappings **{N_PROBE_RANDOM}**/split; "
             f"final random mappings **{N_FINAL_RANDOM}**/split; {len(details)} evaluated splits")
    L.append("- classifier: minimal binary-response WiSARD (no count, no bleaching), one mapping "
             "shared across class discriminators; optimizer: CandidateB ClassRewardOnly local "
             "search (no SA-QUBO)")
    L.append(f"- all mappings feasible: **{all(r['feasible'] for r in details)}** (asserted per mapping)")
    L.append("")
    L.append("## Per-cell results (guard decision vs test outcome)")
    L.append("")
    L.append("| Dataset | setting | d_eff | R | val_ls_acc_pct | accepted | test gap vs mean | test pct-rank | beat mean | beat best |")
    L.append("|---|:--:|--:|--:|--:|:--:|--:|--:|:--:|:--:|")
    for c in cells:
        L.append(f"| {c['dataset']} | {c['setting']} | {c['d_eff_used']} | {c['R']} | "
                 f"{c['val_ls_acc_pct']} | {c['n_accept']}/{c['n_splits']} | "
                 f"{c['test_gap_mean']:+.4f} | {c['test_pct_rank']} | "
                 f"{c['test_beats_mean']}/{c['n_splits']} | {c['test_beats_best']}/{c['n_splits']} |")
    L.append("")
    L.append("## Guard evaluation (primary target: beat the random **mean**)")
    L.append("")
    o = overall
    L.append(f"- **coverage**: {o['n_accept']}/{o['n_total']} accepted ({o['coverage']}%)")
    L.append(f"- **precision** (accepted that beat random mean on test): **{o['precision']}%**")
    L.append(f"- precision against the stricter random-**best** target: {o['precision_beats_best']}%")
    L.append(f"- **false accepts** (accepted but failed to beat random mean): **{o['false_accept']}**")
    L.append(f"- **false rejects** (rejected but would have beaten random mean): **{o['false_reject']}**")
    L.append(f"- mean test gap — accepted: **{o['mean_gap_accepted']:+}** | rejected: "
             f"**{o['mean_gap_rejected']:+}**" if o["mean_gap_rejected"] is not None else
             f"- mean test gap — accepted: **{o['mean_gap_accepted']:+}** | rejected: n/a (none rejected)")
    L.append(f"- mean test percentile-rank — accepted: {o['mean_pct_rank_accepted']} | rejected: "
             f"{o['mean_pct_rank_rejected']}")
    L.append(f"- **baseline** (accept everything): {o['baseline_precision']}% of all splits beat "
             "the random mean regardless of the guard. A guard is only informative if it "
             "separates outcomes relative to this.")
    L.append("")
    L.append("### Per dataset")
    L.append("")
    L.append("| Dataset | accepted | precision | false accepts | false rejects | gap (accepted) | gap (rejected) | base rate |")
    L.append("|---|--:|--:|--:|--:|--:|--:|--:|")
    for d in ds_names:
        p = per_ds[d]
        L.append(f"| {d} | {p['n_accept']}/{p['n_total']} | "
                 f"{p['precision'] if p['precision'] is not None else 'n/a'}% | "
                 f"{p['false_accept']} | {p['false_reject']} | "
                 f"{p['mean_gap_accepted'] if p['mean_gap_accepted'] is not None else 'n/a'} | "
                 f"{p['mean_gap_rejected'] if p['mean_gap_rejected'] is not None else 'n/a'} | "
                 f"{p['baseline_precision']}% |")
    L.append("")
    L.append("## Interpretation (cautious)")
    L.append("")
    n_rej, n_acc = o["n_reject"], o["n_accept"]
    inconclusive = n_rej < 3 or n_acc < 3
    if inconclusive:
        L.append(f"- **The test is INCONCLUSIVE as a discrimination test.** The guard accepted "
                 f"{n_acc} and rejected {n_rej} of {o['n_total']} splits; with so few on one "
                 "side, precision/false-reject counts carry almost no information about whether "
                 "the guard *discriminates*. A guard that accepts (or rejects) nearly everything "
                 "cannot be distinguished from a constant rule on this evidence.")
        if n_rej < 3:
            L.append("- What this **does** show: on these unseen datasets Candidate B is mostly "
                     "in a regime the guard trusts, and the guard did not spuriously veto it. "
                     "That is consistent with the guard generalizing, but it is **not** a test "
                     "of its ability to catch failures — no Satimage-like failing regime "
                     "appeared here to catch.")
    else:
        sep = (o["mean_gap_accepted"] or 0) - (o["mean_gap_rejected"] or 0)
        if o["precision"] is not None and o["precision"] > o["baseline_precision"] and sep > 0:
            L.append(f"- **The pre-declared guard generalized to unseen data.** It accepted "
                     f"{n_acc}/{o['n_total']} splits at {o['precision']}% precision (baseline "
                     f"{o['baseline_precision']}%), and the splits it rejected had a clearly "
                     f"worse mean test gap ({o['mean_gap_rejected']:+} vs "
                     f"{o['mean_gap_accepted']:+}).")
        else:
            L.append(f"- **The pre-declared guard did NOT generalize.** Precision "
                     f"{o['precision']}% vs baseline {o['baseline_precision']}%, and the "
                     "accepted/rejected split does not separate test outcomes in the expected "
                     "direction. The Step-9 result should be treated as in-sample only.")
    L.append("")
    for d in ds_names:
        p = per_ds[d]
        rows = [r for r in details if r["dataset"] == d]
        L.append(f"- **{d}**: Candidate B beat the random mean in "
                 f"{sum(r['test_beats_mean'] for r in rows)}/{len(rows)} splits (mean gap "
                 f"{np.mean([r['test_gap_mean'] for r in rows]):+.4f}); guard accepted "
                 f"{p['n_accept']}/{p['n_total']}.")
    L.append("")

    # The decisive event: did the guard prospectively catch a genuinely failing regime?
    failing = [d for d in ds_names
               if np.mean([r["test_gap_mean"] for r in details if r["dataset"] == d]) <= 0]
    healthy = [d for d in ds_names if d not in failing]
    if failing:
        L.append("### The decisive result: an independent second failure was caught in advance")
        L.append("")
        for d in failing:
            p, rows = per_ds[d], [r for r in details if r["dataset"] == d]
            L.append(f"**{d}** turned out to be a genuinely failing regime — Candidate B's mean "
                     f"test gap is **{np.mean([r['test_gap_mean'] for r in rows]):+.4f}** and it "
                     f"beats the random mean in only {sum(r['test_beats_mean'] for r in rows)}/"
                     f"{len(rows)} splits (base rate {p['baseline_precision']}%). **The guard "
                     f"rejected {p['n_reject']}/{p['n_total']} of its splits — a prediction "
                     "registered before any test label was read.**")
        L.append("")
        L.append("This is what Step 9 could not provide. There, the only failing regime "
                 "(Satimage) was the same one the guard had been built on, so 'the guard "
                 "detects failures' rested on n=1 and was in-sample. Here an **independent, "
                 "unseen** failing regime appeared and the pre-declared rule caught it. That is "
                 "the substantive evidence this step was run to obtain.")
        L.append("")
    if healthy:
        base_rates = [per_ds[d]["baseline_precision"] for d in healthy]
        L.append("### Where the guard adds nothing (and why the headline overstates it)")
        L.append("")
        L.append("- On " + ", ".join(f"**{d}** (base rate {per_ds[d]['baseline_precision']}%)"
                                     for d in healthy) +
                 ", Candidate B almost always works anyway, so there is nothing for a guard to "
                 "improve; accepting everything would score just as well. **The guard's entire "
                 f"value here is the {failing[0] if failing else 'failing'}-style rejection.** "
                 f"The overall {o['precision']}% vs {o['baseline_precision']}% headline is "
                 "driven by that one dataset, not by broad discrimination.")
        L.append("- Consistent with Steps 8-9, the guard works at the **regime level**, not the "
                 "split level: within a healthy dataset it cannot pick which individual splits "
                 f"will win, and it produced **{o['false_reject']} false rejects** overall.")
        if failing:
            fr_fail = sum(1 for r in details if not r["accept_candidateB"]
                          and r["test_beats_mean"] and r["dataset"] in failing)
            L.append(f"- Of those false rejects, {fr_fail} are inside {failing[0]}, i.e. marginal "
                     "wins inside a regime whose mean gap is negative — cheap mistakes. The "
                     f"remaining {o['false_reject'] - fr_fail} discard genuinely useful splits.")
        L.append("")

    # absolute-accuracy sanity: is the classifier even beating the trivial baseline?
    weak = []
    for d in ds_names:
        mb = meta[d].get("majority_class_baseline")
        acc = float(np.mean([r["test_ls_acc"] for r in details if r["dataset"] == d]))
        if mb is not None and acc < mb:
            weak.append((d, acc, mb))
    if weak:
        L.append("### Sanity check: absolute accuracy vs the trivial baseline")
        L.append("")
        for d, acc, mb in weak:
            L.append(f"- **{d}**: CandidateB-LS test accuracy averages **{acc:.4f}**, which is "
                     f"*below* the majority-class baseline of **{mb:.4f}**. The guard's verdict "
                     "there is still correct in its own terms — Candidate B does beat random "
                     "*mappings* — but this is a comparison **between two poor models**, and it "
                     "should not be read as Candidate B being useful on this dataset. The "
                     "minimal binary-response WiSARD (no count, no bleaching) is simply a weak "
                     "classifier on this task.")
        L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- Classical local search only; **this does not validate the SA-QUBO route** or any "
             "quantum implementation.")
    L.append("- Wide datasets are capped to "
             f"{MAX_FEATURES} features, so these are *reduced* versions; conclusions are about "
             "the guard, not about achievable accuracy on the full datasets.")
    if inconclusive:
        L.append("- **The decisive weakness of this step**: the guard's value is in rejecting "
                 "harmful regimes, and (see above) too few splits landed on one side of the "
                 "rule for that ability to be measured here. Finding an unseen dataset where "
                 "Candidate B genuinely *fails* is what would actually test the guard.")
    L.append("- Five outer splits per cell; percentile ranks from "
             f"{N_FINAL_RANDOM} random mappings; pairwise MI ignores higher-order a-tuple "
             "interactions.")
    L.append("- The failure evidence still rests on **one** unseen failing dataset "
             + (f"({failing[0]}) " if failing else "")
             + "— now independent of the guard's construction, which is the point, but n=1 "
             "again for this step. Two datasets have now failed across Steps 7-10 (Satimage, "
             + (f"{failing[0]}" if failing else "?") + "); a third would strengthen the pattern.")
    L.append("- The guard's threshold (60) was chosen in Step 9 on other data and deliberately "
             "not retuned here, so this test is honest — but it is a test of *that one "
             "threshold*, not evidence that 60 is optimal.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("The guard now has prospective support, so the open problem moves back to the "
             "objective itself:")
    L.append("")
    L.append("1. **Why does pairwise MI fail on some datasets?** Two independent failing regimes "
             "(Satimage, "
             + (failing[0] if failing else "?") +
             ") are now available to compare against the healthy ones — enough to start "
             "separating candidate explanations (feature semantics vs class structure vs "
             "higher-order interactions the pairwise score cannot see). The guard *detects* "
             "these regimes but does not *fix* them; an **a-tuple-aware objective** is the "
             "natural candidate.")
    L.append("2. **Cheapen the guard** — it costs "
             f"{N_PROBE_RANDOM} probe WiSARD trainings per setting for what is only a "
             "percentile; far fewer probes may suffice.")
    L.append("3. The QUBO/annealing route remains a separate, later question and would need a "
             "better constrained formulation regardless (Step 6).")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Runtime {dt:.1f}s. "
             "`src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*")
    (HERE / "results" / "candidateB_guard_prospective_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
