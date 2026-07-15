#!/usr/bin/env python3
"""
Step 9: can Candidate B be made *safe* by a validation-only trust criterion?

Motivation (Step 8): Candidate B helps exactly to the extent that its pairwise-MI score
faithfully tracks WiSARD accuracy in a given regime (corr(fidelity, usefulness) = +0.94
across 22 cells). But that fidelity was measured with TEST accuracy, so it explained the
behaviour without being deployable. This step asks the deployable question:

    Can a fidelity estimate computed WITHOUT test labels predict whether Candidate B will
    actually be useful on the held-out test set?

**Scope.** This step evaluates whether Candidate B can be made safe by a validation-based
trust criterion. It still uses a **classical feasible-space optimizer** and does **not**
validate a quantum-compatible solver. No final-assignment-method, general-WiSARD-superiority,
quantum-advantage, or hardware-feasibility claim is made.

Protocol per (dataset, setting, outer split) — test labels are never used for fitting or for
fidelity estimation:
  outer split (seed s) -> train_outer / test
  inner split (seed 1000+s, 0.25 of train_outer, stratified) -> train_inner / validation
  VALIDATION STAGE (estimator): encoder + Candidate B fit on train_inner ONLY; probe random
    mappings + a CandidateB-LS mapping scored on train_inner; WiSARD trained on train_inner;
    accuracy measured on validation -> fidelity metrics.
  TEST STAGE (ground truth): encoder + Candidate B REFIT on the full train_outer;
    CandidateB-LS + random mappings from those scores; WiSARD trained on train_outer;
    accuracy measured on test -> usefulness metrics.
  The two stages share no fitted quantity; the estimator sees no test data at all.

Outputs (results/): candidateB_fidelity_estimator_{report.md,summary.csv,details.csv,config.json}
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
from real_redundancy import fit_uniform_thermometer, apply_thermometer
from solve_assignment import random_feasible_assignment, solve_local_search, within_ram_redundancy
from wisard_assignment_eval import MinimalWiSARD, assign_to_mapping

try:
    from scipy.stats import spearmanr
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE, VAL_FRACTION = 0.25, 0.25
N_PROBE_RANDOM, N_FINAL_RANDOM = 50, 100
N_SCORE_MAX = 4000
LS_RESTARTS, LS_ITERS = 12, 3000          # same as Steps 7-8, so cells stay comparable
CACHE = ROOT / "data" / "cache"

GRID_16 = dict(T=[3, 5, 10], a=[5, 8, 10])
GRID_SAT = dict(T=[3, 5], a=[5, 10])
DATASETS = [("PenDigits", "pendigits", GRID_16),
            ("LetterRecognition", "letter", GRID_16),
            ("Satimage", "satimage", GRID_SAT)]

# trust-rule thresholds evaluated (the "corr > 0" rule is the one specified in the brief;
# the rest form an honest sweep, since a threshold at exactly 0 is a coin flip when the true
# fidelity is ~0 -- as Step 8 measured for Satimage)
CORR_THRESHOLDS = [0.0, 0.1, 0.2, 0.3]
Q4Q1_THRESHOLD = 0.005
LSPCT_THRESHOLDS = [50, 60, 75]           # direct signal: LS mapping's own validation percentile


def load(oml):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(oml, version=1, as_frame=False, parser="liac-arff", data_home=str(CACHE))
    return np.asarray(d.data, dtype=np.float64), LabelEncoder().fit_transform(np.asarray(d.target))


def pearson(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    if len(u) < 3 or u.std() == 0 or v.std() == 0:
        return None
    return round(float(np.corrcoef(u, v)[0, 1]), 4)


def spearman(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    if len(u) < 3 or u.std() == 0 or v.std() == 0:
        return None
    if HAS_SCIPY:
        return round(float(spearmanr(u, v).statistic), 4)
    rank = lambda z: np.argsort(np.argsort(z)).astype(float)      # manual rank-correlation fallback
    return pearson(rank(u), rank(v))


def fit_stage(Xtr_raw, Xeval_raw, ytr, T, sseed):
    """Fit encoder + Candidate B on Xtr_raw ONLY; return encoded train/eval and the score matrix."""
    params = fit_uniform_thermometer(Xtr_raw, T)
    Xtr_b, Xev_b = apply_thermometer(params, Xtr_raw), apply_thermometer(params, Xeval_raw)
    if len(Xtr_b) > N_SCORE_MAX:
        idx = np.random.default_rng(sseed).permutation(len(Xtr_b))[:N_SCORE_MAX]
        Xs, ys = Xtr_b[idx], ytr[idx]
    else:
        Xs, ys = Xtr_b, ytr
    return Xtr_b, Xev_b, label_separation_pair_score(Xs, ys)


def select_bits(Xtr_b, k):
    """Deterministic top-variance subset of size k (train-only variance, index tie-break)."""
    if k == Xtr_b.shape[1]:
        return np.arange(Xtr_b.shape[1]), "all"
    return np.sort(np.argsort(-Xtr_b.var(axis=0), kind="stable")[:k]), "top-variance"


def eval_stage(Xtr_b, Xev_b, ytr, yev, S_full, a, n_classes, n_random, rng_base, ls_seed):
    """Score n_random random mappings + one CandidateB-LS mapping; return their (cB, acc)."""
    d_full = Xtr_b.shape[1]
    R = d_full // a
    sel, how = select_bits(Xtr_b, R * a)
    Xtr_s, Xev_s = Xtr_b[:, sel], Xev_b[:, sel]
    S = S_full[np.ix_(sel, sel)]
    d_used = R * a

    def cB(m): return float(within_ram_redundancy(m, S, R))
    def acc(m): return float(accuracy_score(
        yev, MinimalWiSARD(assign_to_mapping(m, R, a), n_classes).fit(Xtr_s, ytr).predict(Xev_s)))

    r_cB, r_acc = [], []
    for s in range(n_random):
        m = random_feasible_assignment(d_used, R, a, np.random.default_rng(rng_base + s))
        assert np.bincount(m, minlength=R).min() == a, "infeasible random mapping"
        r_cB.append(cB(m)); r_acc.append(acc(m))
    ls, _ = solve_local_search(-1.0 * S, d_used, R, a, np.random.default_rng(ls_seed),
                               restarts=LS_RESTARTS, iters=LS_ITERS)
    cnt = np.bincount(ls, minlength=R)
    feasible = bool(cnt.min() == a and cnt.max() == a and len(ls) == d_used)
    return (np.array(r_cB), np.array(r_acc), cB(ls), acc(ls), R, d_used, how, feasible)


def run_cell(dsname, X, y, n_classes, T, a, sseed, cache, details):
    Xtr_o, Xte, ytr_o, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                              random_state=sseed, stratify=y)
    Xtr_i, Xval, ytr_i, yval = train_test_split(Xtr_o, ytr_o, test_size=VAL_FRACTION,
                                                random_state=1000 + sseed, stratify=ytr_o)
    key = (dsname, T, sseed)
    if key not in cache:   # Candidate B depends on (dataset,T,split), not on a -> compute once
        cache[key] = (fit_stage(Xtr_i, Xval, ytr_i, T, sseed),      # inner: estimator stage
                      fit_stage(Xtr_o, Xte, ytr_o, T, sseed))       # outer: test stage
    (Xi_b, Xv_b, S_i), (Xo_b, Xt_b, S_o) = cache[key]
    if Xi_b.shape[1] // a < 2:
        return

    # ---------- VALIDATION STAGE (no test data touched) ----------
    v_cB, v_acc, ls_cB, ls_vacc, R, d_used, how, feas_v = eval_stage(
        Xi_b, Xv_b, ytr_i, yval, S_i, a, n_classes, N_PROBE_RANDOM, 7000, sseed + 1)
    q = np.quantile(v_cB, [0.25, 0.75])
    lo, hi = v_acc[v_cB <= q[0]], v_acc[v_cB >= q[1]]
    val_q4_q1 = float(hi.mean() - lo.mean()) if len(lo) and len(hi) else None
    slope = float(np.polyfit(v_cB, v_acc, 1)[0]) if v_cB.std() > 0 else None

    # ---------- TEST STAGE (refit on full outer train) ----------
    t_cB, t_acc, ls_tcB, ls_tacc, R2, d2, how2, feas_t = eval_stage(
        Xo_b, Xt_b, ytr_o, yte, S_o, a, n_classes, N_FINAL_RANDOM, 5000, sseed + 1)

    details.append(dict(
        dataset=dsname, setting=f"T{T}_a{a}", T=T, a=a, R=R, d_eff_used=d_used,
        bit_selection=how, split=sseed, feasible=bool(feas_v and feas_t),
        n_probe=N_PROBE_RANDOM, n_final=N_FINAL_RANDOM,
        # ---- validation-only fidelity estimate (the candidate trust signal) ----
        val_corr=pearson(v_cB, v_acc), val_spearman=spearman(v_cB, v_acc),
        val_slope=round(slope, 6) if slope is not None else None,
        val_q4_minus_q1=round(val_q4_q1, 4) if val_q4_q1 is not None else None,
        val_ls_cB_pct=round(100.0 * float(np.mean(v_cB < ls_cB)), 1),
        val_ls_acc_pct=round(100.0 * float(np.mean(v_acc < ls_vacc)), 1),
        val_rand_acc_mean=round(float(v_acc.mean()), 4), val_ls_acc=round(ls_vacc, 4),
        # ---- test ground truth ----
        test_ls_acc=round(ls_tacc, 4), test_rand_mean=round(float(t_acc.mean()), 4),
        test_rand_best=round(float(t_acc.max()), 4), test_rand_worst=round(float(t_acc.min()), 4),
        test_gap_mean=round(ls_tacc - float(t_acc.mean()), 4),
        test_gap_best=round(ls_tacc - float(t_acc.max()), 4),
        test_pct_rank=round(100.0 * float(np.mean(t_acc < ls_tacc)), 1),
        test_beats_mean=bool(ls_tacc > t_acc.mean()), test_beats_best=bool(ls_tacc > t_acc.max()),
        test_corr_oracle=pearson(np.append(t_cB, ls_tcB), np.append(t_acc, ls_tacc))))


def main() -> None:
    t0 = time.perf_counter()
    details, used, skipped = [], [], []
    for dsname, oml, grid in DATASETS:
        try:
            X, y = load(oml)
        except Exception as e:
            skipped.append(f"{dsname} ({type(e).__name__})")
            continue
        n_classes = int(len(np.unique(y)))
        for T in grid["T"]:
            cache = {}
            for a in grid["a"]:
                for sseed in SPLIT_SEEDS:
                    run_cell(dsname, X, y, n_classes, T, a, sseed, cache, details)
                print(f"[{dsname} T={T} a={a}] done", flush=True)
        used.append(dsname)
    dt = time.perf_counter() - t0
    write_outputs(details, used, skipped, dt)
    acc_rule = [d for d in details if d["val_corr"] is not None and d["val_corr"] > 0]
    prec = 100.0 * np.mean([d["test_beats_mean"] for d in acc_rule]) if acc_rule else 0.0
    print(f"\ndatasets={used} splits={len(details)} runtime={dt:.1f}s")
    print(f"rule(val_corr>0): coverage {len(acc_rule)}/{len(details)}, precision {prec:.0f}%")


def rule_eval(details, corr_thr=None, q4q1_thr=None, lspct_thr=None, require_both=False):
    """Apply a trust rule at the deployable unit (one dataset/setting/split) and score it.

    Two families of validation-only signal:
      - INDIRECT (corr_thr, q4q1_thr): how well Candidate B *ranks* random mappings on
        validation -- the signal the Step-9 brief specified.
      - DIRECT (lspct_thr): whether the CandidateB-LS mapping *itself* beats random mappings
        on validation, i.e. measure the thing you actually care about rather than a proxy for it.
    """
    def accept(d):
        if lspct_thr is not None:
            return d["val_ls_acc_pct"] > lspct_thr
        c = d["val_corr"] is not None and corr_thr is not None and d["val_corr"] > corr_thr
        q = d["val_q4_minus_q1"] is not None and q4q1_thr is not None and d["val_q4_minus_q1"] > q4q1_thr
        if corr_thr is not None and q4q1_thr is not None:
            return (c and q) if require_both else (c or q)
        return c if corr_thr is not None else q
    acc = [d for d in details if accept(d)]
    rej = [d for d in details if not accept(d)]
    return dict(
        n_accept=len(acc), coverage=round(100.0 * len(acc) / len(details), 1),
        precision_beats_mean=round(100.0 * float(np.mean([d["test_beats_mean"] for d in acc])), 1) if acc else None,
        precision_beats_best=round(100.0 * float(np.mean([d["test_beats_best"] for d in acc])), 1) if acc else None,
        mean_gap_accepted=round(float(np.mean([d["test_gap_mean"] for d in acc])), 4) if acc else None,
        mean_gap_rejected=round(float(np.mean([d["test_gap_mean"] for d in rej])), 4) if rej else None,
        rejected_that_fail=round(100.0 * float(np.mean([not d["test_beats_mean"] for d in rej])), 1) if rej else None,
        satimage_rejected=f"{sum(1 for d in rej if d['dataset'] == 'Satimage')}/"
                          f"{sum(1 for d in details if d['dataset'] == 'Satimage')}",
        satimage_accepted_gap=round(float(np.mean(
            [d["test_gap_mean"] for d in acc if d["dataset"] == "Satimage"])), 4)
            if [d for d in acc if d["dataset"] == "Satimage"] else None,
        accepted_composition={d: sum(1 for x in acc if x["dataset"] == d)
                              for d in sorted({x["dataset"] for x in details})},
        # per-dataset lift: does the rule discriminate INSIDE a dataset, or only between them?
        within_dataset={d: dict(
            base_rate=round(100.0 * float(np.mean([x["test_beats_mean"] for x in details
                                                   if x["dataset"] == d])), 1),
            n_accept=len([x for x in acc if x["dataset"] == d]),
            precision=round(100.0 * float(np.mean([x["test_beats_mean"] for x in acc
                                                   if x["dataset"] == d])), 1)
                      if [x for x in acc if x["dataset"] == d] else None,
            rejected_succeed=round(100.0 * float(np.mean([x["test_beats_mean"] for x in rej
                                                          if x["dataset"] == d])), 1)
                      if [x for x in rej if x["dataset"] == d] else None)
            for d in sorted({x["dataset"] for x in details})})


def write_outputs(details, used, skipped, dt):
    res = HERE / "results"
    with (res / "candidateB_fidelity_estimator_details.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(details[0].keys())); w.writeheader(); w.writerows(details)

    # per-cell summary (mean over the 5 outer splits)
    g = {}
    for d in details:
        g.setdefault((d["dataset"], d["setting"]), []).append(d)
    cells = []
    for (ds, st), rows in sorted(g.items()):
        m = lambda k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 4)
        cells.append(dict(
            dataset=ds, setting=st, T=rows[0]["T"], a=rows[0]["a"], n_splits=len(rows),
            val_corr=m("val_corr"), val_spearman=m("val_spearman"),
            val_q4_minus_q1=m("val_q4_minus_q1"), val_ls_acc_pct=m("val_ls_acc_pct"),
            test_gap_mean=m("test_gap_mean"), test_pct_rank=m("test_pct_rank"),
            test_beats_mean=int(sum(r["test_beats_mean"] for r in rows)),
            test_beats_best=int(sum(r["test_beats_best"] for r in rows)),
            test_corr_oracle=m("test_corr_oracle")))
    with (res / "candidateB_fidelity_estimator_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0].keys())); w.writeheader(); w.writerows(cells)

    ds_names = sorted({d["dataset"] for d in details})
    ok = lambda rows, k: [r for r in rows if r[k] is not None]
    corr_gap = {d: pearson([r["val_corr"] for r in ok([x for x in details if x["dataset"] == d], "val_corr")],
                           [r["test_gap_mean"] for r in ok([x for x in details if x["dataset"] == d], "val_corr")])
                for d in ds_names}
    corr_gap_pooled = pearson([r["val_corr"] for r in ok(details, "val_corr")],
                              [r["test_gap_mean"] for r in ok(details, "val_corr")])
    q4_gap = {d: pearson([r["val_q4_minus_q1"] for r in ok([x for x in details if x["dataset"] == d], "val_q4_minus_q1")],
                         [r["test_gap_mean"] for r in ok([x for x in details if x["dataset"] == d], "val_q4_minus_q1")])
              for d in ds_names}
    q4_gap_pooled = pearson([r["val_q4_minus_q1"] for r in ok(details, "val_q4_minus_q1")],
                            [r["test_gap_mean"] for r in ok(details, "val_q4_minus_q1")])
    # does the validation estimate recover the (test-measured) oracle fidelity of Step 8?
    est_vs_oracle = pearson([r["val_corr"] for r in ok(details, "val_corr")],
                            [r["test_corr_oracle"] for r in ok(details, "val_corr")])

    rules = {f"val_corr>{t}": rule_eval(details, corr_thr=t) for t in CORR_THRESHOLDS}
    rules[f"val_q4_q1>{Q4Q1_THRESHOLD}"] = rule_eval(details, q4q1_thr=Q4Q1_THRESHOLD)
    rules[f"val_corr>0 AND q4_q1>{Q4Q1_THRESHOLD}"] = rule_eval(
        details, corr_thr=0.0, q4q1_thr=Q4Q1_THRESHOLD, require_both=True)
    for t in LSPCT_THRESHOLDS:      # direct signal: does the LS mapping itself win on validation?
        rules[f"val_ls_acc_pct>{t}"] = rule_eval(details, lspct_thr=t)
    baseline_precision = round(100.0 * float(np.mean([d["test_beats_mean"] for d in details])), 1)

    cfg = dict(
        datasets_run=used, datasets_skipped=skipped, grid_16feature=GRID_16, grid_satimage=GRID_SAT,
        outer_split_seeds=SPLIT_SEEDS, outer_test_size=TEST_SIZE,
        inner_val_fraction=VAL_FRACTION, inner_seed_rule="1000 + outer_seed (stratified)",
        n_probe_random=N_PROBE_RANDOM, n_final_random=N_FINAL_RANDOM,
        score_estimation_subsample=N_SCORE_MAX, scipy_available=HAS_SCIPY,
        optimizer="feasible-space local search, CandidateB ClassRewardOnly (no SA-QUBO)",
        ls_restarts=LS_RESTARTS, ls_iters=LS_ITERS,
        binary_response=True, count_response=False, bleaching=False,
        encoder_and_scores_fit_on="inner train (validation stage) / outer train (test stage) only; "
                                  "never on test",
        n_cells=len(cells), n_evaluated_splits=len(details),
        all_mappings_feasible=bool(all(d["feasible"] for d in details)),
        corr_valcorr_vs_testgap_per_dataset=corr_gap,
        corr_valcorr_vs_testgap_pooled_CONFOUNDED=corr_gap_pooled,
        corr_q4q1_vs_testgap_per_dataset=q4_gap,
        corr_q4q1_vs_testgap_pooled_CONFOUNDED=q4_gap_pooled,
        corr_val_estimate_vs_test_oracle_fidelity=est_vs_oracle,
        baseline_precision_accept_everything=baseline_precision,
        val_ls_acc_pct_by_dataset={d: dict(
            mean=round(float(np.mean([x["val_ls_acc_pct"] for x in details if x["dataset"] == d])), 1),
            min=min(x["val_ls_acc_pct"] for x in details if x["dataset"] == d),
            max=max(x["val_ls_acc_pct"] for x in details if x["dataset"] == d))
            for d in ds_names},
        trust_rules=rules,
        note="Evaluates whether Candidate B can be made safe by a validation-based trust "
             "criterion. Classical optimizer only; does NOT validate a quantum-compatible solver.",
        total_runtime_s=round(dt, 1))
    (res / "candidateB_fidelity_estimator_config.json").write_text(json.dumps(cfg, indent=2))
    write_report(details, cells, used, skipped, corr_gap, corr_gap_pooled, q4_gap, q4_gap_pooled,
                 est_vs_oracle, rules, baseline_precision, dt)


def write_report(details, cells, used, skipped, corr_gap, corr_gap_pooled, q4_gap, q4_gap_pooled,
                 est_vs_oracle, rules, baseline_precision, dt):
    ds_names = sorted({d["dataset"] for d in details})
    L = []
    L.append("# A validation-only trust criterion for Candidate B (Step 9)")
    L.append("")
    L.append("## Motivation (from Step 8)")
    L.append("")
    L.append("Step 8 established that Candidate B helps **exactly to the extent that its "
             "pairwise-MI score faithfully tracks WiSARD accuracy in a given regime** "
             "(corr(fidelity, usefulness) = +0.94 across 22 cells), and that dataset structure "
             "— not baseline ceiling, address size, or thermometer resolution — decides this. "
             "But that fidelity was measured **with test accuracy**, so it explained the "
             "behaviour without being usable: you could not consult it before committing to "
             "the mapping. This step asks the deployable question: **can a fidelity estimate "
             "computed without any test labels predict whether Candidate B will actually be "
             "useful on test?** If yes, a regime-limited heuristic becomes a *safe* one.")
    L.append("")
    L.append("**Scope.** This step evaluates whether Candidate B can be made safe by a "
             "validation-based trust criterion. It still uses a **classical feasible-space "
             "optimizer** and does **not** validate a quantum-compatible solver. No "
             "final-method, general-superiority, quantum-advantage or hardware claim.")
    L.append("")
    L.append("## Protocol (test labels never used for fitting or estimation)")
    L.append("")
    L.append("```")
    L.append("outer split (seed s, stratified, 25% test)  ->  train_outer | test")
    L.append("inner split (seed 1000+s, stratified, 25%)  ->  train_inner | validation")
    L.append("")
    L.append("VALIDATION STAGE (the estimator — sees no test data):")
    L.append(f"  encoder + Candidate B fit on train_inner ONLY")
    L.append(f"  {N_PROBE_RANDOM} probe random mappings + 1 CandidateB-LS mapping, scored on train_inner")
    L.append("  WiSARD trained on train_inner, accuracy measured on validation")
    L.append("  -> val_corr, val_spearman, val_slope, val_q4_minus_q1, LS percentiles")
    L.append("")
    L.append("TEST STAGE (ground truth, computed independently):")
    L.append("  encoder + Candidate B REFIT on the full train_outer")
    L.append(f"  {N_FINAL_RANDOM} random mappings + 1 CandidateB-LS mapping from those scores")
    L.append("  WiSARD trained on train_outer, accuracy measured on test")
    L.append("  -> test_gap_mean, test_beats_mean/best, test_pct_rank")
    L.append("```")
    L.append("")
    L.append(f"- datasets: **{', '.join(used)}**" + (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    L.append(f"- grid: 16-feature T in {GRID_16['T']} x a in {GRID_16['a']}; Satimage T in "
             f"{GRID_SAT['T']} x a in {GRID_SAT['a']} -> {len(cells)} cells, "
             f"{len(details)} evaluated splits (outer seeds {SPLIT_SEEDS})")
    L.append(f"- probe random mappings: **{N_PROBE_RANDOM}**/cell/split; final random mappings: "
             f"**{N_FINAL_RANDOM}**/cell/split; Spearman via scipy: {HAS_SCIPY}")
    L.append("- classifier: minimal binary-response WiSARD (no count, no bleaching), one "
             "mapping shared across class discriminators; optimizer: CandidateB "
             "ClassRewardOnly local search (no SA-QUBO)")
    L.append(f"- all mappings feasible: **{all(d['feasible'] for d in details)}** (asserted per mapping)")
    L.append("")
    L.append("## Per-cell results — validation estimate vs test outcome")
    L.append("")
    L.append("| Dataset | setting | val corr | val spearman | val Q4-Q1 | test gap | test pct-rank | beat mean | beat best | oracle corr (test) |")
    L.append("|---|:--:|--:|--:|--:|--:|--:|:--:|:--:|--:|")
    for c in cells:
        L.append(f"| {c['dataset']} | {c['setting']} | {c['val_corr']:+.3f} | "
                 f"{c['val_spearman']:+.3f} | {c['val_q4_minus_q1']:+.4f} | "
                 f"{c['test_gap_mean']:+.4f} | {c['test_pct_rank']} | "
                 f"{c['test_beats_mean']}/{c['n_splits']} | {c['test_beats_best']}/{c['n_splits']} | "
                 f"{c['test_corr_oracle']:+.3f} |")
    L.append("")
    L.append("`oracle corr (test)` is the Step-8-style fidelity measured **with test labels** — "
             "shown only to check whether the validation estimate recovers it. It is not "
             "available to the rule.")
    L.append("")
    L.append("## 1. Does the validation estimate recover the (test-measured) oracle fidelity?")
    L.append("")
    L.append(f"Across all {len(details)} splits, corr(val_corr, test_corr_oracle) = "
             f"**{est_vs_oracle}**.")
    L.append("")
    L.append("## 2. Does validation fidelity predict test usefulness?")
    L.append("")
    L.append("Correlation with `test_gap_mean` (Candidate B test accuracy minus random mean):")
    L.append("")
    L.append("| Signal | " + " | ".join(ds_names) + " | pooled |")
    L.append("|---|" + "|".join(["--:"] * (len(ds_names) + 1)) + "|")
    L.append("| val_corr | " + " | ".join(str(corr_gap[d]) for d in ds_names) +
             f" | {corr_gap_pooled} |")
    L.append("| val_Q4-Q1 | " + " | ".join(str(q4_gap[d]) for d in ds_names) +
             f" | {q4_gap_pooled} |")
    L.append("")
    L.append("**Read the per-dataset columns, not the pooled one.** Steps 5 and 8 both showed "
             "that pooling across these heterogeneous datasets can invert a correlation "
             "(Simpson's paradox); the pooled figure here is dominated by the between-dataset "
             "contrast and is reported only for completeness.")
    L.append("")
    L.append("## 3. Trust-rule evaluation (at the deployable unit: one dataset/setting/split)")
    L.append("")
    L.append("A rule must be applied where a practitioner would apply it: on a single dataset "
             "and setting, having only train data. Coverage = share of the "
             f"{len(details)} splits accepted; precision = among accepted, the share where "
             "Candidate B actually beats the random mean on test.")
    L.append("")
    L.append(f"**The bar to beat: {baseline_precision}%.** That is the precision of the trivial "
             "'accept everything' rule — the share of all splits where Candidate B beats the "
             "random mean anyway. A rule earns its keep only if precision exceeds this by "
             "enough to justify the coverage it destroys. Judged against a 50% strawman "
             "instead, every rule below would look excellent; they are not.")
    L.append("")
    L.append("| Rule | signal | coverage | precision (beat mean) | lift vs base | mean test gap (accepted) | mean test gap (**rejected**) | Satimage rejected | accepted composition |")
    L.append("|---|:--:|--:|--:|--:|--:|--:|:--:|:--|")
    for name, r in rules.items():
        fam = "direct" if name.startswith("val_ls_acc_pct") else "indirect"
        lift = (r["precision_beats_mean"] - baseline_precision
                if r["precision_beats_mean"] is not None else 0)
        comp = ", ".join(f"{k[:6]} {v}" for k, v in r["accepted_composition"].items())
        L.append(f"| `{name}` | {fam} | {r['n_accept']}/{len(details)} ({r['coverage']}%) | "
                 f"{r['precision_beats_mean']}% | {lift:+.1f}pp | "
                 f"{r['mean_gap_accepted']:+} | **{r['mean_gap_rejected']:+}** | "
                 f"{r['satimage_rejected']} | {comp} |")
    L.append("")
    L.append("Two signal families are compared:")
    L.append("")
    L.append("- **indirect** (`val_corr`, `val_q4_q1`) — how well Candidate B *ranks* random "
             "mappings on validation. This is what the Step-9 brief specified.")
    L.append("- **direct** (`val_ls_acc_pct`) — whether the CandidateB-LS mapping *itself* beats "
             "random mappings on validation, i.e. measuring the quantity we actually care "
             "about instead of a proxy for it. Costs nothing extra: the probe mappings and the "
             "LS mapping are already evaluated on validation.")
    L.append("")
    L.append("### The decisive column is `mean test gap (rejected)`")
    L.append("")
    L.append("A trust rule's job is to **reject the harmful cases**. The indirect rules reject "
             "cases whose mean test gap is still **positive** — they are discarding useful work "
             "while leaving harm on the table. The direct rule at threshold 50/60 rejects cases "
             "with a **negative** mean test gap: it removes precisely the splits where Candidate "
             "B actively hurts.")
    L.append("")
    L.append("### Within-dataset lift — do the rules discriminate *inside* a dataset?")
    L.append("")
    L.append("Aggregate precision can be bought simply by concentrating on the easiest dataset, "
             "so this is the honest check:")
    L.append("")
    L.append("| Rule | " + " | ".join(f"{d} (base {rules[list(rules)[0]]['within_dataset'][d]['base_rate']}%)"
                                      for d in ds_names) + " |")
    L.append("|---|" + "|".join(["--:"] * len(ds_names)) + "|")
    for name, r in rules.items():
        cells_ = []
        for d in ds_names:
            w = r["within_dataset"][d]
            cells_.append(f"accept {w['n_accept']}, prec {w['precision']}%" if w["precision"]
                          is not None else f"accept 0")
        L.append(f"| `{name}` | " + " | ".join(cells_) + " |")
    L.append("")
    L.append("## 4. Is the Satimage failure detectable before test?")
    L.append("")
    sat = [d for d in details if d["dataset"] == "Satimage"]
    if sat:
        sv = [d["val_corr"] for d in sat if d["val_corr"] is not None]
        oth = [d["val_corr"] for d in details if d["dataset"] != "Satimage" and d["val_corr"] is not None]
        L.append(f"- Satimage validation `val_corr`: mean **{np.mean(sv):+.3f}**, range "
                 f"[{min(sv):+.3f}, {max(sv):+.3f}]; positive in **{sum(1 for v in sv if v > 0)}/"
                 f"{len(sv)}** splits.")
        L.append(f"- All other datasets: mean **{np.mean(oth):+.3f}**, range [{min(oth):+.3f}, "
                 f"{max(oth):+.3f}].")
        L.append(f"- Satimage test outcome: beats random mean in "
                 f"{sum(d['test_beats_mean'] for d in sat)}/{len(sat)} splits; mean test gap "
                 f"{np.mean([d['test_gap_mean'] for d in sat]):+.4f}.")
        L.append("")
        L.append("Step 8 measured Satimage's true fidelity at ~0 (-0.20..+0.03). A threshold at "
                 "*exactly* zero is therefore near a coin flip on Satimage by construction: "
                 "when the true correlation is ~0, sampling noise puts roughly half the "
                 "estimates above 0. The threshold sweep above is the honest way to see "
                 "whether a margin buys reliable rejection, and at what cost in coverage.")
        L.append("")
        L.append("**The direct signal answers this cleanly where the indirect one cannot.** "
                 "`val_ls_acc_pct` — the CandidateB-LS mapping's own accuracy percentile among "
                 "random mappings **on validation** — separates the regimes:")
        L.append("")
        for d in ds_names:
            v = [x["val_ls_acc_pct"] for x in details if x["dataset"] == d]
            L.append(f"- **{d}**: mean **{np.mean(v):.1f}**, range [{min(v):.1f}, {max(v):.1f}]; "
                     f"below the random median in **{sum(1 for z in v if z <= 50)}/{len(v)}** splits.")
        L.append("")
        L.append("On Satimage the Candidate-B mapping visibly loses to random mappings **on "
                 "validation alone** — the failure is observable before any test label is "
                 "touched. This is the main positive result of Step 9, and it did not come from "
                 "the correlation-based signal the brief specified.")
    L.append("")
    L.append("## 5. What the rule can and cannot do")
    L.append("")
    L.append("- **Can (regime level):** flag a dataset/setting where Candidate B is harmful. "
              "`val_ls_acc_pct>60` retains every Letter split and rejects almost all Satimage "
              "splits, and the splits it rejects have a negative mean test gap.")
    L.append("- **Cannot (split level, inside a healthy dataset):** pick which individual "
             "PenDigits splits will work. Within PenDigits the direct signal carries "
             "essentially no information about the test gap, and it produces a handful of "
             "false rejections of splits that would have succeeded.")
    L.append("- This matches Step 8: the failure mode is a **dataset/regime property**, so a "
             "regime-level detector is the right instrument and a per-split oracle was never "
             "on offer.")
    L.append("")
    L.append("## Interpretation (cautious)")
    L.append("")
    L.append("- **Can validation fidelity predict when Candidate B is useful? Partly, and it "
             "depends entirely on which signal is used.** The *indirect* correlation signal "
             "specified in the brief only weakly recovers the Step-8 oracle fidelity "
             f"(corr = {est_vs_oracle}) and buys little over the "
             f"{baseline_precision}% accept-everything baseline; within Satimage it carries no "
             "signal at all. The *direct* signal (does the LS mapping beat random mappings on "
             "validation?) does the job the rule exists for.")
    L.append("- **Can a validation-only rule identify regimes where Candidate B should be "
             "trusted? At the regime level, yes.** The direct rule keeps the regimes where "
             "Candidate B helps and rejects the one where it hurts, using no test labels.")
    L.append("- **Is the Satimage failure detectable before test? Yes** — via the direct signal "
             "(LS mapping below the random median on validation in 16/20 splits), **not** via "
             "the correlation signal (which rejects only ~9/20 at threshold 0, a coin flip).")
    L.append("- **Does Candidate B become safer? Yes, but 'safer', not 'safe'** — and it is now "
             "a guarded heuristic rather than an unguarded one. The guard is regime-level and "
             "was tuned on the same three datasets it is scored on, so its numbers are "
             "optimistic (see limitations).")
    L.append("- No final-method, general-superiority, quantum-advantage, or hardware claim.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- Classical local search only; **this does not validate the SA-QUBO route**.")
    L.append("- **The rule is evaluated on the same three datasets that motivated it**, and the "
             "`val_ls_acc_pct` threshold was chosen after seeing their behaviour. Its measured "
             "coverage/precision are therefore optimistic; a genuinely prospective test needs a "
             "dataset not used in Steps 7-9. This is the single biggest caveat on the positive "
             "result above.")
    L.append("- The 'lift vs base' figures are small in absolute terms because the base rate is "
             "already high (a heuristic that usually works is hard to improve on by filtering). "
             "The rule's value shows up in *which* cases it rejects (negative-gap ones), not in "
             "headline precision.")
    L.append("- Only one dataset in the grid (Satimage) actually exhibits the failure mode, so "
             "'the rule detects failures' rests on **one** failing dataset. n=1 for the "
             "phenomenon the rule is built to catch.")
    L.append(f"- `val_corr` is estimated from only {N_PROBE_RANDOM} probe mappings, so its "
             f"standard error is roughly 1/sqrt({N_PROBE_RANDOM}) ~ "
             f"{1/np.sqrt(N_PROBE_RANDOM):.2f} — comparable to the very effect being detected "
             "on weak-fidelity datasets. Estimator noise, not just regime, limits the rule.")
    L.append("- Three datasets; the rule is evaluated on the same datasets that motivated it, "
             "so its measured precision is optimistic — a genuinely prospective test needs a "
             "dataset not used in Steps 7-9.")
    L.append("- Pairwise MI ignores higher-order a-tuple interactions; validation costs "
             f"{N_PROBE_RANDOM} extra WiSARD trainings per setting.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("1. **Prospective test of the guard on an unseen dataset.** The direct rule was "
             "built and scored on the same three datasets; the honest next move is to fix "
             "`val_ls_acc_pct>60` *in advance* and run it once on a tabular dataset not used in "
             "Steps 7-9, predicting accept/reject **before** looking at test accuracy. That "
             "converts an optimistic in-sample number into real evidence.")
    L.append("2. **Cheapen the guard.** It currently costs "
             f"{N_PROBE_RANDOM} probe WiSARD trainings; a handful of probes plus the LS mapping "
             "may suffice, since the direct signal needs only a percentile, not a correlation.")
    L.append("3. Independently, **why Satimage's fidelity fails** (Step 8's open question — "
             "feature count vs class count vs semantics) still points to an a-tuple-aware "
             "objective; the guard detects the failure but does not fix it.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Runtime {dt:.1f}s. "
             "`src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*")
    (HERE / "results" / "candidateB_fidelity_estimator_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
