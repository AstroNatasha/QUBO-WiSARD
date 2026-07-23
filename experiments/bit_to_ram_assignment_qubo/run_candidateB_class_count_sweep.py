#!/usr/bin/env python3
r"""
Step 18: does the CandidateB class-aware advantage SCALE with the number of classes?

Motivation (Step 16). Under the decided protocol (`count_log` primary; Steps 14-15) CandidateB
gives a small but consistent gain overall (+0.0133, 9/10 cells, 43/50 splits). But its advantage
over the class-blind RedundancyOnly control was CONCENTRATED: the per-cell margin exceeded +0.005
in only 4/10 cells, driven almost entirely by **Letter Recognition (26 classes)** (+0.040 vs the
control's -0.004). Step 16's second recommended option was to test whether that advantage scales
with class count — either giving the class-aware objective a real domain, or bounding it further.

Scientific question. Does CandidateB's advantage over Random and over RedundancyOnly increase as
the number of classes increases?

Design. Letter Recognition ONLY. Controlled class-subset tasks are built by taking the
**alphabetically first K classes** (K in {5, 10, 15, 20, 26}). Letter's classes are near-balanced
(per-class counts 734-813, ratio ~0.90), so the alphabetically-first-K subset is itself balanced
and needs no rebalancing — a clean deterministic choice. Everything else is held fixed to the
Step-16 protocol so only K varies.

Inference. `count_log` is the PRIMARY inference rule (all headline numbers). `binary_argmax` is
computed too but is REFERENCE ONLY (the simplified binary model of Steps 3-12); it is cheap
because `all_rules` (imported verbatim from Step 13) derives every rule from one count tensor.

**This step tests a CLASSICAL hypothesis about *when* the CandidateB assignment objective is
useful. It does NOT validate the SA-QUBO solver or a quantum implementation.** No general-WiSARD-
superiority, large-gain, quantum-advantage, hardware-feasibility, or final-method claim.

Per (class-count K, setting, split):
  1. filter Letter to the first K classes and relabel to 0..K-1;
  2. stratified train/test split (test=0.25);
  3. fit the uniform thermometer encoder on TRAIN only;
  4. fit CandidateB (label-separation pair MI) and the redundancy matrix on TRAIN only;
  5. generate mappings: N_RANDOM random feasible, CandidateB-LS, RedundancyOnly-LS;
  6. build count memory on TRAIN only (inside `all_rules`);
  7. evaluate with `count_log` on TEST (binary_argmax reference-only).

Settings: T=5,a=10 (PRIMARY) and T=10,a=10. Splits: seeds [0,1,2,3,4].

Outputs (results/):
  candidateB_class_count_sweep_{report.md,summary.csv,details.csv,config.json}
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from class_aware_scores import label_separation_pair_score
from real_redundancy import bit_redundancy_matrix, fit_uniform_thermometer, apply_thermometer
from solve_assignment import random_feasible_assignment, solve_local_search
from wisard_assignment_eval import assign_to_mapping
from run_candidateB_failure_diagnostics import load, select_bits, pearson, spearman
from run_inference_rule_diagnostics import all_rules

try:
    from scipy.stats import binomtest
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

# ---------------------------------------------------------------------------- config
DATASET_NAME = "LetterRecognition"
DATASET_OML = "letter"
CLASS_COUNTS = [5, 10, 15, 20, 26]           # alphabetically first K of Letter's 26 classes
SETTINGS = [(5, 10), (10, 10)]               # (T, a); first is PRIMARY per the brief
PRIMARY_SETTING = (5, 10)
SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE = 0.25
N_RANDOM = 100
N_SCORE_MAX = 4000                            # train subsample cap for scores (as Steps 7-16)
LS_RESTARTS, LS_ITERS = 12, 3000              # identical to Steps 7-16

PRIMARY = "count_log"
REFERENCE = "binary_argmax"
REPORT_RULES = [PRIMARY, REFERENCE]
RULE_ROLE = {PRIMARY: "PRIMARY (practical protocol, Steps 14-16)",
             REFERENCE: "REFERENCE ONLY (simplified binary model of Steps 3-12)"}

STRATEGIES = ["CandidateB_LS", "RedundancyOnly_LS"]


# ---------------------------------------------------------------------------- data
def class_subset(X, y, K):
    """First K classes (encoded 0..25 == alphabetical A..Z), relabelled to 0..K-1."""
    keep = y < K
    Xk, yk = X[keep], y[keep]
    yk = LabelEncoder().fit_transform(yk)                # already 0..K-1, kept explicit
    return Xk, yk


def class_balance(y, K):
    c = np.bincount(y, minlength=K).astype(float)
    return dict(min_count=int(c.min()), max_count=int(c.max()),
                balance_ratio=round(float(c.min() / c.max()), 4),
                majority_fraction=round(float(c.max() / c.sum()), 5))


# ---------------------------------------------------------------------------- one cell
def run_cell(X, y, K, T, a, sseed, details):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                          random_state=sseed, stratify=y)
    n_classes = int(len(np.unique(y)))
    assert n_classes == K

    # train-only encoder + scores
    params = fit_uniform_thermometer(Xtr, T)
    Xtr_b = apply_thermometer(params, Xtr)
    Xte_b = apply_thermometer(params, Xte)
    if len(Xtr_b) > N_SCORE_MAX:
        i = np.random.default_rng(sseed).permutation(len(Xtr_b))[:N_SCORE_MAX]
        Xs, ys = Xtr_b[i], ytr[i]
    else:
        Xs, ys = Xtr_b, ytr
    C_full, _ = bit_redundancy_matrix(Xs)               # train-only redundancy
    S_full = label_separation_pair_score(Xs, ys)        # train-only CandidateB (class-aware)

    R = Xtr_b.shape[1] // a
    if R < 2:
        return
    sel, bhow = select_bits(Xtr_b, R * a)               # here d_eff is divisible -> "all"
    Xtr_s, Xte_s = Xtr_b[:, sel], Xte_b[:, sel]
    S, C = S_full[np.ix_(sel, sel)], C_full[np.ix_(sel, sel)]
    d_used = R * a

    def evaluate(m):
        return all_rules(assign_to_mapping(m, R, a), Xtr_s, ytr, Xte_s, yte, n_classes, a, R)

    # majority baseline on TEST (predict the most frequent TRAIN class)
    maj_class = int(np.bincount(ytr, minlength=n_classes).argmax())
    majority_baseline = float(np.mean(yte == maj_class))

    rand, feas = [], True
    for s in range(N_RANDOM):
        m = random_feasible_assignment(d_used, R, a, np.random.default_rng(5000 + s))
        cnt = np.bincount(m, minlength=R)
        feas = feas and bool(cnt.min() == a and cnt.max() == a and len(m) == d_used)
        rand.append(evaluate(m))

    # CandidateB ClassRewardOnly (maximise S) and the class-blind RedundancyOnly control (min C)
    strat_maps = {}
    ls_b, _ = solve_local_search(-1.0 * S, d_used, R, a, np.random.default_rng(sseed + 1),
                                 restarts=LS_RESTARTS, iters=LS_ITERS)
    strat_maps["CandidateB_LS"] = ls_b
    ls_r, _ = solve_local_search(C, d_used, R, a, np.random.default_rng(sseed + 1),
                                 restarts=LS_RESTARTS, iters=LS_ITERS)
    strat_maps["RedundancyOnly_LS"] = ls_r
    evals = {}
    for name, m in strat_maps.items():
        cnt = np.bincount(m, minlength=R)
        feas = feas and bool(cnt.min() == a and cnt.max() == a and len(m) == d_used)
        evals[name] = evaluate(m)

    bal = class_balance(y, K)
    for rule in REPORT_RULES:
        ra = np.array([r[rule]["accuracy"] for r in rand])
        base = dict(dataset=DATASET_NAME, K=K, setting=f"T{T}_a{a}", T=T, a=a, split=sseed,
                    R=R, d_eff_used=d_used, n_classes=n_classes,
                    n_train=int(len(ytr)), n_test=int(len(yte)),
                    balance_ratio=bal["balance_ratio"], majority_baseline=round(majority_baseline, 5),
                    class_subset="alphabetically_first_K", bit_selection=bhow, feasible=feas,
                    n_random=N_RANDOM, rule=rule, rule_role=RULE_ROLE[rule],
                    rand_mean=round(float(ra.mean()), 5), rand_std=round(float(ra.std()), 5),
                    rand_best=round(float(ra.max()), 5), rand_worst=round(float(ra.min()), 5))
        for p in (10, 25, 50, 75, 90):
            base[f"rand_p{p}"] = round(float(np.percentile(ra, p)), 5)
        for name in STRATEGIES:
            acc = evals[name][rule]["accuracy"]
            base[f"{name}_acc"] = round(float(acc), 5)
            base[f"{name}_gap_mean"] = round(float(acc - ra.mean()), 5)
            base[f"{name}_gap_best"] = round(float(acc - ra.max()), 5)
            base[f"{name}_pct"] = round(100.0 * float(np.mean(ra < acc)), 1)
            base[f"{name}_beats_mean"] = bool(acc > ra.mean())
            base[f"{name}_beats_best"] = bool(acc > ra.max())
            base[f"{name}_z"] = (round(float((acc - ra.mean()) / ra.std()), 4)
                                 if ra.std() > 0 else None)
        # head-to-head class-aware minus class-blind (paired within split)
        base["candB_minus_redundancy"] = round(
            float(evals["CandidateB_LS"][rule]["accuracy"]
                  - evals["RedundancyOnly_LS"][rule]["accuracy"]), 5)
        base["candB_wins_h2h"] = bool(base["candB_minus_redundancy"] > 0)
        base["tie_frac"] = round(float(evals["CandidateB_LS"][rule]["frac_top_tie"]), 5)
        details.append(base)


# ---------------------------------------------------------------------------- aggregation
def cells_of(details):
    """One row per (K, setting, rule), aggregated over splits."""
    g = {}
    for d in details:
        g.setdefault((d["K"], d["setting"], d["rule"]), []).append(d)
    out = []
    for (K, st, rule), rows in g.items():
        m = lambda k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 5) \
            if [r for r in rows if r[k] is not None] else None
        c = dict(dataset=DATASET_NAME, K=K, n_classes=rows[0]["n_classes"], setting=st,
                 T=rows[0]["T"], a=rows[0]["a"], R=rows[0]["R"], rule=rule,
                 rule_role=rows[0]["rule_role"], n_splits=len(rows),
                 balance_ratio=rows[0]["balance_ratio"],
                 majority_baseline=m("majority_baseline"),
                 rand_mean=m("rand_mean"), rand_std=m("rand_std"), rand_best=m("rand_best"),
                 tie_frac=m("tie_frac"))
        for s in STRATEGIES:
            c[f"{s}_acc"] = m(f"{s}_acc")
            c[f"{s}_gap_mean"] = m(f"{s}_gap_mean")
            c[f"{s}_gap_best"] = m(f"{s}_gap_best")
            c[f"{s}_pct"] = m(f"{s}_pct")
            c[f"{s}_z"] = m(f"{s}_z")
            c[f"{s}_beats_mean"] = int(sum(r[f"{s}_beats_mean"] for r in rows))
            c[f"{s}_beats_best"] = int(sum(r[f"{s}_beats_best"] for r in rows))
        c["candB_minus_redundancy"] = m("candB_minus_redundancy")
        c["candB_wins_h2h"] = int(sum(r["candB_wins_h2h"] for r in rows))
        out.append(c)
    return sorted(out, key=lambda c: (REPORT_RULES.index(c["rule"]),
                                      SETTINGS.index((c["T"], c["a"])), c["K"]))


def trend_slope(xs, ys):
    """OLS slope of y on x, plus Pearson/Spearman. Returns None-safe dict."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 3 or xs.std() == 0:
        return dict(slope=None, pearson=None, spearman=None, n=int(len(xs)))
    slope = float(np.polyfit(xs, ys, 1)[0])
    return dict(slope=round(slope, 6), pearson=pearson(xs, ys), spearman=spearman(xs, ys),
                n=int(len(xs)))


def class_count_trend(details, rule, setting):
    """Comparison C: does the advantage grow with K? Uses split-level points (n = 5 K x 5 splits)."""
    T, a = setting
    rs = [d for d in details if d["rule"] == rule and d["T"] == T and d["a"] == a]
    if not rs:
        return None
    Ks = [d["K"] for d in rs]
    return dict(
        setting=f"T{T}_a{a}", rule=rule, n_points=len(rs), K_values=sorted(set(Ks)),
        gap_vs_random_mean_vs_K=trend_slope(Ks, [d["CandidateB_LS_gap_mean"] for d in rs]),
        gap_vs_random_best_vs_K=trend_slope(Ks, [d["CandidateB_LS_gap_best"] for d in rs]),
        pct_rank_vs_K=trend_slope(Ks, [d["CandidateB_LS_pct"] for d in rs]),
        candB_minus_redundancy_vs_K=trend_slope(Ks, [d["candB_minus_redundancy"] for d in rs]),
        redundancy_gap_vs_K=trend_slope(Ks, [d["RedundancyOnly_LS_gap_mean"] for d in rs]))


def difficulty_analysis(details, rule, setting):
    """Comparison D: is the gain explained by K, task difficulty, or random-baseline level?

    K, random_mean and majority_baseline are mutually confounded on Letter (more classes ->
    harder task -> lower baseline), so we report all three correlations side by side and refuse
    to attribute the effect to K alone when they move together.
    """
    T, a = setting
    rs = [d for d in details if d["rule"] == rule and d["T"] == T and d["a"] == a]
    if not rs:
        return None
    K = [d["K"] for d in rs]
    rmean = [d["rand_mean"] for d in rs]
    maj = [d["majority_baseline"] for d in rs]
    gain = [d["CandidateB_LS_gap_mean"] for d in rs]
    h2h = [d["candB_minus_redundancy"] for d in rs]
    return dict(
        setting=f"T{T}_a{a}", rule=rule, n_points=len(rs),
        # how confounded are the three candidate explanations?
        corr_K_vs_random_mean=pearson(K, rmean),
        corr_K_vs_majority=pearson(K, maj),
        corr_random_mean_vs_majority=pearson(rmean, maj),
        # CandidateB gain vs random, explained by which?
        gain_vs_K=pearson(K, gain),
        gain_vs_random_mean=pearson(rmean, gain),
        gain_vs_majority=pearson(maj, gain),
        # class-aware advantage over the class-blind control, explained by which?
        h2h_vs_K=pearson(K, h2h),
        h2h_vs_random_mean=pearson(rmean, h2h),
        h2h_vs_majority=pearson(maj, h2h))


def agg_strategy(details, rule, strategy, setting=None):
    rs = [d for d in details if d["rule"] == rule]
    if setting is not None:
        rs = [d for d in rs if (d["T"], d["a"]) == setting]
    if not rs:
        return None
    g = np.array([d[f"{strategy}_gap_mean"] for d in rs])
    wins = int(sum(d[f"{strategy}_beats_mean"] for d in rs))
    pv = float(binomtest(wins, len(rs), 0.5, alternative="greater").pvalue) if HAS_SCIPY else None
    return dict(n_splits=len(rs), mean_gap=round(float(g.mean()), 5),
                median_gap=round(float(np.median(g)), 5), std_gap=round(float(g.std()), 5),
                paired_effect_size_d=round(float(g.mean() / g.std()), 4) if g.std() > 0 else None,
                splits_beating_mean=wins,
                splits_beating_best=int(sum(d[f"{strategy}_beats_best"] for d in rs)),
                avg_pct_rank=round(float(np.mean([d[f"{strategy}_pct"] for d in rs])), 1),
                sign_test_p=pv)


def agg_h2h(details, rule, setting=None):
    rs = [d for d in details if d["rule"] == rule]
    if setting is not None:
        rs = [d for d in rs if (d["T"], d["a"]) == setting]
    if not rs:
        return None
    diff = np.array([d["candB_minus_redundancy"] for d in rs])
    wins = int((diff > 0).sum())
    pv = float(binomtest(wins, len(diff), 0.5, alternative="greater").pvalue) if HAS_SCIPY else None
    return dict(n_splits=len(diff), mean_diff=round(float(diff.mean()), 5),
                median_diff=round(float(np.median(diff)), 5),
                paired_effect_size_d=round(float(diff.mean() / diff.std()), 4) if diff.std() > 0 else None,
                splits_candb_better=wins, sign_test_p=pv)


# ---------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.perf_counter()
    X, y = load(DATASET_OML)
    n_all = int(len(np.unique(y)))
    assert n_all == 26, f"expected 26 Letter classes, got {n_all}"

    details = []
    for (T, a) in SETTINGS:
        for K in CLASS_COUNTS:
            Xk, yk = class_subset(X, y, K)
            for s in SPLIT_SEEDS:
                run_cell(Xk, yk, K, T, a, s, details)
            print(f"[T={T} a={a} K={K}] done", flush=True)

    dt = time.perf_counter() - t0
    write_outputs(details, dt)

    print(f"\nrows={len(details)} runtime={dt:.1f}s")
    for (T, a) in SETTINGS:
        tr = class_count_trend(details, PRIMARY, (T, a))
        print(f"  count_log T{T}_a{a}: gap-vs-random slope/K = "
              f"{tr['gap_vs_random_mean_vs_K']['slope']} (r={tr['gap_vs_random_mean_vs_K']['pearson']}); "
              f"candB-minus-control slope/K = {tr['candB_minus_redundancy_vs_K']['slope']} "
              f"(r={tr['candB_minus_redundancy_vs_K']['pearson']})")


def write_outputs(details, dt):
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    with (res / "candidateB_class_count_sweep_details.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(details[0].keys()))
        w.writeheader(); w.writerows(details)
    cells = cells_of(details)
    with (res / "candidateB_class_count_sweep_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0].keys()))
        w.writeheader(); w.writerows(cells)

    trends = {rule: {f"T{T}_a{a}": class_count_trend(details, rule, (T, a))
                     for (T, a) in SETTINGS} for rule in REPORT_RULES}
    diff = {rule: {f"T{T}_a{a}": difficulty_analysis(details, rule, (T, a))
                   for (T, a) in SETTINGS} for rule in REPORT_RULES}
    agg = {rule: {f"T{T}_a{a}": {s: agg_strategy(details, rule, s, (T, a)) for s in STRATEGIES}
                  for (T, a) in SETTINGS} for rule in REPORT_RULES}
    h2h = {rule: {f"T{T}_a{a}": agg_h2h(details, rule, (T, a)) for (T, a) in SETTINGS}
           for rule in REPORT_RULES}

    cfg = dict(
        step="18 — does the CandidateB class-aware advantage scale with the number of classes?",
        scientific_question="Does CandidateB's advantage over Random and RedundancyOnly increase "
                            "as the number of classes increases?",
        motivation="Step 16: under count_log CandidateB's margin over the class-blind control "
                   "exceeded +0.005 in only 4/10 cells, concentrated in Letter (26 classes). "
                   "This step tests whether that advantage scales with class count.",
        links={"step16": "run_candidateB_countlog_rebase.py + "
                         "results/candidateB_countlog_rebase_report.md"},
        dataset=DATASET_NAME, dataset_only=True,
        class_counts=CLASS_COUNTS,
        class_subset_rule="alphabetically first K classes (Letter classes are near-balanced, "
                          "per-class 734-813, so the first-K subset is itself balanced)",
        settings=[f"T{T}_a{a}" for (T, a) in SETTINGS], primary_setting=f"T{PRIMARY_SETTING[0]}_a{PRIMARY_SETTING[1]}",
        split_seeds=SPLIT_SEEDS, n_random=N_RANDOM, test_size=TEST_SIZE,
        primary_inference_rule=PRIMARY, reference_only_inference_rule=REFERENCE,
        rule_roles=RULE_ROLE,
        strategies=STRATEGIES,
        redundancy_only_note="RedundancyOnly_LS is the class-BLIND Step-2/3 objective, the "
                             "negative control: CandidateB's advantage over it isolates the "
                             "class-aware component.",
        optimizer="feasible-space local search (no SA-QUBO)",
        ls_restarts=LS_RESTARTS, ls_iters=LS_ITERS,
        train_only_fitting=True,
        fitted_on_train_only=["thermometer encoder", "Candidate B scores", "redundancy matrix",
                              "count memory"],
        test_labels_used_for="evaluation only",
        mnist_or_emnist_used=False, wisard_module_modified=False, scipy_available=HAS_SCIPY,
        all_mappings_feasible=bool(all(d["feasible"] for d in details)),
        n_rows=len(details), n_cells=len(cells),
        class_count_trend=trends, difficulty_analysis=diff,
        aggregates=agg, head_to_head_candb_vs_control=h2h,
        note="Tests a CLASSICAL hypothesis about WHEN the CandidateB assignment objective is "
             "useful. Does NOT validate the SA-QUBO solver or a quantum implementation. No "
             "general-superiority, large-gain, quantum-advantage, hardware, or final-method claim.",
        total_runtime_s=round(dt, 1))
    (res / "candidateB_class_count_sweep_config.json").write_text(json.dumps(cfg, indent=2))
    write_report(details, cells, trends, diff, agg, h2h, dt)


# ---------------------------------------------------------------------------- report
def _fmt(v, sign=True, nd=4):
    if v is None:
        return "n/a"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def write_report(details, cells, trends, diff, agg, h2h, dt):
    L = []
    L.append("# Does CandidateB's class-aware advantage scale with class count? (Step 18)")
    L.append("")
    L.append("## Question")
    L.append("")
    L.append("Step 16 found that under `count_log` CandidateB's advantage over the **class-blind** "
             "RedundancyOnly control was concentrated: the per-cell margin exceeded +0.005 in only "
             "**4/10 cells**, driven almost entirely by **Letter Recognition (26 classes)** "
             "(+0.040 vs the control's -0.004). This step asks the follow-up it recommended: "
             "**does CandidateB's advantage over Random and over RedundancyOnly increase as the "
             "number of classes increases?**")
    L.append("")
    L.append("See Step 16: `run_candidateB_countlog_rebase.py` / "
             "`results/candidateB_countlog_rebase_report.md`.")
    L.append("")
    L.append("**Scope.** This tests a **classical** hypothesis about *when* the CandidateB "
             "assignment objective is useful. It does **not** validate the SA-QUBO solver or a "
             "quantum implementation. No general-WiSARD-superiority, large-gain, quantum-advantage, "
             "hardware-feasibility, or final-method claim is made.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- **Letter Recognition only.** Controlled class-subset tasks: the "
             f"**alphabetically first K classes**, K in **{CLASS_COUNTS}**. Letter is "
             "near-balanced (per-class 734-813, ratio ~0.90), so the first-K subset is itself "
             "balanced — a clean deterministic choice, documented rather than tuned.")
    L.append(f"- inference: **`{PRIMARY}` PRIMARY**; `{REFERENCE}` computed but **reference only**.")
    L.append(f"- settings: **T5_a10 (primary)** and T10_a10; splits {SPLIT_SEEDS}; "
             f"**{N_RANDOM} random mappings** per split.")
    L.append("- strategies: **CandidateB_LS** (class-aware ClassRewardOnly) and "
             "**RedundancyOnly_LS** (class-blind negative control). Optimizer: feasible-space "
             "local search (no SA-QUBO).")
    L.append("- encoder, Candidate B scores, redundancy matrix and count memory all fit "
             "**train-only**; test labels used for evaluation only.")
    L.append(f"- all mappings feasible: **{all(d['feasible'] for d in details)}**.")
    L.append("")

    # ----- task table (difficulty / baseline)
    L.append("## Task profile per class count (`count_log`, T5_a10)")
    L.append("")
    L.append("| K classes | n train | n test | majority baseline | random mean acc | balance ratio |")
    L.append("|--:|--:|--:|--:|--:|--:|")
    prim = [c for c in cells if c["rule"] == PRIMARY and (c["T"], c["a"]) == PRIMARY_SETTING]
    dprim = [d for d in details if d["rule"] == PRIMARY and (d["T"], d["a"]) == PRIMARY_SETTING]
    for c in sorted(prim, key=lambda z: z["K"]):
        nt = int(np.mean([d["n_train"] for d in dprim if d["K"] == c["K"]]))
        ne = int(np.mean([d["n_test"] for d in dprim if d["K"] == c["K"]]))
        L.append(f"| {c['K']} | {nt} | {ne} | {c['majority_baseline']:.4f} | "
                 f"{c['rand_mean']:.4f} | {c['balance_ratio']:.2f} |")
    L.append("")
    L.append("More classes => lower majority baseline and lower random-mean accuracy: **class "
             "count and task difficulty are confounded on Letter** (they move together by "
             "construction). Comparison D below keeps this in view.")
    L.append("")

    # ----- A. CandidateB vs Random, per cell
    L.append("## A. CandidateB vs Random, per class count")
    L.append("")
    for (T, a) in SETTINGS:
        tag = " *(primary)*" if (T, a) == PRIMARY_SETTING else ""
        L.append(f"### `{PRIMARY}`, T{T}_a{a}{tag}")
        L.append("")
        L.append("| K | random mean | random best | CandidateB acc | gap vs mean | gap vs best "
                 "| pct-rank | beats mean | beats best |")
        L.append("|--:|--:|--:|--:|--:|--:|--:|:--:|:--:|")
        for c in sorted([c for c in cells if c["rule"] == PRIMARY and (c["T"], c["a"]) == (T, a)],
                        key=lambda z: z["K"]):
            L.append(f"| {c['K']} | {c['rand_mean']:.4f} | {c['rand_best']:.4f} | "
                     f"{c['CandidateB_LS_acc']:.4f} | **{c['CandidateB_LS_gap_mean']:+.4f}** | "
                     f"{c['CandidateB_LS_gap_best']:+.4f} | {c['CandidateB_LS_pct']} | "
                     f"{c['CandidateB_LS_beats_mean']}/{c['n_splits']} | "
                     f"{c['CandidateB_LS_beats_best']}/{c['n_splits']} |")
        L.append("")

    # ----- B. CandidateB vs RedundancyOnly, per cell
    L.append("## B. CandidateB vs RedundancyOnly (class-blind control), per class count")
    L.append("")
    L.append("Both objectives use the same optimizer/budget/mappings/splits; the difference "
             "isolates the **class-aware** component. Paired within each split.")
    L.append("")
    for (T, a) in SETTINGS:
        tag = " *(primary)*" if (T, a) == PRIMARY_SETTING else ""
        L.append(f"### `{PRIMARY}`, T{T}_a{a}{tag}")
        L.append("")
        L.append("| K | CandidateB acc | RedundancyOnly acc | CandidateB - control | control gap vs random | CandidateB wins |")
        L.append("|--:|--:|--:|--:|--:|:--:|")
        for c in sorted([c for c in cells if c["rule"] == PRIMARY and (c["T"], c["a"]) == (T, a)],
                        key=lambda z: z["K"]):
            L.append(f"| {c['K']} | {c['CandidateB_LS_acc']:.4f} | "
                     f"{c['RedundancyOnly_LS_acc']:.4f} | "
                     f"**{c['candB_minus_redundancy']:+.4f}** | "
                     f"{c['RedundancyOnly_LS_gap_mean']:+.4f} | "
                     f"{c['candB_wins_h2h']}/{c['n_splits']} |")
        L.append("")

    # ----- C. Class-count trend
    L.append("## C. Does the advantage grow with class count?")
    L.append("")
    L.append("Trend fits use **split-level points** (5 K-values x 5 splits = 25 points per "
             "setting), OLS slope with Pearson/Spearman correlation.")
    L.append("")
    for (T, a) in SETTINGS:
        tag = " *(primary)*" if (T, a) == PRIMARY_SETTING else ""
        tr = trends[PRIMARY][f"T{T}_a{a}"]
        L.append(f"### `{PRIMARY}`, T{T}_a{a}{tag}")
        L.append("")
        L.append("| quantity vs K | slope per +1 class | Pearson r | Spearman r |")
        L.append("|---|--:|--:|--:|")
        rows = [("CandidateB gap vs random mean", tr["gap_vs_random_mean_vs_K"]),
                ("CandidateB gap vs random best", tr["gap_vs_random_best_vs_K"]),
                ("CandidateB percentile-rank", tr["pct_rank_vs_K"]),
                ("CandidateB - RedundancyOnly (class-aware margin)", tr["candB_minus_redundancy_vs_K"]),
                ("RedundancyOnly gap vs random (control)", tr["redundancy_gap_vs_K"])]
        for label, s in rows:
            L.append(f"| {label} | {_fmt(s['slope'], nd=6)} | {_fmt(s['pearson'])} | "
                     f"{_fmt(s['spearman'])} |")
        L.append("")

    # ----- D. Difficulty analysis
    L.append("## D. Is the effect explained by class count, difficulty, or baseline level?")
    L.append("")
    L.append("K, random-mean accuracy and majority baseline are **mutually confounded** on Letter "
             "(more classes -> harder task -> lower baseline). We report all three correlations "
             "side by side and refuse to attribute the effect to K alone when they move together.")
    L.append("")
    for (T, a) in SETTINGS:
        tag = " *(primary)*" if (T, a) == PRIMARY_SETTING else ""
        da = diff[PRIMARY][f"T{T}_a{a}"]
        L.append(f"### `{PRIMARY}`, T{T}_a{a}{tag}")
        L.append("")
        L.append(f"- Confounding among explanations: corr(K, random_mean) = "
                 f"**{_fmt(da['corr_K_vs_random_mean'])}**, corr(K, majority) = "
                 f"**{_fmt(da['corr_K_vs_majority'])}**, corr(random_mean, majority) = "
                 f"**{_fmt(da['corr_random_mean_vs_majority'])}**.")
        L.append(f"- CandidateB gain vs random correlates with: K **{_fmt(da['gain_vs_K'])}**, "
                 f"random_mean **{_fmt(da['gain_vs_random_mean'])}**, majority "
                 f"**{_fmt(da['gain_vs_majority'])}**.")
        L.append(f"- Class-aware margin (CandidateB - control) correlates with: K "
                 f"**{_fmt(da['h2h_vs_K'])}**, random_mean **{_fmt(da['h2h_vs_random_mean'])}**, "
                 f"majority **{_fmt(da['h2h_vs_majority'])}**.")
        L.append("")

    _interpret(L, trends, diff, agg, h2h)

    L.append("## Reference only — `binary_argmax`")
    L.append("")
    L.append("Reported for completeness; **not** a basis for any claim (Steps 12-16: the binary "
             "rule inflates the effect via tie structure).")
    L.append("")
    br = agg[REFERENCE][f"T{PRIMARY_SETTING[0]}_a{PRIMARY_SETTING[1]}"]["CandidateB_LS"]
    pr = agg[PRIMARY][f"T{PRIMARY_SETTING[0]}_a{PRIMARY_SETTING[1]}"]["CandidateB_LS"]
    L.append(f"- T5_a10 CandidateB mean gap vs random: `count_log` **{pr['mean_gap']:+.4f}** vs "
             f"`binary_argmax` {br['mean_gap']:+.4f}. Mean CandidateB tie fraction under "
             f"`count_log`: "
             f"{np.mean([c['tie_frac'] for c in cells if c['rule']==PRIMARY]):.4f} "
             f"(vs {np.mean([c['tie_frac'] for c in cells if c['rule']==REFERENCE]):.4f} binary).")
    L.append("")

    L.append("## Limitations")
    L.append("")
    L.append("- **One dataset (Letter).** Class count is varied *within* Letter, so 'class count' "
             "and 'Letter's particular class structure' cannot be separated — a K=5 subset of "
             "Letter is not the same as a different 5-class dataset. This bounds the effect on "
             "Letter; it does not establish a law across datasets.")
    L.append("- **Class count and task difficulty are confounded** (Comparison D): they cannot be "
             "fully separated with these tasks, so any 'grows with K' reading is equally a 'grows "
             "as the task gets harder / baseline drops' reading.")
    L.append("- Effects are small; correlations use 25 split-level points per setting and no "
             "multiple-comparison correction is applied across settings/rules.")
    L.append("- The CandidateB-vs-random numbers reproduce the Step-13/16 machinery (`all_rules` "
             "imported verbatim); the genuinely new content is the **class-count sweep** and the "
             "**RedundancyOnly control across K**.")
    L.append("- Classical only; **does not validate the SA-QUBO route** or any quantum "
             "implementation. Count memory carries the Step-15 storage cost (~2x at a=10).")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Runtime {dt:.1f}s. "
             "`src/qubo_wizard/` untouched; Letter only; classical only; no quantum-advantage claim.*")
    (HERE / "results" / "candidateB_class_count_sweep_report.md").write_text("\n".join(L))


def _interpret(L, trends, diff, agg, h2h):
    st = f"T{PRIMARY_SETTING[0]}_a{PRIMARY_SETTING[1]}"
    tr = trends[PRIMARY][st]
    da = diff[PRIMARY][st]
    hg = tr["candB_minus_redundancy_vs_K"]        # class-aware margin trend
    gg = tr["gap_vs_random_mean_vs_K"]            # gap-vs-random trend
    H = h2h[PRIMARY][st]

    # decide the supported conclusion from the primary setting's evidence
    def positive(s):
        return s is not None and s["pearson"] is not None and s["pearson"] > 0.3 and \
            (s["slope"] or 0) > 0

    grows_vs_random = positive(gg)
    grows_margin = positive(hg)
    # is K a better explanation than difficulty/baseline? compare |corr| of h2h vs each
    hk = abs(da["h2h_vs_K"]) if da["h2h_vs_K"] is not None else 0
    hr = abs(da["h2h_vs_random_mean"]) if da["h2h_vs_random_mean"] is not None else 0
    hm = abs(da["h2h_vs_majority"]) if da["h2h_vs_majority"] is not None else 0

    L.append("## Interpretation (cautious)")
    L.append("")
    L.append(f"**Primary evidence is the `count_log`, {st} setting.**")
    L.append("")
    L.append(f"- CandidateB's **gap over random** vs K: slope {_fmt(gg['slope'], nd=6)} per added "
             f"class, Pearson r {_fmt(gg['pearson'])}.")
    L.append(f"- CandidateB's **class-aware margin over the control** (CandidateB - RedundancyOnly) "
             f"vs K: slope {_fmt(hg['slope'], nd=6)} per added class, Pearson r "
             f"{_fmt(hg['pearson'])}. Overall that margin is mean {_fmt(H['mean_diff'])} "
             f"(CandidateB better in {H['splits_candb_better']}/{H['n_splits']} splits"
             + (f", sign-test p={H['sign_test_p']:.2g}" if H['sign_test_p'] is not None else "")
             + ").")
    L.append("")

    if grows_margin and grows_vs_random:
        L.append("- **Supported conclusion: CandidateB's advantage increases with class count "
                 "on Letter.** Both its gap over random and, more tellingly, its margin over the "
                 "class-blind control rise with K. This gives the class-aware objective a real "
                 "domain — **richer multi-class settings** — consistent with the Step-16 "
                 "observation that its edge was concentrated in 26-class Letter.")
    elif grows_margin:
        L.append("- **Supported conclusion: the CLASS-AWARE margin (over the class-blind control) "
                 "increases with class count on Letter**, even though the raw gap-over-random "
                 "trend is weaker. The decision-relevant quantity — how much the *class* "
                 "information adds beyond any structured objective — grows with K.")
    elif grows_vs_random:
        L.append("- **Partly supported: CandidateB's gap over RANDOM grows with class count**, but "
                 "its margin over the class-blind control does not clearly grow — so part of the "
                 "K-trend is structural (local search away from random), not specifically "
                 "class-aware.")
    else:
        L.append("- **Not supported: CandidateB does not show a clear class-count trend on "
                 "Letter** under the primary setting. The Step-16 concentration in 26-class Letter "
                 "is not reproduced as a monotone scaling with K here.")
    L.append("")

    # difficulty vs class-count attribution
    if H["mean_diff"] is not None and H["mean_diff"] > 0:
        stronger = max([("class count K", hk), ("task difficulty (random mean)", hr),
                        ("baseline level (majority)", hm)], key=lambda t: t[1])
        L.append(f"- **Difficulty vs class count (Comparison D).** The class-aware margin "
                 f"correlates with K ({_fmt(da['h2h_vs_K'])}), with random-mean accuracy "
                 f"({_fmt(da['h2h_vs_random_mean'])}) and with the majority baseline "
                 f"({_fmt(da['h2h_vs_majority'])}). Because these three are strongly confounded on "
                 f"Letter (corr(K, random_mean) = {_fmt(da['corr_K_vs_random_mean'])}), the data "
                 f"**cannot cleanly separate** 'more classes' from 'harder task / lower baseline'. "
                 f"The nominally strongest single correlate is **{stronger[0]}**, but the margin "
                 f"is small and this is not decisive.")
        L.append("")
        L.append("  So the honest reading is bounded: on Letter, CandidateB's class-aware edge is "
                 "**larger where there are more classes AND the task is harder** — these are the "
                 "same axis here and cannot be told apart. Equally consistent with *'CandidateB is "
                 "most useful in richer multi-class settings'* and with *'CandidateB helps more "
                 "when the task is harder / the baseline is lower'*.")
    else:
        L.append("- **Difficulty vs class count (Comparison D).** With no reliable positive "
                 "class-aware margin to explain, the difficulty/baseline attribution is moot: "
                 "there is no clear effect whose cause needs adjudicating.")
    L.append("")
    L.append("- **What this does NOT show.** No general WiSARD superiority; no large accuracy "
             "improvement (gaps are ~0.01-0.05); no quantum advantage; no hardware feasibility; "
             "no final method. A single dataset cannot separate 'class count' from 'Letter's own "
             "structure'.")
    L.append("")
    L.append("- **Explicit scope.** This step tests a **classical hypothesis about when the "
             "CandidateB assignment objective is useful. It does not validate the SA-QUBO solver "
             "or a quantum implementation.**")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    if grows_margin or grows_vs_random:
        L.append("- The class-count signal on Letter is suggestive but **confounded with "
                 "difficulty and confined to one dataset**. The clean follow-up is a "
                 "**cross-dataset** test that varies class count *across* genuinely different "
                 "datasets (e.g. holding difficulty roughly fixed), to separate 'many classes' "
                 "from 'Letter's structure' and from 'hard task'. That is the only way to turn "
                 "this bounded observation into a claim about class count as such.")
    else:
        L.append("- With no clean class-count trend on Letter, the evidence points back to "
                 "Step-16 Option 1: **write up the bounded result** (small, consistent, "
                 "class-driven-where-structure-is-rich gain; inference rule matters ~5x more) "
                 "rather than investing further in scaling the objective.")
    L.append("- Either way: **do not** scale up the QUBO/QC pipeline on this evidence (Step 6: SA "
             "is not competitive with local search on this objective; Step 11: an a-tuple-aware "
             "objective is unmotivated).")
    L.append("")


if __name__ == "__main__":
    main()
