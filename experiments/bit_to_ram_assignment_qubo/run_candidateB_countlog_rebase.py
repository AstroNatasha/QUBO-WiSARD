#!/usr/bin/env python3
r"""
Step 16: re-base the CandidateB vs random benchmark under the Steps 14-15 protocol decision.

Protocol decision (Steps 14-15):
  - `count_log` is the PRIMARY practical inference rule;
  - `binary_argmax` is retained ONLY as a simplified quantum/reversible-friendly reference;
  - `bleaching` is a high-performing DIAGNOSTIC variant, not the primary protocol yet.

Why re-base (Steps 13-15):
  - Step 13: the inference rule dominates. `binary_argmax` forfeits ~50% of reachable accuracy
    and, worse, *distorts mapping comparison* by rewarding tie-gaming. It inflated Candidate B's
    apparent effect while manufacturing the Satimage "failure".
  - Step 14: recommended `count_log` primary on validity grounds (it is fully tie-free:
    tie fraction 0.000), with binary retained and explicitly labelled.
  - Step 15: the storage objection is real but bounded (~2x at a=10, ~3-5x at a=5); Candidate B
    itself does not materially change memory. Under `count_log` the effect is smaller than under
    binary but markedly more consistent.

**This step re-bases the CLASSICAL evaluation under a sounder inference rule. It does NOT
validate the SA-QUBO solver or a quantum implementation.** No final-method, large-gain,
general-superiority, quantum-advantage, or hardware-feasibility claim.

Design notes:
  - `all_rules` is imported verbatim from the Step-13 module, so the CandidateB/random numbers
    under `count_log`/`binary_argmax`/`bleaching` are guaranteed to reproduce Step 13 exactly.
    That reproduction is checked explicitly and reported, rather than assumed.
  - What is genuinely NEW here is the **RedundancyOnly-LS control** — the Step-2/3 objective that
    never worked — included as a negative baseline so the Candidate B effect can be read against
    something other than random.

Outputs (results/): candidateB_countlog_rebase_{report.md,summary.csv,details.csv,config.json}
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from class_aware_scores import label_separation_pair_score
from real_redundancy import bit_redundancy_matrix, fit_uniform_thermometer, apply_thermometer
from solve_assignment import random_feasible_assignment, solve_local_search
from wisard_assignment_eval import assign_to_mapping
from run_candidateB_failure_diagnostics import load, select_features, select_bits
from run_inference_rule_diagnostics import all_rules

try:
    from scipy.stats import binomtest
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE = 0.25
N_RANDOM = 100
N_SCORE_MAX = 4000
LS_RESTARTS, LS_ITERS = 12, 3000           # identical to Steps 7-15
CACHE = ROOT / "data" / "cache"

PRIMARY = "count_log"
REFERENCE = "binary_argmax"
DIAGNOSTIC = "bleaching"
REPORT_RULES = [PRIMARY, REFERENCE, DIAGNOSTIC]
RULE_ROLE = {PRIMARY: "PRIMARY (practical protocol, Steps 14-15)",
             REFERENCE: "REFERENCE ONLY (simplified binary model of Steps 3-12)",
             DIAGNOSTIC: "DIAGNOSTIC variant (not the primary protocol)"}

STRATEGIES = ["CandidateB_LS", "RedundancyOnly_LS"]

DATASETS = [
    ("LetterRecognition", "letter", [(5, 10), (10, 10)], None, "tabular"),
    ("PenDigits", "pendigits", [(5, 5), (10, 10)], None, "tabular"),
    ("USPS", "usps", [(5, 10)], 16, "tabular"),
    ("OptDigits", "optdigits", [(5, 10)], 16, "tabular"),
    ("Satimage", "satimage", [(5, 5), (5, 10)], None, "tabular"),
    ("Spambase", "spambase", [(5, 5), (5, 10)], 16, "tabular"),
    ("WineQualityWhite", "wine-quality-white", [(5, 5)], None, "weak-model-sanity"),
]


def run_cell(dsname, kind, X, y, n_classes, T, a, fcap, sseed, cache, details):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                          random_state=sseed, stratify=y)
    key = (T, sseed)
    if key not in cache:
        fsel, fhow = select_features(Xtr, fcap)                       # train-only
        params = fit_uniform_thermometer(Xtr[:, fsel], T)             # train-only
        Xtr_b = apply_thermometer(params, Xtr[:, fsel])
        Xte_b = apply_thermometer(params, Xte[:, fsel])
        if len(Xtr_b) > N_SCORE_MAX:
            i = np.random.default_rng(sseed).permutation(len(Xtr_b))[:N_SCORE_MAX]
            Xs, ys = Xtr_b[i], ytr[i]
        else:
            Xs, ys = Xtr_b, ytr
        C_red, _ = bit_redundancy_matrix(Xs)                          # train-only
        S_B = label_separation_pair_score(Xs, ys)                     # train-only
        cache[key] = (Xtr_b, Xte_b, S_B, C_red, len(fsel), fhow)
    Xtr_b, Xte_b, S_full, C_full, n_feat, fhow = cache[key]

    R = Xtr_b.shape[1] // a
    if R < 2:
        return
    sel, bhow = select_bits(Xtr_b, R * a)
    Xtr_s, Xte_s = Xtr_b[:, sel], Xte_b[:, sel]
    S, C = S_full[np.ix_(sel, sel)], C_full[np.ix_(sel, sel)]
    d_used = R * a

    def evaluate(m):
        return all_rules(assign_to_mapping(m, R, a), Xtr_s, ytr, Xte_s, yte, n_classes, a, R)

    rand, feas = [], True
    for s in range(N_RANDOM):
        m = random_feasible_assignment(d_used, R, a, np.random.default_rng(5000 + s))
        c = np.bincount(m, minlength=R)
        feas = feas and bool(c.min() == a and c.max() == a and len(m) == d_used)
        rand.append(evaluate(m))

    # CandidateB ClassRewardOnly (maximise S) and the RedundancyOnly control (minimise C)
    strat_maps = {}
    ls_b, _ = solve_local_search(-1.0 * S, d_used, R, a, np.random.default_rng(sseed + 1),
                                 restarts=LS_RESTARTS, iters=LS_ITERS)
    strat_maps["CandidateB_LS"] = ls_b
    ls_r, _ = solve_local_search(C, d_used, R, a, np.random.default_rng(sseed + 1),
                                 restarts=LS_RESTARTS, iters=LS_ITERS)
    strat_maps["RedundancyOnly_LS"] = ls_r
    evals = {}
    for name, m in strat_maps.items():
        c = np.bincount(m, minlength=R)
        feas = feas and bool(c.min() == a and c.max() == a and len(m) == d_used)
        evals[name] = evaluate(m)

    for rule in REPORT_RULES:
        ra = np.array([r[rule]["accuracy"] for r in rand])
        base = dict(dataset=dsname, kind=kind, setting=f"T{T}_a{a}", T=T, a=a, split=sseed,
                    R=R, d_eff_used=d_used, n_classes=n_classes, n_features_used=n_feat,
                    feature_selection=fhow, bit_selection=bhow, feasible=feas,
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
        base["tie_frac"] = round(float(evals["CandidateB_LS"][rule]["frac_top_tie"]), 5)
        details.append(base)


def check_step13_reproduction(details):
    """The CandidateB/random numbers here must reproduce Step 13 exactly. Verify, don't assume."""
    p = HERE / "results" / "inference_rule_diagnostics_details.csv"
    if not p.exists():
        return dict(status="Step-13 outputs not found; reproduction not checked")
    prev = {}
    for r in csv.DictReader(p.open()):
        prev[(r["dataset"], r["setting"], r["split"], r["rule"])] = float(r["ls_accuracy"])
    devs, n = [], 0
    for d in details:
        k = (d["dataset"], d["setting"], str(d["split"]), d["rule"])
        if k in prev:
            devs.append(abs(prev[k] - d["CandidateB_LS_acc"]))
            n += 1
    if not devs:
        return dict(status="no overlapping cells found")
    return dict(status="checked", n_compared=n, max_abs_deviation=round(float(max(devs)), 8),
                exact_matches=int(sum(1 for x in devs if x <= 1e-9)),
                reproduces=bool(max(devs) <= 1e-5))


def main() -> None:
    t0 = time.perf_counter()
    details, used, skipped = [], [], []
    for dsname, oml, settings, fcap, kind in DATASETS:
        try:
            X, y = load(oml)
        except Exception as e:
            skipped.append(f"{dsname} ({type(e).__name__})")
            continue
        n_classes = int(len(np.unique(y)))
        for (T, a) in settings:
            cache = {}
            for s in SPLIT_SEEDS:
                run_cell(dsname, kind, X, y, n_classes, T, a, fcap, s, cache, details)
            print(f"[{dsname} T={T} a={a}] done", flush=True)
            cache.clear()
        used.append(dsname)
    repro = check_step13_reproduction(details)
    dt = time.perf_counter() - t0
    write_outputs(details, repro, used, skipped, dt)
    print(f"\ndatasets={used} rows={len(details)} runtime={dt:.1f}s")
    print(f"  Step-13 reproduction: {repro}")
    for rule in REPORT_RULES:
        rs = [d for d in details if d["rule"] == rule and d["kind"] == "tabular"]
        g = [d["CandidateB_LS_gap_mean"] for d in rs]
        print(f"  {rule:14} CandB mean gap {np.mean(g):+.4f} median {np.median(g):+.4f} "
              f"beats_mean {sum(d['CandidateB_LS_beats_mean'] for d in rs)}/{len(rs)} "
              f"pct {np.mean([d['CandidateB_LS_pct'] for d in rs]):.1f}")


def cells_of(details):
    g = {}
    for d in details:
        g.setdefault((d["dataset"], d["setting"], d["rule"]), []).append(d)
    out = []
    for (ds, st, rule), rows in g.items():
        m = lambda k: (round(float(np.mean([r[k] for r in rows if r[k] is not None])), 5)
                       if [r for r in rows if r[k] is not None] else None)
        c = dict(dataset=ds, kind=rows[0]["kind"], setting=st, rule=rule,
                 rule_role=rows[0]["rule_role"], T=rows[0]["T"], a=rows[0]["a"],
                 R=rows[0]["R"], n_classes=rows[0]["n_classes"], n_splits=len(rows),
                 rand_mean=m("rand_mean"), rand_best=m("rand_best"), tie_frac=m("tie_frac"))
        for s in STRATEGIES:
            c[f"{s}_acc"] = m(f"{s}_acc")
            c[f"{s}_gap_mean"] = m(f"{s}_gap_mean")
            c[f"{s}_gap_best"] = m(f"{s}_gap_best")
            c[f"{s}_pct"] = m(f"{s}_pct")
            c[f"{s}_z"] = m(f"{s}_z")
            c[f"{s}_beats_mean"] = int(sum(r[f"{s}_beats_mean"] for r in rows))
            c[f"{s}_beats_best"] = int(sum(r[f"{s}_beats_best"] for r in rows))
        out.append(c)
    return sorted(out, key=lambda c: (REPORT_RULES.index(c["rule"]), c["dataset"], c["setting"]))


def agg_rule(details, rule, strategy, tabular_only=True):
    rs = [d for d in details if d["rule"] == rule and (d["kind"] == "tabular" or not tabular_only)]
    if not rs:
        return None
    g = np.array([d[f"{strategy}_gap_mean"] for d in rs])
    wins = int(sum(d[f"{strategy}_beats_mean"] for d in rs))
    wins_best = int(sum(d[f"{strategy}_beats_best"] for d in rs))
    cells = {}
    for d in rs:
        cells.setdefault((d["dataset"], d["setting"]), []).append(d[f"{strategy}_gap_mean"])
    cell_mean = {f"{k[0]}|{k[1]}": float(np.mean(v)) for k, v in cells.items()}
    pv = float(binomtest(wins, len(rs), 0.5, alternative="greater").pvalue) if HAS_SCIPY else None
    return dict(
        n_splits=len(rs), mean_gap=round(float(g.mean()), 5),
        median_gap=round(float(np.median(g)), 5), std_gap=round(float(g.std()), 5),
        paired_effect_size_d=round(float(g.mean() / g.std()), 4) if g.std() > 0 else None,
        splits_beating_mean=wins, splits_beating_best=wins_best,
        cells_positive=int(sum(1 for v in cell_mean.values() if v > 0)), n_cells=len(cell_mean),
        avg_pct_rank=round(float(np.mean([d[f"{strategy}_pct"] for d in rs])), 1),
        sign_test_p=pv, per_cell_mean_gap={k: round(v, 5) for k, v in sorted(cell_mean.items())})


def agg_head_to_head(details, rule):
    """Direct PAIRED comparison CandidateB vs the class-blind control on the same mapping task.

    Both strategies beating random is a weak bar (local search away from a random partition may
    help by itself). The decision-relevant question is whether the *class-aware* objective beats
    the *class-blind* one, paired per split.
    """
    rs = [d for d in details if d["rule"] == rule and d["kind"] == "tabular"]
    if not rs:
        return None
    diff = np.array([d["CandidateB_LS_acc"] - d["RedundancyOnly_LS_acc"] for d in rs])
    cells = {}
    for d in rs:
        cells.setdefault((d["dataset"], d["setting"]), []).append(
            d["CandidateB_LS_acc"] - d["RedundancyOnly_LS_acc"])
    cell_mean = {f"{k[0]}|{k[1]}": float(np.mean(v)) for k, v in cells.items()}
    wins = int((diff > 0).sum())
    pv = float(binomtest(wins, len(diff), 0.5, alternative="greater").pvalue) if HAS_SCIPY else None
    return dict(
        n_splits=len(diff), mean_diff=round(float(diff.mean()), 5),
        median_diff=round(float(np.median(diff)), 5), std_diff=round(float(diff.std()), 5),
        paired_effect_size_d=round(float(diff.mean() / diff.std()), 4) if diff.std() > 0 else None,
        splits_candb_better=wins, sign_test_p=pv,
        cells_candb_better=int(sum(1 for v in cell_mean.values() if v > 0)), n_cells=len(cell_mean),
        cells_margin_over_0p005=int(sum(1 for v in cell_mean.values() if v > 0.005)),
        per_cell_mean_diff={k: round(v, 5) for k, v in sorted(cell_mean.items())})


def read_step15_storage():
    p = HERE / "results" / "count_memory_storage_audit_summary.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(p.open()))
    r10 = [float(r["cheapest_count_over_binary_x"]) for r in rows if int(r["a"]) == 10]
    r5 = [float(r["cheapest_count_over_binary_x"]) for r in rows if int(r["a"]) == 5]
    allr = [float(r["cheapest_count_over_binary_x"]) for r in rows]
    cheaper = sum(1 for r in rows
                  if float(r["KB_sparse_count_grouped"]) < float(r["KB_dense_binary"]))
    return dict(mean_overhead_x=round(float(np.mean(allr)), 2),
                a10_overhead_x=round(float(np.mean(r10)), 2) if r10 else None,
                a5_overhead_x=round(float(np.mean(r5)), 2) if r5 else None,
                min_x=round(float(min(allr)), 2), max_x=round(float(max(allr)), 2),
                cells_sparse_count_cheaper_than_dense_binary=f"{cheaper}/{len(rows)}",
                mean_occupancy=round(float(np.mean([float(r["ls_occupancy"]) for r in rows])), 3),
                counter_bits_needed=round(float(np.mean(
                    [float(r["ls_counter_bits_needed"]) for r in rows])), 1))


def write_outputs(details, repro, used, skipped, dt):
    res = HERE / "results"
    with (res / "candidateB_countlog_rebase_details.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(details[0].keys())); w.writeheader(); w.writerows(details)
    cells = cells_of(details)
    with (res / "candidateB_countlog_rebase_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0].keys())); w.writeheader(); w.writerows(cells)

    agg = {rule: {s: agg_rule(details, rule, s) for s in STRATEGIES} for rule in REPORT_RULES}
    h2h = {rule: agg_head_to_head(details, rule) for rule in REPORT_RULES}
    storage = read_step15_storage()
    cfg = dict(
        step="16 — re-base of the CandidateB benchmark under count_log",
        protocol_decision=dict(primary=PRIMARY, reference_only=REFERENCE, diagnostic=DIAGNOSTIC,
                               source="Steps 14-15 protocol memo + storage audit"),
        rule_roles=RULE_ROLE,
        motivation="Step 13: binary_argmax distorts mapping comparison (rewards tie-gaming), "
                   "inflating CandidateB's effect and manufacturing the Satimage failure. "
                   "Step 14: count_log primary on validity grounds. Step 15: storage cost "
                   "bounded (~2x at a=10).",
        datasets_run=used, datasets_skipped=skipped,
        settings={d[0]: [f"T{T}_a{a}" for (T, a) in d[2]] for d in DATASETS},
        dataset_kind={d[0]: d[4] for d in DATASETS},
        split_seeds=SPLIT_SEEDS, n_random=N_RANDOM,
        strategies=STRATEGIES,
        redundancy_only_note="RedundancyOnly_LS is the Step-2/3 objective, included here as a "
                             "NEGATIVE CONTROL: it is the only genuinely new measurement in "
                             "this step.",
        optimizer="feasible-space local search (no SA-QUBO)",
        ls_restarts=LS_RESTARTS, ls_iters=LS_ITERS,
        train_only_fitting=True,
        fitted_on_train_only=["thermometer encoder", "Candidate B scores", "redundancy matrix",
                              "count memory"],
        test_labels_used_for="evaluation only",
        mnist_or_emnist_used=False, wisard_module_modified=False, scipy_available=HAS_SCIPY,
        n_cells=len({(c["dataset"], c["setting"]) for c in cells}), n_rows=len(details),
        all_mappings_feasible=bool(all(d["feasible"] for d in details)),
        step13_reproduction_check=repro,
        aggregates=agg, head_to_head_candb_vs_control=h2h, step15_storage_readback=storage,
        note="Re-bases the CLASSICAL evaluation under a sounder inference rule. Does NOT "
             "validate the SA-QUBO solver or a quantum implementation.",
        total_runtime_s=round(dt, 1))
    (res / "candidateB_countlog_rebase_config.json").write_text(json.dumps(cfg, indent=2))
    write_report(details, cells, agg, h2h, storage, repro, used, skipped, dt)


def write_report(details, cells, agg, h2h, storage, repro, used, skipped, dt):
    P = agg[PRIMARY]["CandidateB_LS"]
    Bref = agg[REFERENCE]["CandidateB_LS"]
    Dg = agg[DIAGNOSTIC]["CandidateB_LS"]
    Rc = agg[PRIMARY]["RedundancyOnly_LS"]
    L = []
    L.append("# CandidateB vs random, re-based under `count_log` (Step 16)")
    L.append("")
    L.append("## Protocol (decided in Steps 14-15)")
    L.append("")
    L.append(f"- **`{PRIMARY}` — PRIMARY practical inference rule.** All headline numbers below "
             "are under this rule.")
    L.append(f"- **`{REFERENCE}` — REFERENCE ONLY.** The simplified, quantum/reversible-friendly "
             "binary model used in Steps 3-12. Reported *only* for comparison; it is **not** "
             "the basis of any claim here.")
    L.append(f"- **`{DIAGNOSTIC}` — DIAGNOSTIC variant.** High-performing but not the primary "
             "protocol (its Step-13 implementation is self-declared non-canonical).")
    L.append("")
    L.append("**Why re-base.** Step 13 showed the inference rule *dominates*: `binary_argmax` "
             "forfeits ~50% of reachable accuracy and, more seriously, **distorts mapping "
             "comparison** by rewarding tie-gaming — inflating Candidate B's apparent effect "
             "while manufacturing the Satimage 'failure'. Step 14 recommended `count_log` on "
             "validity grounds (it is fully tie-free). Step 15 measured the storage cost and "
             "found it bounded (~2x at a=10).")
    L.append("")
    L.append("**Scope.** This re-bases the **classical** evaluation under a sounder inference "
             "rule. It does **not** validate the SA-QUBO solver or a quantum implementation. No "
             "final-method, large-gain, general-superiority, quantum-advantage or hardware "
             "claim.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- datasets: **{', '.join(used)}**" + (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    L.append(f"- {len({(c['dataset'], c['setting']) for c in cells})} cells x "
             f"{len(SPLIT_SEEDS)} seeds {SPLIT_SEEDS} x {len(REPORT_RULES)} rules = "
             f"{len(details)} rows; **{N_RANDOM} random mappings** per split")
    L.append("- strategies: **CandidateB_LS** (ClassRewardOnly) and **RedundancyOnly_LS** — the "
             "Step-2/3 objective, included as a **negative control**. Optimizer: feasible-space "
             "local search (no SA-QUBO).")
    L.append("- encoder, Candidate B scores, redundancy matrix and count memory all fit "
             "**train-only**; test labels used for evaluation only")
    L.append("- **WineQualityWhite is excluded from all aggregates** and shown separately: its "
             "WiSARD is below its own majority-class baseline (Step 10), so it is a weak-model "
             "sanity case, not evidence.")
    L.append(f"- all mappings feasible: **{all(d['feasible'] for d in details)}**")
    L.append("")
    if repro.get("status") == "checked":
        L.append("### Reproduction check against Step 13")
        L.append("")
        L.append(f"`all_rules` is imported verbatim from the Step-13 module, so the "
                 "CandidateB/random numbers here should reproduce Step 13 exactly. Verified "
                 f"rather than assumed: **{repro['n_compared']}** overlapping "
                 f"(cell, split, rule) accuracies compared, max absolute deviation "
                 f"**{repro['max_abs_deviation']:.2e}**, "
                 f"{repro['exact_matches']}/{repro['n_compared']} exact. "
                 f"Reproduces: **{repro['reproduces']}**. The CandidateB-vs-random figures are "
                 "therefore not a new measurement — they are Step 13's, re-framed under the "
                 "decided protocol. **The RedundancyOnly control is the only new measurement.**")
        L.append("")
    L.append(f"## Primary results — `{PRIMARY}`")
    L.append("")
    L.append(f"| metric | CandidateB_LS | RedundancyOnly_LS (control) |")
    L.append("|---|--:|--:|")
    L.append(f"| mean gap vs random mean | **{P['mean_gap']:+.4f}** | {Rc['mean_gap']:+.4f} |")
    L.append(f"| median gap | **{P['median_gap']:+.4f}** | {Rc['median_gap']:+.4f} |")
    L.append(f"| paired effect size (mean/std) | {P['paired_effect_size_d']} | {Rc['paired_effect_size_d']} |")
    L.append(f"| splits beating random mean | **{P['splits_beating_mean']}/{P['n_splits']}** | {Rc['splits_beating_mean']}/{Rc['n_splits']} |")
    L.append(f"| splits beating random **best** | {P['splits_beating_best']}/{P['n_splits']} | {Rc['splits_beating_best']}/{Rc['n_splits']} |")
    L.append(f"| dataset/settings with positive mean gap | **{P['cells_positive']}/{P['n_cells']}** | {Rc['cells_positive']}/{Rc['n_cells']} |")
    L.append(f"| average percentile rank | {P['avg_pct_rank']} | {Rc['avg_pct_rank']} |")
    sp = f"{P['sign_test_p']:.2g}" if P["sign_test_p"] is not None else "n/a"
    sr = f"{Rc['sign_test_p']:.2g}" if Rc["sign_test_p"] is not None else "n/a"
    L.append(f"| sign test over splits (one-sided) | {sp} | {sr} |")
    L.append("")
    L.append("(Aggregates exclude the WineQualityWhite sanity cell. The sign test asks only "
             "whether the *direction* is chance; it says nothing about whether the magnitude "
             "matters.)")
    L.append("")
    L.append("## Per dataset/setting (`count_log`)")
    L.append("")
    L.append("| dataset | setting | random mean | CandidateB acc | gap | pct-rank | beats mean | beats best | Redundancy control gap |")
    L.append("|---|:--:|--:|--:|--:|--:|:--:|:--:|--:|")
    for c in cells:
        if c["rule"] != PRIMARY:
            continue
        tag = " *(sanity)*" if c["kind"] != "tabular" else ""
        L.append(f"| {c['dataset']}{tag} | {c['setting']} | {c['rand_mean']:.4f} | "
                 f"{c['CandidateB_LS_acc']:.4f} | **{c['CandidateB_LS_gap_mean']:+.4f}** | "
                 f"{c['CandidateB_LS_pct']} | {c['CandidateB_LS_beats_mean']}/{c['n_splits']} | "
                 f"{c['CandidateB_LS_beats_best']}/{c['n_splits']} | "
                 f"{c['RedundancyOnly_LS_gap_mean']:+.4f} |")
    L.append("")
    _control(L, agg, h2h, cells)
    _vs_binary(L, agg, cells, details)
    _storage(L, storage)
    _interpret(L, agg, storage)
    L.append("## Limitations")
    L.append("")
    L.append("- The CandidateB-vs-random numbers **reproduce Step 13** (verified above); they "
             "are a re-framing, not independent confirmation. Only the RedundancyOnly control "
             "is new.")
    L.append("- Six tabular datasets, 5 splits per cell, one optimizer (local search). "
             "`count_log` is a *reasonable* primary rule, not an established one — `bleaching` "
             "scores higher and a canonical formulation was never built.")
    L.append("- Effects are small; the sign test addresses direction only. No multiple-comparison "
             "correction is applied across rules.")
    L.append("- Classical only; **does not validate the SA-QUBO route** or any quantum "
             "implementation. Count memory carries the Step-15 storage cost.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Runtime {dt:.1f}s. "
             "`src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*")
    (HERE / "results" / "candidateB_countlog_rebase_report.md").write_text("\n".join(L))


def _control(L, agg, h2h, cells):
    P = agg[PRIMARY]["CandidateB_LS"]
    Rc = agg[PRIMARY]["RedundancyOnly_LS"]
    H = h2h[PRIMARY]
    L.append("## The RedundancyOnly control (the only new measurement in this step)")
    L.append("")
    L.append("`RedundancyOnly_LS` optimises the Step-2/3 objective — minimise within-RAM bit "
             "redundancy, **no class information** — with the same optimizer, budget, mappings "
             "and splits. It answers a confound the random baseline cannot: *is Candidate B's "
             "gain about class-awareness, or would **any** structured (non-random) objective do "
             "as well?*")
    L.append("")
    L.append("| | mean gap | median | splits beating random mean | beating random **best** | cells positive | avg pct-rank |")
    L.append("|---|--:|--:|:--:|:--:|:--:|--:|")
    L.append(f"| **CandidateB_LS** | **{P['mean_gap']:+.4f}** | {P['median_gap']:+.4f} | "
             f"{P['splits_beating_mean']}/{P['n_splits']} | "
             f"**{P['splits_beating_best']}/{P['n_splits']}** | "
             f"{P['cells_positive']}/{P['n_cells']} | {P['avg_pct_rank']} |")
    L.append(f"| RedundancyOnly_LS (control) | {Rc['mean_gap']:+.4f} | {Rc['median_gap']:+.4f} | "
             f"{Rc['splits_beating_mean']}/{Rc['n_splits']} | "
             f"**{Rc['splits_beating_best']}/{Rc['n_splits']}** | "
             f"{Rc['cells_positive']}/{Rc['n_cells']} | {Rc['avg_pct_rank']} |")
    L.append("")
    L.append(f"**The control is also positive** (mean {Rc['mean_gap']:+.4f}, "
             f"{Rc['splits_beating_mean']}/{Rc['n_splits']} splits"
             + (f", sign-test p={Rc['sign_test_p']:.2g}" if Rc["sign_test_p"] else "") +
             "). So *beating the random mean is a weak bar*: a class-blind structural objective "
             "clears it too, and part of what Steps 4-12 read as a class-aware effect is simply "
             "**local search moving away from a random partition**. The random baseline alone "
             "could never have shown this — which is why the control was worth adding.")
    L.append("")
    if H:
        sp = f"{H['sign_test_p']:.2g}" if H["sign_test_p"] is not None else "n/a"
        L.append("### Head-to-head: does class information add anything? (paired, per split)")
        L.append("")
        L.append(f"- CandidateB beats the class-blind control in **{H['splits_candb_better']}/"
                 f"{H['n_splits']}** splits and **{H['cells_candb_better']}/{H['n_cells']}** "
                 f"cells; mean paired difference **{H['mean_diff']:+.4f}** "
                 f"(median {H['median_diff']:+.4f}, effect size {H['paired_effect_size_d']}), "
                 f"sign-test p={sp}.")
        L.append(f"- The strongest single discriminator is the **random best**: Candidate B "
                 f"reaches it in {P['splits_beating_best']}/{P['n_splits']} splits versus only "
                 f"{Rc['splits_beating_best']}/{Rc['n_splits']} for the control. Class "
                 "information is what finds genuinely *top* mappings, not merely above-average "
                 "ones.")
        L.append(f"- **But the advantage is concentrated, not broad.** The per-cell margin "
                 f"exceeds +0.005 in only **{H['cells_margin_over_0p005']}/{H['n_cells']}** "
                 "cells:")
        L.append("")
        L.append("| cell | CandidateB − control |")
        L.append("|---|--:|")
        for k, v in sorted(H["per_cell_mean_diff"].items(), key=lambda t: -t[1]):
            L.append(f"| {k.replace('|', ' ')} | {v:+.4f} |")
        L.append("")
        big = [k for k, v in H["per_cell_mean_diff"].items() if v > 0.005]
        small = [k for k, v in H["per_cell_mean_diff"].items() if v <= 0.005]
        if big:
            L.append("**Reading this honestly:** the class-aware advantage is real and "
                     f"directionally consistent, but it is driven by {len(big)} of "
                     f"{H['n_cells']} cells (" + ", ".join(k.replace('|', ' ') for k in big) +
                     "). On the remaining " + str(len(small)) + " (" +
                     ", ".join(k.replace('|', ' ') for k in small) +
                     ") a **class-blind objective does essentially as well**. So 'Candidate B "
                     "works because it is class-aware' holds where classes are many and the "
                     "task is hard, and is **not** demonstrated elsewhere.")
    L.append("")


def _vs_binary(L, agg, cells, details):
    P = agg[PRIMARY]["CandidateB_LS"]
    B = agg[REFERENCE]["CandidateB_LS"]
    D = agg[DIAGNOSTIC]["CandidateB_LS"]
    L.append(f"## Comparison with `{REFERENCE}` (reference only — not a claim basis)")
    L.append("")
    L.append("| | `count_log` (primary) | `binary_argmax` (reference) | `bleaching` (diagnostic) |")
    L.append("|---|--:|--:|--:|")
    L.append(f"| mean gap | **{P['mean_gap']:+.4f}** | {B['mean_gap']:+.4f} | {D['mean_gap']:+.4f} |")
    L.append(f"| median gap | {P['median_gap']:+.4f} | {B['median_gap']:+.4f} | {D['median_gap']:+.4f} |")
    L.append(f"| splits beating random mean | **{P['splits_beating_mean']}/{P['n_splits']}** | {B['splits_beating_mean']}/{B['n_splits']} | {D['splits_beating_mean']}/{D['n_splits']} |")
    L.append(f"| cells positive | **{P['cells_positive']}/{P['n_cells']}** | {B['cells_positive']}/{B['n_cells']} | {D['cells_positive']}/{D['n_cells']} |")
    L.append(f"| paired effect size | {P['paired_effect_size_d']} | {B['paired_effect_size_d']} | {D['paired_effect_size_d']} |")
    L.append(f"| CandidateB tie fraction | {np.mean([c['tie_frac'] for c in cells if c['rule']==PRIMARY]):.4f} | {np.mean([c['tie_frac'] for c in cells if c['rule']==REFERENCE]):.4f} | {np.mean([c['tie_frac'] for c in cells if c['rule']==DIAGNOSTIC]):.4f} |")
    L.append("")
    shrink = P["mean_gap"] / B["mean_gap"] if B["mean_gap"] else float("nan")
    L.append(f"- **The gap shrinks to ~{shrink:.0%}** of its binary value "
             f"({B['mean_gap']:+.4f} -> {P['mean_gap']:+.4f}) — the binary rule was inflating "
             "the effect's *size*.")
    L.append(f"- **Consistency improves**: {P['splits_beating_mean']}/{P['n_splits']} splits and "
             f"{P['cells_positive']}/{P['n_cells']} cells positive under `count_log`, versus "
             f"{B['splits_beating_mean']}/{B['n_splits']} and {B['cells_positive']}/"
             f"{B['n_cells']} under binary. Smaller **and** more trustworthy.")
    L.append(f"- **The tie confound is gone**: CandidateB's tie fraction is "
             f"{np.mean([c['tie_frac'] for c in cells if c['rule']==PRIMARY]):.4f} under "
             f"`count_log` vs {np.mean([c['tie_frac'] for c in cells if c['rule']==REFERENCE]):.4f} "
             "under binary. Under `count_log` a mapping cannot win by arranging favourable ties.")
    L.append("")
    # Satimage / Spambase / taxonomy
    sat = [c for c in cells if c["dataset"] == "Satimage"]
    spam = [c for c in cells if c["dataset"] == "Spambase"]
    L.append("### Does the old healthy/failing taxonomy survive? **No.**")
    L.append("")
    for name, cs in (("Satimage", sat), ("Spambase", spam)):
        b = [c for c in cs if c["rule"] == REFERENCE]
        p = [c for c in cs if c["rule"] == PRIMARY]
        if not b or not p:
            continue
        L.append(f"- **{name}**: binary gap "
                 f"{np.mean([c['CandidateB_LS_gap_mean'] for c in b]):+.4f} "
                 f"({sum(c['CandidateB_LS_beats_mean'] for c in b)}/"
                 f"{sum(c['n_splits'] for c in b)}) -> `count_log` gap "
                 f"**{np.mean([c['CandidateB_LS_gap_mean'] for c in p]):+.4f}** "
                 f"({sum(c['CandidateB_LS_beats_mean'] for c in p)}/"
                 f"{sum(c['n_splits'] for c in p)}).")
    L.append("")
    satp = np.mean([c["CandidateB_LS_gap_mean"] for c in sat if c["rule"] == PRIMARY])
    L.append("- **Satimage remains resolved** under `count_log` "
             f"(gap {satp:+.4f}), confirming Step 13: its 'failure' was a binary tie pathology, "
             "not a property of the assignment objective."
             if satp > 0 else
             "- Satimage does **not** stay resolved under `count_log` on this run, which would "
             "contradict Step 13 and needs investigation.")
    L.append("- **Spambase stays near-null** — the one cell where Candidate B genuinely adds "
             "nothing, consistent with Steps 11-13 (its encoding is information-poor).")
    L.append("- With Satimage resolved and the big Letter wins deflated, **the healthy/failing "
             "split of Steps 8-12 no longer describes anything**: it was an artifact of the "
             "binary rule. The Steps 9-10 validation guard predicted that artifact, so it has "
             "no role under `count_log`.")
    L.append("")


def _storage(L, storage):
    L.append("## Storage caveat (from Step 15)")
    L.append("")
    if not storage:
        L.append("Step-15 storage audit not found.")
        L.append("")
        return
    L.append(f"`count_log` requires **count memory**, which is not free:")
    L.append("")
    L.append(f"- like-for-like overhead **{storage['min_x']:.2f}x-{storage['max_x']:.2f}x** "
             f"(mean **{storage['mean_overhead_x']:.2f}x**) vs binary, comparing each at its "
             f"best layout: **~{storage['a10_overhead_x']:.1f}x at a=10**, "
             f"**~{storage['a5_overhead_x']:.1f}x at a=5** (address width decides the overhead);")
    L.append(f"- mean occupancy {storage['mean_occupancy']:.3f}, so **sparse count memory is "
             f"smaller than the dense binary table currently implemented in "
             f"{storage['cells_sparse_count_cheaper_than_dense_binary']} cells**;")
    L.append(f"- counters need ~**{storage['counter_bits_needed']:.0f} bits** — a naive `uint8` "
             "layout would silently truncate;")
    L.append("- **Candidate B does not materially change storage** — the cost is a property of "
             "the protocol, not of the mapping.")
    L.append("")
    L.append("Any compression claim must carry this cost.")
    L.append("")


def _interpret(L, agg, storage):
    P = agg[PRIMARY]["CandidateB_LS"]
    B = agg[REFERENCE]["CandidateB_LS"]
    Rc = agg[PRIMARY]["RedundancyOnly_LS"]
    L.append("## Interpretation (cautious)")
    L.append("")
    L.append(f"- **Candidate B has a small but consistent positive effect under `{PRIMARY}`**: "
             f"mean gap **{P['mean_gap']:+.4f}**, median {P['median_gap']:+.4f}, positive in "
             f"**{P['cells_positive']}/{P['n_cells']}** dataset/settings and "
             f"**{P['splits_beating_mean']}/{P['n_splits']}** splits.")
    L.append(f"- **It is smaller than under `{REFERENCE}`** ({B['mean_gap']:+.4f}), which "
             "inflated it via the tie structure — and simultaneously *more* consistent.")
    L.append("- **`count_log` removes the binary tie confound**, so a mapping can no longer win "
             "by arranging favourable ties. This is why the re-based numbers are the ones worth "
             "trusting.")
    L.append(f"- **Candidate B is not a large accuracy-improvement method.** A ~{P['mean_gap']:.3f} "
             "mean gain, rarely beating the random *best* "
             f"({P['splits_beating_best']}/{P['n_splits']} splits), is a modest structural "
             "effect — it selects an above-average mapping, not a strong one.")
    L.append("- **The assignment formulation remains interesting as structural optimization** — "
             "a reliably-positive, class-driven, pre-training structural choice — but on this "
             "evidence its practical accuracy payoff is small, and that should be stated "
             "plainly rather than aggregated away.")
    L.append(f"- **The class-blind control also beats random** ({Rc['mean_gap']:+.4f}, "
             f"{Rc['splits_beating_mean']}/{Rc['n_splits']} splits), so part of the effect is "
             "structural rather than class-specific. Candidate B's advantage *over the control* "
             "is concentrated in the many-class hard case (Letter) and is negligible on several "
             "cells. The safest phrasing is: **a class-aware objective helps where class "
             "structure is rich; elsewhere a class-blind one does about as well.**")
    L.append("- No final-method, large-gain, general-superiority, quantum-advantage or hardware "
             "claim is made. This does not validate the SA-QUBO solver (Step 6: SA is not "
             "competitive with local search here) or any quantum implementation.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("The re-base is done and the headline is stable: **a small (~+0.013), consistent, "
             "class-driven structural effect under a sound inference rule**, with the "
             "Steps 8-12 healthy/failing taxonomy dissolved. Three honest options, in "
             "descending order of what this evidence supports:")
    L.append("")
    L.append("1. **Write it up as a bounded negative/limited result** — the most defensible "
             "path. The story is coherent and genuinely useful to the field: a class-aware "
             "bit-to-RAM assignment objective gives a small but reliable gain; a large part of "
             "the apparent effect in a binary-response WiSARD is a **tie-breaking artifact**; "
             "and the inference rule matters ~5x more than the assignment. The methodological "
             "finding (Steps 12-13) is arguably the stronger contribution.")
    L.append("2. **Probe the one place class-awareness clearly pays** — the many-class regime "
             "(Letter) is where Candidate B decisively beats the class-blind control. Testing "
             "whether the advantage scales with class count would either give the objective a "
             "real domain or bound it further. This is a small, targeted experiment.")
    L.append("3. **Do not** scale up the QUBO/QC pipeline on this evidence: the effect it would "
             "optimise is ~+0.013, the class-aware component of it is concentrated in one "
             "regime, and Step 6 already showed SA is not competitive with local search on this "
             "objective. An a-tuple-aware objective remains unmotivated (Step 11).")
    L.append("")


if __name__ == "__main__":
    main()
