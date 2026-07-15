#!/usr/bin/env python3
"""
Step 3: FIRST classifier experiment for the bit-to-RAM assignment QUBO.

Question: does a QUBO-optimized bit-to-RAM assignment improve WiSARD test accuracy vs.
the standard random WiSARD mapping, at the same R and address_size?

Setup (PenDigits, same small tabular setting as Step 2):
  uniform thermometer T=5 -> d_eff=80, address_size a=5, R=16 (1280 assignment variables).

Mappings compared, all under the SAME split / encoding / R / a / inference rule:
  1. Random  : 20 standard random WiSARD partitions (seeds 0..19).
  2. SA-QUBO : simulated-annealing solution of the assignment QUBO (deterministic seed).
  3. LocalSrch: feasible-space local-search assignment (heuristic upper reference).
  4. Greedy  : deterministic greedy redundancy partition.

This is a first classifier sanity check. No general-improvement, quantum-advantage, or
hardware claim is made. src/qubo_wizard/ is not modified.

Outputs (results/): assignment_classifier_eval_report.md,
  assignment_classifier_eval_summary.csv, assignment_classifier_eval_details.csv,
  assignment_classifier_mappings.json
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

from assignment_qubo import build_assignment_qubo
from real_redundancy import bit_redundancy_matrix, fit_uniform_thermometer, apply_thermometer
from solve_assignment import (
    HAS_NEAL, check_constraints, decode_solution, random_feasible_assignment,
    solve_local_search, solve_sa, within_ram_redundancy,
)
from wisard_assignment_eval import (
    MinimalWiSARD, assign_to_mapping, greedy_redundancy_mapping, mapping_col_counts_ok,
)

T = 5
A = 5
LAMBDA_BIT = 12.0
LAMBDA_RAM = 12.0
N_RANDOM = 20
SPLIT_SEED = 42
TEST_SIZE, VAL_SIZE = 0.20, 0.20         # of full / of remaining
SA_READS, SA_SWEEPS, SA_SEED = 200, 2000, 42
CACHE = ROOT / "data" / "cache"


def load_dataset():
    try:
        from sklearn.datasets import fetch_openml
        d = fetch_openml("pendigits", version=1, as_frame=False, parser="liac-arff",
                         data_home=str(CACHE))
        X = np.asarray(d.data, dtype=np.float64)
        y = LabelEncoder().fit_transform(np.asarray(d.target))
        return X, y, "PenDigits (OpenML)", X.shape[1]
    except Exception as e:
        from sklearn.datasets import load_digits
        dd = load_digits()
        print(f"[warn] PenDigits unavailable ({type(e).__name__}); using sklearn digits substitute")
        return dd.data.astype(np.float64), dd.target.astype(int), "sklearn digits substitute", dd.data.shape[1]


def eval_mapping(assign, C, R, a, d_eff, n_classes, Xtr, ytr, Xte, yte):
    """Train + evaluate a WiSARD under one mapping. Returns (accuracy, redundancy, feasible)."""
    cons_ok = True
    try:
        mapping = assign_to_mapping(assign, R, a)
    except ValueError:
        return None, None, False
    feasible, _ = mapping_col_counts_ok(mapping, d_eff, a)
    if not feasible:
        return None, None, False
    red = within_ram_redundancy(assign, C, R)
    clf = MinimalWiSARD(mapping, n_classes).fit(Xtr, ytr)
    acc = accuracy_score(yte, clf.predict(Xte))
    return float(acc), float(red), True


def main() -> None:
    t0 = time.perf_counter()
    X, y, ds_name, n_features = load_dataset()
    n_classes = int(len(np.unique(y)))

    # reproducible stratified train/val/test
    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SIZE, random_state=SPLIT_SEED, stratify=y_tv)

    # encode (fit on train only). Validation is held out but not used by this method
    # (there is no post-training selection step), so accuracy is reported on the test set.
    params = fit_uniform_thermometer(X_tr, T)
    Xtr_b = apply_thermometer(params, X_tr)
    Xte_b = apply_thermometer(params, X_te)
    d_eff = Xtr_b.shape[1]
    R = d_eff // A
    assert d_eff == R * A, f"need d_eff==R*a ({d_eff}!={R*A})"

    # redundancy on TRAIN bits
    C, is_const = bit_redundancy_matrix(Xtr_b)
    n_const = int(is_const.sum())

    details = []   # per-mapping rows
    mappings_json = {}

    # ---- 1. Random mappings ----
    rand_accs, rand_reds = [], []
    for s in range(N_RANDOM):
        rng = np.random.default_rng(1000 + s)
        assign = random_feasible_assignment(d_eff, R, A, rng)
        acc, red, feas = eval_mapping(assign, C, R, A, d_eff, n_classes, Xtr_b, y_tr, Xte_b, y_te)
        rand_accs.append(acc); rand_reds.append(red)
        details.append(dict(strategy="Random", mapping_id=f"seed{s}", accuracy=round(acc, 4),
                            redundancy=round(red, 4), feasible=feas))
    rand_accs = np.array(rand_accs); rand_reds = np.array(rand_reds)

    # ---- 2. SA-QUBO mapping ----
    Q = build_assignment_qubo(C, d_eff, R, A, lambda_bit=LAMBDA_BIT, lambda_ram=LAMBDA_RAM)
    sa_t = time.perf_counter()
    if HAS_NEAL:
        sample, _ = solve_sa(Q, d_eff * R, num_reads=SA_READS, num_sweeps=SA_SWEEPS, seed=SA_SEED)
        x, _ = decode_solution(sample, d_eff, R)
        cons = check_constraints(x, A)
        sa_feasible = cons["feasible"]
        sa_assign = x.argmax(axis=1) if sa_feasible else None
    else:
        sa_feasible, sa_assign = False, None
    sa_solve_time = time.perf_counter() - sa_t
    sa_acc = sa_red = None
    if sa_feasible:
        sa_acc, sa_red, _ = eval_mapping(sa_assign, C, R, A, d_eff, n_classes, Xtr_b, y_tr, Xte_b, y_te)
        details.append(dict(strategy="SA-QUBO", mapping_id="sa", accuracy=round(sa_acc, 4),
                            redundancy=round(sa_red, 4), feasible=True))
        mappings_json["SA-QUBO"] = groups(sa_assign, R)

    # ---- 3. Local-search mapping ----
    ls_t = time.perf_counter()
    ls_assign, _ = solve_local_search(C, d_eff, R, A, np.random.default_rng(SA_SEED + 1),
                                      restarts=15, iters=4000)
    ls_solve_time = time.perf_counter() - ls_t
    ls_acc, ls_red, _ = eval_mapping(ls_assign, C, R, A, d_eff, n_classes, Xtr_b, y_tr, Xte_b, y_te)
    details.append(dict(strategy="LocalSearch", mapping_id="ls", accuracy=round(ls_acc, 4),
                        redundancy=round(ls_red, 4), feasible=True))
    mappings_json["LocalSearch"] = groups(ls_assign, R)

    # ---- 4. Greedy mapping ----
    gr_assign = greedy_redundancy_mapping(C, d_eff, R, A)
    gr_acc, gr_red, gr_feas = eval_mapping(gr_assign, C, R, A, d_eff, n_classes, Xtr_b, y_tr, Xte_b, y_te)
    details.append(dict(strategy="Greedy", mapping_id="greedy", accuracy=round(gr_acc, 4),
                        redundancy=round(gr_red, 4), feasible=gr_feas))
    if gr_feas:
        mappings_json["Greedy"] = groups(gr_assign, R)
    mappings_json["Random_seeds"] = list(range(1000, 1000 + N_RANDOM))

    total_time = time.perf_counter() - t0

    # ---- redundancy vs accuracy correlation across all evaluated mappings ----
    all_red = np.array([d["redundancy"] for d in details], dtype=float)
    all_acc = np.array([d["accuracy"] for d in details], dtype=float)
    corr = float(np.corrcoef(all_red, all_acc)[0, 1]) if len(all_red) > 2 else float("nan")

    # ---- assemble summary ----
    summary = build_summary(rand_accs, rand_reds, sa_acc, sa_red, sa_feasible,
                            ls_acc, ls_red, gr_acc, gr_red, gr_feas)

    write_outputs(details, summary, mappings_json, ds_name, n_features,
                  dict(train=len(y_tr), val=len(y_val), test=len(y_te)),
                  d_eff, R, n_const, N_RANDOM, corr, total_time,
                  sa_solve_time, ls_solve_time, sa_feasible)

    # console
    print(f"dataset={ds_name} classes={n_classes} split(tr/val/te)="
          f"{len(y_tr)}/{len(y_val)}/{len(y_te)} d_eff={d_eff} R={R} a={A} const_bits={n_const}")
    print(f"Random(n={N_RANDOM}): acc mean={rand_accs.mean():.4f} std={rand_accs.std():.4f} "
          f"best={rand_accs.max():.4f} worst={rand_accs.min():.4f} | "
          f"red mean={rand_reds.mean():.3f} best={rand_reds.min():.3f}")
    if sa_feasible:
        print(f"SA-QUBO   : acc={sa_acc:.4f} red={sa_red:.3f} feasible=True | "
              f"beats rand mean={sa_acc>rand_accs.mean()} best={sa_acc>rand_accs.max()}")
    else:
        print("SA-QUBO   : INFEASIBLE (see report)")
    print(f"LocalSrch : acc={ls_acc:.4f} red={ls_red:.3f} | "
          f"beats rand mean={ls_acc>rand_accs.mean()} best={ls_acc>rand_accs.max()}")
    print(f"Greedy    : acc={gr_acc:.4f} red={gr_red:.3f}")
    print(f"corr(redundancy, accuracy) over {len(details)} mappings = {corr:+.3f}")
    print(f"runtime {total_time:.2f}s (SA solve {sa_solve_time:.1f}s)")


def groups(assign, R):
    return [sorted(int(b) for b in np.where(assign == r)[0]) for r in range(R)]


def build_summary(ra, rr, sa_acc, sa_red, sa_feas, ls_acc, ls_red, gr_acc, gr_red, gr_feas):
    rows = []
    rows.append(dict(strategy="Random", n=len(ra), acc_mean=round(ra.mean(), 4),
                     acc_std=round(ra.std(), 4), acc_best=round(ra.max(), 4),
                     acc_worst=round(ra.min(), 4), red_mean=round(rr.mean(), 4),
                     red_best=round(rr.min(), 4), feasible="all",
                     beats_rand_mean="", beats_rand_best=""))
    for name, acc, red, feas in [("SA-QUBO", sa_acc, sa_red, sa_feas),
                                 ("LocalSearch", ls_acc, ls_red, True),
                                 ("Greedy", gr_acc, gr_red, gr_feas)]:
        if acc is None:
            rows.append(dict(strategy=name, n=1, acc_mean=None, acc_std=None, acc_best=None,
                             acc_worst=None, red_mean=None, red_best=None,
                             feasible=str(feas), beats_rand_mean="", beats_rand_best=""))
        else:
            rows.append(dict(strategy=name, n=1, acc_mean=round(acc, 4), acc_std=0.0,
                             acc_best=round(acc, 4), acc_worst=round(acc, 4),
                             red_mean=round(red, 4), red_best=round(red, 4),
                             feasible=str(feas),
                             beats_rand_mean=bool(acc > ra.mean()),
                             beats_rand_best=bool(acc > ra.max())))
    return rows


def write_outputs(details, summary, mappings_json, ds_name, n_features, split,
                  d_eff, R, n_const, n_random, corr, total_time,
                  sa_time, ls_time, sa_feasible):
    res = HERE / "results"
    # details csv
    with (res / "assignment_classifier_eval_details.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "mapping_id", "accuracy", "redundancy", "feasible"])
        w.writeheader(); w.writerows(details)
    # summary csv
    with (res / "assignment_classifier_eval_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    # mappings json
    (res / "assignment_classifier_mappings.json").write_text(json.dumps(mappings_json, indent=2))
    # report
    write_report(summary, details, ds_name, n_features, split, d_eff, R, n_const,
                 n_random, corr, total_time, sa_time, ls_time, sa_feasible)


def write_report(summary, details, ds_name, n_features, split, d_eff, R, n_const,
                 n_random, corr, total_time, sa_time, ls_time, sa_feasible):
    rand = summary[0]
    sm = {r["strategy"]: r for r in summary}
    L = []
    L.append("# Bit-to-RAM Assignment — First Classifier Sanity Check (Step 3)")
    L.append("")
    L.append("**This is the FIRST classifier sanity check for the bit-to-RAM assignment "
             "idea.** It trains a minimal binary-response WiSARD under different bit-to-RAM "
             "mappings and compares test accuracy. It does not claim general WiSARD "
             "improvement, quantum advantage, or hardware feasibility.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- dataset used: **{ds_name}** ({n_features} raw features, "
             f"{len(details)} mappings evaluated in total)")
    L.append(f"- split (stratified, seed {SPLIT_SEED}): train {split['train']} / "
             f"validation {split['val']} / test {split['test']}. Encoder and redundancy "
             "fit on train only; accuracy reported on test. Validation is held out but not "
             "used by this method (there is no post-training selection step).")
    L.append(f"- encoding: uniform thermometer T={T}; d_eff={d_eff}; constant bits={n_const}")
    L.append(f"- WiSARD: **binary response** (no count, no bleaching), one discriminator "
             f"per class, address_size a={A}, R={R} RAMs, identical mapping across classes")
    L.append(f"- all mappings use the same split, encoding, R, a, and inference rule")
    L.append("")
    L.append("## Mapping strategies")
    L.append("")
    L.append("| Strategy | n | acc mean | acc std | acc best | acc worst | redundancy | feasible | acc > rand mean | acc > rand best |")
    L.append("|---|--:|--:|--:|--:|--:|--:|:--:|:--:|:--:|")
    for r in summary:
        red = r["red_mean"] if r["strategy"] != "Random" else f"{r['red_mean']} (best {r['red_best']})"
        L.append(f"| {r['strategy']} | {r['n']} | {r['acc_mean']} | {r['acc_std']} | "
                 f"{r['acc_best']} | {r['acc_worst']} | {red} | {r['feasible']} | "
                 f"{r['beats_rand_mean']} | {r['beats_rand_best']} |")
    L.append("")
    L.append(f"- **Random mapping distribution size:** {n_random} mappings.")
    L.append(f"- SA solve time: {sa_time:.1f}s; local-search time: {ls_time:.1f}s; "
             f"total runtime: {total_time:.1f}s.")
    L.append(f"- Correlation between within-RAM redundancy and accuracy across all "
             f"{len(details)} evaluated mappings: **{corr:+.3f}** "
             "(negative would mean lower redundancy tends to co-occur with higher accuracy).")
    L.append("")
    L.append("## Interpretation (cautious)")
    L.append("")
    # structural redundancy conclusion
    sa = sm.get("SA-QUBO", {})
    ls = sm.get("LocalSearch", {})
    red_improved = (sa.get("red_mean") is not None and sa["red_mean"] < rand["red_mean"]) or \
                   (ls.get("red_mean") is not None and ls["red_mean"] < rand["red_mean"])
    if red_improved:
        L.append("- The QUBO / local-search assignments achieve **lower within-RAM "
                 "redundancy** than the random-mapping mean, so the assignment optimizer "
                 "improves the structural redundancy objective (consistent with Step 2).")
    # accuracy conclusion
    if sa.get("acc_mean") is not None:
        if sa["beats_rand_mean"] and sa["beats_rand_best"]:
            acc_verdict = ("**does improve** accuracy relative to the random-mapping "
                           "distribution (above both the random mean and the random best)")
        elif sa["beats_rand_mean"]:
            acc_verdict = ("is **above the random mean** but within the random-mapping "
                           "spread (does not exceed the random best)")
        else:
            acc_verdict = ("**does not improve** accuracy relative to the random-mapping "
                           "distribution in this setting")
        L.append(f"- In this first classifier test, the QUBO mapping {acc_verdict}.")
    else:
        L.append("- The SA-QUBO mapping was infeasible in this run, so its accuracy could "
                 "not be evaluated; see the feasibility note above.")
    # redundancy->accuracy
    if not np.isnan(corr):
        if corr < -0.2:
            L.append("- Lower within-RAM redundancy **does appear** to weakly translate "
                     f"into higher accuracy here (corr {corr:+.3f}), but the effect is "
                     "small and based on few points.")
        elif corr > 0.2:
            L.append("- Lower within-RAM redundancy **does not** translate into higher "
                     f"accuracy in this setting (corr {corr:+.3f}); if anything the trend "
                     "is the opposite over these mappings.")
        else:
            L.append("- Lower within-RAM redundancy shows **no clear** relationship with "
                     f"accuracy in this setting (corr {corr:+.3f}); redundancy is at best a "
                     "weak proxy for classification quality here.")
    L.append("")
    L.append("All conclusions are limited to this single small-tabular setting, one "
             "dataset, and few mappings.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- One dataset (PenDigits), one small setting (T=5, d_eff=80, a=5, R=16).")
    L.append("- The redundancy objective optimizes bit statistics, a proxy for — not a "
             "measure of — accuracy; the two need not align.")
    L.append("- Small random-mapping sample; single SA/LS/greedy mapping each.")
    L.append("- Uniform thermometer only; no relevance term; no subset selection; classical "
             "SA only; no quantum hardware.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("If lower redundancy does not clearly help accuracy, revisit the objective "
             "(e.g. a class-aware relevance/redundancy term, or a direct accuracy-guided "
             "criterion) before scaling up. If it does help, repeat across more seeds, more "
             "tabular datasets, and additional (T, a, R) settings to test robustness. Keep "
             "instances small enough for SA and exact verification.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. First classifier sanity "
             "check; classical SA only; `src/qubo_wizard/` untouched; no quantum-advantage "
             "or general-superiority claim.*")
    (HERE / "results" / "assignment_classifier_eval_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
