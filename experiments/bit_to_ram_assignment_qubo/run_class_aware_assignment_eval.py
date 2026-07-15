#!/usr/bin/env python3
"""
Step 4: class-aware bit-to-RAM assignment objectives (after the Step-3 redundancy-only
negative result).

Question: can a supervised/class-aware assignment objective improve WiSARD accuracy
relative to random mapping more reliably than redundancy-only assignment?

Same PenDigits setup as Step 3: uniform thermometer T=5, d_eff=80, a=5, R=16, same
stratified split, binary WiSARD response (no count, no bleaching).

Objective variants (pair-cost C_pair, minimized within each RAM):
  RedundancyOnly              : C_pair = redundancy
  ClassRewardOnly[S]          : C_pair = -gamma * class_score S   (reward grouping S-pairs)
  ClassRewardMinusRedundancy[S]: C_pair = redundancy - gamma * class_score S

Class scores S: Candidate A (same-class co-activation), Candidate B (label-separation MI).
gamma in {0.5, 1.0, 2.0}. Solvers: SA-QUBO (dwave-neal) and feasible-space local search.

This reuses build_assignment_qubo / solve_local_search / within_ram_redundancy /
greedy_redundancy_mapping unchanged by passing C_pair as the pair-cost matrix. No claim of
general improvement or quantum advantage. src/qubo_wizard/ untouched.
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
from class_aware_scores import label_separation_pair_score, same_class_coactivation_score
from real_redundancy import bit_redundancy_matrix, fit_uniform_thermometer, apply_thermometer
from solve_assignment import (
    HAS_NEAL, check_constraints, decode_solution, random_feasible_assignment,
    solve_local_search, solve_sa, within_ram_redundancy,
)
from wisard_assignment_eval import MinimalWiSARD, assign_to_mapping, greedy_redundancy_mapping

T, A = 5, 5
N_RANDOM = 20
SPLIT_SEED = 42
TEST_SIZE, VAL_SIZE = 0.20, 0.20
SA_READS, SA_SWEEPS, SA_SEED = 150, 1500, 42
LAMBDA0 = 10.0
GAMMAS = [0.5, 1.0, 2.0]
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


def solve_sa_feasible(C_pair, d_eff, R, a, seed):
    """SA with penalty-escalation until feasible (start lambda=10). Returns (assign|None, lambda_used, feasible)."""
    if not HAS_NEAL:
        return None, None, False
    for lam in (LAMBDA0, 2 * LAMBDA0, 4 * LAMBDA0):
        Q = build_assignment_qubo(C_pair, d_eff, R, a, lambda_bit=lam, lambda_ram=lam)
        sample, _ = solve_sa(Q, d_eff * R, num_reads=SA_READS, num_sweeps=SA_SWEEPS, seed=seed)
        x, _ = decode_solution(sample, d_eff, R)
        if check_constraints(x, a)["feasible"]:
            return x.argmax(axis=1), lam, True
    return None, None, False


def main() -> None:
    t0 = time.perf_counter()
    X, y, ds_name, n_features = load_dataset()
    n_classes = int(len(np.unique(y)))

    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SIZE, random_state=SPLIT_SEED, stratify=y_tv)

    params = fit_uniform_thermometer(X_tr, T)
    Xtr_b = apply_thermometer(params, X_tr)
    Xte_b = apply_thermometer(params, X_te)
    d_eff = Xtr_b.shape[1]
    R = d_eff // A
    assert d_eff == R * A

    # matrices (train only)
    C_red, is_const = bit_redundancy_matrix(Xtr_b)
    S = {"A": same_class_coactivation_score(Xtr_b, y_tr),
         "B": label_separation_pair_score(Xtr_b, y_tr)}
    n_const = int(is_const.sum())

    def make_cpair(variant, sk, gamma):
        if variant == "RedundancyOnly":
            return C_red
        if variant == "ClassRewardOnly":
            return -gamma * S[sk]
        if variant == "ClassRewardMinusRedundancy":
            return C_red - gamma * S[sk]
        raise ValueError(variant)

    def metrics(assign):
        return dict(
            redundancy=round(within_ram_redundancy(assign, C_red, R), 4),
            classA=round(within_ram_redundancy(assign, S["A"], R), 4),
            classB=round(within_ram_redundancy(assign, S["B"], R), 4),
        )

    def eval_assign(assign):
        mapping = assign_to_mapping(assign, R, A)
        clf = MinimalWiSARD(mapping, n_classes).fit(Xtr_b, y_tr)
        return float(accuracy_score(y_te, clf.predict(Xte_b)))

    details = []
    mappings_json = {}

    # ---- Random baseline ----
    rand = []
    for s in range(N_RANDOM):
        assign = random_feasible_assignment(d_eff, R, A, np.random.default_rng(2000 + s))
        m = metrics(assign); acc = eval_assign(assign)
        rand.append(dict(strategy="Random", label=f"seed{s}", gamma=None, method="random",
                         accuracy=round(acc, 4), feasible=True, **m))
    details += rand
    ra = np.array([r["accuracy"] for r in rand])
    r_red = np.array([r["redundancy"] for r in rand])
    r_cA = np.array([r["classA"] for r in rand])
    r_cB = np.array([r["classB"] for r in rand])

    # ---- non-random strategies ----
    plan = [("RedundancyOnly", None, None)]
    for sk in ("A", "B"):
        plan.append(("ClassRewardOnly", sk, 1.0))
        for g in GAMMAS:
            plan.append(("ClassRewardMinusRedundancy", sk, g))

    for variant, sk, gamma in plan:
        Cp = make_cpair(variant, sk, gamma if gamma is not None else 1.0)
        label = variant + (f"[{sk}]" if sk else "") + (f"g{gamma}" if gamma is not None else "")
        # SA
        assign_sa, lam_used, feas = solve_sa_feasible(Cp, d_eff, R, A, SA_SEED)
        if feas:
            m = metrics(assign_sa); acc = eval_assign(assign_sa)
            details.append(dict(strategy=label, label="SA", gamma=gamma, method="SA",
                                accuracy=round(acc, 4), feasible=True, lam=lam_used, **m))
            mappings_json[label + "|SA"] = groups(assign_sa, R)
        else:
            details.append(dict(strategy=label, label="SA", gamma=gamma, method="SA",
                                accuracy=None, feasible=False, lam=None,
                                redundancy=None, classA=None, classB=None))
        # LS
        assign_ls, _ = solve_local_search(Cp, d_eff, R, A, np.random.default_rng(SA_SEED + 1),
                                          restarts=12, iters=3000)
        m = metrics(assign_ls); acc = eval_assign(assign_ls)
        details.append(dict(strategy=label, label="LS", gamma=gamma, method="LS",
                            accuracy=round(acc, 4), feasible=True, lam=None, **m))
        mappings_json[label + "|LS"] = groups(assign_ls, R)

    # ---- greedy class-aware baseline ----
    gr_assign = greedy_redundancy_mapping(make_cpair("ClassRewardMinusRedundancy", "A", 1.0),
                                          d_eff, R, A)
    m = metrics(gr_assign); acc = eval_assign(gr_assign)
    details.append(dict(strategy="Greedy-ClassMinusRed[A]g1.0", label="greedy", gamma=1.0,
                        method="greedy", accuracy=round(acc, 4), feasible=True, lam=None, **m))
    mappings_json["Greedy-ClassMinusRed[A]g1.0"] = groups(gr_assign, R)

    total_time = time.perf_counter() - t0

    # ---- correlations across all feasible evaluated mappings ----
    feas_rows = [d for d in details if d["accuracy"] is not None]
    acc_all = np.array([d["accuracy"] for d in feas_rows])
    corr_red = _corr(acc_all, np.array([d["redundancy"] for d in feas_rows]))
    corr_cA = _corr(acc_all, np.array([d["classA"] for d in feas_rows]))
    corr_cB = _corr(acc_all, np.array([d["classB"] for d in feas_rows]))

    # ---- class-aware best vs random ----
    class_rows = [d for d in feas_rows if d["strategy"].startswith(("ClassReward", "Greedy"))]
    class_best = max((d["accuracy"] for d in class_rows), default=None)
    any_beat_mean = any(d["accuracy"] > ra.mean() for d in class_rows)
    any_beat_best = any(d["accuracy"] > ra.max() for d in class_rows)
    red_rows = [d for d in feas_rows if d["strategy"] == "RedundancyOnly"]
    red_best = max((d["accuracy"] for d in red_rows), default=None)

    (HERE / "results" / "class_aware_assignment_mappings.json").write_text(
        json.dumps(mappings_json, indent=2))
    write_outputs(details, ds_name, n_features, dict(train=len(y_tr), val=len(y_val), test=len(y_te)),
                  d_eff, R, n_const, ra, r_red, r_cA, r_cB,
                  corr_red, corr_cA, corr_cB, class_best, red_best,
                  any_beat_mean, any_beat_best, total_time)

    # console
    print(f"dataset={ds_name} split={len(y_tr)}/{len(y_val)}/{len(y_te)} d_eff={d_eff} R={R} a={A} const={n_const}")
    print(f"Random(n={N_RANDOM}) acc mean={ra.mean():.4f} std={ra.std():.4f} best={ra.max():.4f} worst={ra.min():.4f}")
    for d in feas_rows:
        if d["strategy"] != "Random":
            print(f"  {d['strategy']:34s} {d['method']:6s} acc={d['accuracy']:.4f} "
                  f"red={d['redundancy']:.2f} cA={d['classA']:.2f} cB={d['classB']:.2f}")
    print(f"corr(acc, redundancy)={corr_red:+.3f}  corr(acc, classA)={corr_cA:+.3f}  "
          f"corr(acc, classB)={corr_cB:+.3f}")
    print(f"class-aware best acc={class_best} (random mean={ra.mean():.4f} best={ra.max():.4f}) "
          f"| any>mean={any_beat_mean} any>best={any_beat_best}")
    print(f"runtime {total_time:.1f}s")


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(b) > 0 else float("nan")


def groups(assign, R):
    return [sorted(int(x) for x in np.where(assign == r)[0]) for r in range(R)]


def write_outputs(details, ds_name, n_features, split, d_eff, R, n_const,
                  ra, r_red, r_cA, r_cB, corr_red, corr_cA, corr_cB,
                  class_best, red_best, any_beat_mean, any_beat_best, total_time):
    res = HERE / "results"
    cols = ["strategy", "label", "method", "gamma", "accuracy", "feasible",
            "redundancy", "classA", "classB", "lam"]
    with (res / "class_aware_assignment_eval_details.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(details)

    # summary: one row per strategy (aggregating SA/LS) + Random aggregate
    fam = {}
    for d in details:
        if d["strategy"] == "Random":
            continue
        fam.setdefault(d["strategy"], []).append(d)
    summ = [dict(strategy="Random", n=len(ra), acc_mean=round(ra.mean(), 4),
                 acc_std=round(ra.std(), 4), acc_best=round(ra.max(), 4),
                 acc_worst=round(ra.min(), 4), red_mean=round(r_red.mean(), 4),
                 red_best=round(r_red.min(), 4), classA_mean=round(r_cA.mean(), 4),
                 classB_mean=round(r_cB.mean(), 4))]
    for name, rows in fam.items():
        accs = [r["accuracy"] for r in rows if r["accuracy"] is not None]
        summ.append(dict(strategy=name, n=len(rows),
                         acc_mean=(round(np.mean(accs), 4) if accs else None),
                         acc_std=(round(np.std(accs), 4) if accs else None),
                         acc_best=(round(np.max(accs), 4) if accs else None),
                         acc_worst=(round(np.min(accs), 4) if accs else None),
                         red_mean=None, red_best=None, classA_mean=None, classB_mean=None))
    with (res / "class_aware_assignment_eval_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader(); w.writerows(summ)

    write_report(details, ds_name, n_features, split, d_eff, R, n_const, ra, r_red, r_cA, r_cB,
                 corr_red, corr_cA, corr_cB, class_best, red_best,
                 any_beat_mean, any_beat_best, total_time)


def write_report(details, ds_name, n_features, split, d_eff, R, n_const, ra, r_red, r_cA, r_cB,
                 corr_red, corr_cA, corr_cB, class_best, red_best,
                 any_beat_mean, any_beat_best, total_time):
    L = []
    L.append("# Class-Aware Bit-to-RAM Assignment — Step 4 Report")
    L.append("")
    L.append("**Follow-up to the Step-3 negative result.** In Step 3, minimizing within-RAM "
             "*redundancy* reduced the redundancy objective but did **not** improve WiSARD "
             "test accuracy over random mappings, and redundancy did not correlate with "
             "accuracy. Step 4 tests **supervised, class-aware** assignment objectives on "
             "the same setup. No general-improvement, quantum-advantage, or hardware claim "
             "is made.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- dataset: **{ds_name}** ({n_features} raw features)")
    L.append(f"- split (stratified, seed {SPLIT_SEED}): train {split['train']} / val "
             f"{split['val']} / test {split['test']} (same as Step 3; val held out, unused)")
    L.append(f"- encoding: uniform thermometer T={T}; d_eff={d_eff}; a={A}; R={R}; "
             f"constant bits={n_const}")
    L.append("- WiSARD: binary response (no count, no bleaching); identical mapping across "
             "classes; same split/encoding/R/a/inference rule for every strategy")
    L.append("")
    L.append("## Class-aware scores implemented")
    L.append("")
    L.append("- **Candidate A** — same-class co-activation discriminability: "
             "`S_A[i,k] = mean_c |P(x_i=1,x_k=1|y=c) - P(x_i=1,x_k=1|y!=c)|`.")
    L.append("- **Candidate B** — label-separation mutual information of the 2-bit pattern "
             "`p = 2*x_i + x_k`: `S_B[i,k] = MI(p; y)` (bincount MI, equal to "
             "`sklearn.metrics.mutual_info_score`).")
    L.append("Both symmetric, zero diagonal, normalized to [0,1].")
    L.append("")
    L.append(f"- gamma values tested: {GAMMAS} (objective `C_pair = redundancy - gamma*S`, "
             "or `-gamma*S` for ClassRewardOnly).")
    L.append("")
    L.append("## Results (test accuracy; within-RAM scores)")
    L.append("")
    L.append(f"Random (n={N_RANDOM}): accuracy mean **{ra.mean():.4f}**, std {ra.std():.4f}, "
             f"best {ra.max():.4f}, worst {ra.min():.4f}; within-RAM redundancy mean "
             f"{r_red.mean():.2f} (best {r_red.min():.2f}); classA mean {r_cA.mean():.2f}; "
             f"classB mean {r_cB.mean():.2f}.")
    L.append("")
    L.append("| Strategy | method | accuracy | within-RAM red | within-RAM cA | within-RAM cB | feasible |")
    L.append("|---|---|--:|--:|--:|--:|:--:|")
    for d in details:
        if d["strategy"] == "Random":
            continue
        acc = "INFEASIBLE" if d["accuracy"] is None else f"{d['accuracy']:.4f}"
        red = "" if d["redundancy"] is None else f"{d['redundancy']:.2f}"
        cA = "" if d["classA"] is None else f"{d['classA']:.2f}"
        cB = "" if d["classB"] is None else f"{d['classB']:.2f}"
        L.append(f"| {d['strategy']} | {d['method']} | {acc} | {red} | {cA} | {cB} | {d['feasible']} |")
    L.append("")
    L.append("## Correlation with accuracy (across all feasible mappings)")
    L.append("")
    L.append(f"- corr(accuracy, within-RAM **redundancy**) = **{corr_red:+.3f}** "
             "(expected negative if lower redundancy helps)")
    L.append(f"- corr(accuracy, within-RAM **classA** score) = **{corr_cA:+.3f}** "
             "(expected positive if class-aware grouping helps)")
    L.append(f"- corr(accuracy, within-RAM **classB** score) = **{corr_cB:+.3f}** "
             "(expected positive)")
    L.append("")
    L.append("## Interpretation (cautious)")
    L.append("")
    # class-aware correlate better than redundancy?
    best_class_corr = max(abs(corr_cA) if not np.isnan(corr_cA) else 0,
                          abs(corr_cB) if not np.isnan(corr_cB) else 0)
    red_abs = abs(corr_red) if not np.isnan(corr_red) else 0
    cA_dir_ok = (not np.isnan(corr_cA)) and corr_cA > 0
    cB_dir_ok = (not np.isnan(corr_cB)) and corr_cB > 0
    if best_class_corr > red_abs + 0.1 and (cA_dir_ok or cB_dir_ok):
        L.append("- At least one class-aware score correlates **more strongly** with accuracy "
                 "than raw redundancy, and in the expected (positive) direction — the "
                 "supervised signal tracks accuracy better than the unsupervised redundancy "
                 "objective did in Step 3.")
    elif best_class_corr > red_abs:
        L.append("- The class-aware scores correlate somewhat more with accuracy than raw "
                 "redundancy, but weakly; the evidence is suggestive, not decisive.")
    else:
        L.append("- The class-aware scores do **not** correlate with accuracy more than raw "
                 "redundancy in this setting; neither the unsupervised nor the supervised "
                 "pairwise score is a strong proxy for accuracy here.")
    if any_beat_best:
        L.append(f"- At least one class-aware mapping **exceeds the random best** "
                 f"(class-aware best {class_best:.4f} vs random best {ra.max():.4f}).")
    elif any_beat_mean:
        L.append(f"- At least one class-aware mapping **exceeds the random mean** "
                 f"(class-aware best {class_best:.4f} vs random mean {ra.mean():.4f}) but not "
                 "the random best; within the random spread.")
    else:
        L.append(f"- No class-aware mapping exceeds even the random mean "
                 f"(class-aware best {class_best} vs random mean {ra.mean():.4f}); the "
                 "class-aware objectives do not improve accuracy over random here.")
    if red_best is not None:
        L.append(f"- For reference, the redundancy-only strategy's best accuracy was "
                 f"{red_best:.4f} (Step-3-style objective).")
    L.append("")
    L.append("**Comparison with Step 3:** Step 3 (redundancy-only) reduced redundancy but "
             "did not improve accuracy (redundancy--accuracy correlation ~0). Step 4 adds "
             "supervised class-aware objectives; the table and correlations above show "
             "whether the supervised signal does better. Any positive finding here is "
             "limited to this single dataset/setting and small number of mappings.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- One dataset (PenDigits), one setting (T=5, d_eff=80, a=5, R=16), few mappings.")
    L.append("- Pairwise scores are proxies; grouping high-pair-score bits does not directly "
             "optimize accuracy, and pair scores ignore higher-order (a-tuple) interactions.")
    L.append("- Classical SA only (with penalty escalation for feasibility); no quantum hardware.")
    L.append("- gamma and penalties lightly explored; no per-dataset tuning.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("If a class-aware objective shows a real (positive-direction, above-random) "
             "signal, test its robustness across seeds, more tabular datasets, and (T,a,R) "
             "settings, and consider a proper accuracy-guided or a-tuple-aware criterion. If "
             "not, the pairwise-objective route (redundancy or class-aware) is likely "
             "insufficient, and a direct accuracy-driven assignment search (or abandoning "
             "the assignment-QUBO direction) should be considered. Keep instances small "
             "enough for SA and exact verification.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Total runtime {total_time:.1f}s. "
             "Class-aware objective study; classical SA only; `src/qubo_wizard/` untouched; "
             "no quantum-advantage or general-superiority claim.*")
    (HERE / "results" / "class_aware_assignment_eval_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
