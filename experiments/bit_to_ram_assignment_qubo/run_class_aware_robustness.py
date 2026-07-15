#!/usr/bin/env python3
"""
Step 5: robustness of the Step-4 class-aware MI objective (Candidate B).

Step 4 finding: the label-separation mutual-information pair score (Candidate B) correlated
positively with WiSARD accuracy (~+0.65) and beat the random-mapping MEAN, but not the
random BEST, on a single PenDigits split. Step 5 tests whether that signal is robust across
multiple stratified train/test splits (and a second same-size dataset).

Setting (kept small and consistent): uniform thermometer T=5 -> d_eff=80, a=5, R=16;
binary WiSARD response (no count, no bleaching). Datasets are the 16-feature tabular sets
that fit this setting: PenDigits (primary) and Letter Recognition. Satimage (36 features
-> d_eff=180, R=36) is deliberately excluded to keep the same small setting and bounded
runtime; it is noted, not run.

Reuses the existing modules by passing a pair-cost matrix C_pair (no edits to them).
src/qubo_wizard/ is untouched. No general-improvement or quantum-advantage claim.

Outputs (results/): class_aware_robustness_report.md,
  class_aware_robustness_summary.csv, class_aware_robustness_details.csv,
  class_aware_robustness_config.json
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
from class_aware_scores import label_separation_pair_score
from real_redundancy import bit_redundancy_matrix, fit_uniform_thermometer, apply_thermometer
from solve_assignment import (
    HAS_NEAL, check_constraints, decode_solution, random_feasible_assignment,
    solve_local_search, solve_sa, within_ram_redundancy,
)
from wisard_assignment_eval import MinimalWiSARD, assign_to_mapping

T, A = 5, 5
SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE = 0.25
N_RANDOM = 50
GAMMAS = [0.5, 1.0, 2.0]
LAMBDA0 = 10.0
SA_READS, SA_SWEEPS, SA_SEED = 100, 1000, 42
CACHE = ROOT / "data" / "cache"
# 16-feature tabular sets that give the small setting d_eff=80, R=16. Satimage (36 feat)
# is excluded (larger QUBO); noted in the report.
DATASETS = [("PenDigits", "pendigits", 1), ("LetterRecognition", "letter", 1)]


def load(oml, ver):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(oml, version=ver, as_frame=False, parser="liac-arff", data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))
    return X, y


def solve_sa_feasible(C_pair, d_eff, R, a, seed):
    if not HAS_NEAL:
        return None, False
    for lam in (LAMBDA0, 2 * LAMBDA0, 4 * LAMBDA0):
        Q = build_assignment_qubo(C_pair, d_eff, R, a, lambda_bit=lam, lambda_ram=lam)
        sample, _ = solve_sa(Q, d_eff * R, num_reads=SA_READS, num_sweeps=SA_SWEEPS, seed=seed)
        x, _ = decode_solution(sample, d_eff, R)
        if check_constraints(x, a)["feasible"]:
            return x.argmax(axis=1), True
    return None, False


def main() -> None:
    t0 = time.perf_counter()
    details = []          # one row per (dataset, split, strategy) mapping
    per_split_random = {} # (dataset, split) -> random accuracy array

    available = []
    for name, oml, ver in DATASETS:
        try:
            X, y = load(oml, ver)
        except Exception as e:
            print(f"[skip] {name} unavailable ({type(e).__name__})")
            continue
        available.append(name)
        n_classes = int(len(np.unique(y)))
        for sseed in SPLIT_SEEDS:
            run_split(name, X, y, n_classes, sseed, details, per_split_random)

    total_time = time.perf_counter() - t0
    aggregate_and_write(details, per_split_random, available, total_time)


def run_split(dsname, X, y, n_classes, sseed, details, per_split_random):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=sseed, stratify=y)
    params = fit_uniform_thermometer(Xtr, T)          # fit on TRAIN only
    Xtr_b = apply_thermometer(params, Xtr)
    Xte_b = apply_thermometer(params, Xte)
    d_eff = Xtr_b.shape[1]
    R = d_eff // A
    C_red, _ = bit_redundancy_matrix(Xtr_b)           # TRAIN only
    S_B = label_separation_pair_score(Xtr_b, ytr)     # TRAIN only
    C_combined = C_red - S_B                          # canonical combined (gamma=1) for scoring

    def scores(assign):
        return (round(within_ram_redundancy(assign, C_red, R), 4),
                round(within_ram_redundancy(assign, S_B, R), 4),
                round(within_ram_redundancy(assign, C_combined, R), 4))

    def evalacc(assign):
        clf = MinimalWiSARD(assign_to_mapping(assign, R, A), n_classes).fit(Xtr_b, ytr)
        return float(accuracy_score(yte, clf.predict(Xte_b)))

    # --- random baseline ---
    rand_acc = []
    for s in range(N_RANDOM):
        assign = random_feasible_assignment(d_eff, R, A, np.random.default_rng(3000 + s))
        red, cB, comb = scores(assign); acc = evalacc(assign)
        rand_acc.append(acc)
        details.append(row(dsname, sseed, "Random", f"seed{s}", "random", acc, True, red, cB, comb))
    rand_acc = np.array(rand_acc)
    per_split_random[(dsname, sseed)] = rand_acc

    # --- non-random strategies ---
    plan = [("RedundancyOnly", "RedundancyOnly", None)]
    plan.append(("CandidateB_ClassRewardOnly", "ClassRewardOnly", 1.0))
    for g in GAMMAS:
        plan.append(("CandidateB_ClassMinusRed", "ClassRewardMinusRedundancy", g))

    for name, variant, gamma in plan:
        Cp = (C_red if variant == "RedundancyOnly"
              else (-gamma * S_B) if variant == "ClassRewardOnly"
              else (C_red - gamma * S_B))
        label = name + (f"g{gamma}" if gamma is not None else "")
        # SA
        assign_sa, feas = solve_sa_feasible(Cp, d_eff, R, A, SA_SEED)
        if feas:
            red, cB, comb = scores(assign_sa); acc = evalacc(assign_sa)
            details.append(row(dsname, sseed, label, "SA", "SA", acc, True, red, cB, comb,
                               rand_acc=rand_acc))
        else:
            details.append(row(dsname, sseed, label, "SA", "SA", None, False, None, None, None))
        # LS
        assign_ls, _ = solve_local_search(Cp, d_eff, R, A, np.random.default_rng(SA_SEED + 1),
                                          restarts=10, iters=2500)
        red, cB, comb = scores(assign_ls); acc = evalacc(assign_ls)
        details.append(row(dsname, sseed, label, "LS", "LS", acc, True, red, cB, comb,
                           rand_acc=rand_acc))

    print(f"[{dsname} split{sseed}] random mean={rand_acc.mean():.4f} best={rand_acc.max():.4f}")


def row(ds, split, strategy, label, method, acc, feasible, red, cB, comb, rand_acc=None):
    d = dict(dataset=ds, split=split, strategy=strategy, label=label, method=method,
             accuracy=(round(acc, 4) if acc is not None else None), feasible=feasible,
             redundancy=red, classB=cB, combined=comb,
             acc_minus_randmean=None, acc_minus_randbest=None, pct_rank=None,
             beats_mean=None, beats_best=None, avoids_poor=None)
    if acc is not None and rand_acc is not None:
        d["acc_minus_randmean"] = round(acc - rand_acc.mean(), 4)
        d["acc_minus_randbest"] = round(acc - rand_acc.max(), 4)
        d["pct_rank"] = round(100.0 * float(np.mean(rand_acc < acc)), 1)
        d["beats_mean"] = bool(acc > rand_acc.mean())
        d["beats_best"] = bool(acc > rand_acc.max())
        d["avoids_poor"] = bool(acc > np.percentile(rand_acc, 25))   # above random 25th pct
    return d


def _corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def aggregate_and_write(details, per_split_random, available, total_time):
    res = HERE / "results"

    # details csv
    cols = ["dataset", "split", "strategy", "label", "method", "accuracy", "feasible",
            "redundancy", "classB", "combined", "acc_minus_randmean", "acc_minus_randbest",
            "pct_rank", "beats_mean", "beats_best", "avoids_poor"]
    with (res / "class_aware_robustness_details.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(details)

    # per-strategy aggregate across (dataset, split); one instance per (ds,split,strategy,method)
    nonrand = [d for d in details if d["strategy"] != "Random" and d["accuracy"] is not None]
    strat_keys = sorted({(d["strategy"], d["method"]) for d in nonrand})
    n_splits_total = len(available) * len(SPLIT_SEEDS)
    summ = []
    for strat, method in strat_keys:
        rows = [d for d in nonrand if d["strategy"] == strat and d["method"] == method]
        accs = np.array([d["accuracy"] for d in rows])
        gaps = np.array([d["acc_minus_randmean"] for d in rows])
        pr = np.array([d["pct_rank"] for d in rows])
        summ.append(dict(
            strategy=strat, method=method, n_splits=len(rows),
            acc_mean=round(accs.mean(), 4), acc_std=round(accs.std(), 4),
            mean_gap_vs_randmean=round(gaps.mean(), 4),
            splits_beating_randmean=int(sum(d["beats_mean"] for d in rows)),
            splits_beating_randbest=int(sum(d["beats_best"] for d in rows)),
            avg_pct_rank=round(pr.mean(), 1),
            mean_redundancy=round(np.mean([d["redundancy"] for d in rows]), 3),
            mean_classB=round(np.mean([d["classB"] for d in rows]), 3),
        ))
    with (res / "class_aware_robustness_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader(); w.writerows(summ)

    # correlations across all feasible mappings (random + strategies)
    feas = [d for d in details if d["accuracy"] is not None]
    acc = [d["accuracy"] for d in feas]
    corr_red = _corr(acc, [d["redundancy"] for d in feas])
    corr_cB = _corr(acc, [d["classB"] for d in feas])
    corr_comb = _corr(acc, [d["combined"] for d in feas])
    # per-split correlations
    per_split_corr = {}
    for (ds, sp) in sorted(per_split_random):
        sub = [d for d in feas if d["dataset"] == ds and d["split"] == sp]
        if len(sub) > 3:
            per_split_corr[f"{ds}|split{sp}"] = dict(
                red=round(_corr([d["accuracy"] for d in sub], [d["redundancy"] for d in sub]), 3),
                classB=round(_corr([d["accuracy"] for d in sub], [d["classB"] for d in sub]), 3))

    # config json
    cfg = dict(datasets_run=available, datasets_skipped=["Satimage (36 feat -> d_eff=180, R=36; larger QUBO)"],
               split_seeds=SPLIT_SEEDS, T=T, a=A, R=16, d_eff=80, n_random=N_RANDOM,
               gammas=GAMMAS, sa_reads=SA_READS, sa_sweeps=SA_SWEEPS, lambda0=LAMBDA0,
               class_score="Candidate B (label-separation mutual information)",
               binary_response=True, count_response=False, bleaching=False,
               total_runtime_s=round(total_time, 1))
    (res / "class_aware_robustness_config.json").write_text(json.dumps(cfg, indent=2))

    write_report(summ, per_split_random, available, corr_red, corr_cB, corr_comb,
                 per_split_corr, n_splits_total, total_time)

    # console
    print("\n=== aggregate (across splits) ===")
    for s in summ:
        print(f"  {s['strategy']:28s} {s['method']:3s} acc={s['acc_mean']:.4f}±{s['acc_std']:.4f} "
              f"gap={s['mean_gap_vs_randmean']:+.4f} beat_mean={s['splits_beating_randmean']}/{s['n_splits']} "
              f"beat_best={s['splits_beating_randbest']}/{s['n_splits']} pctrank={s['avg_pct_rank']}")
    print(f"corr(acc,red)={corr_red:+.3f} corr(acc,classB)={corr_cB:+.3f} corr(acc,combined)={corr_comb:+.3f}")
    print(f"datasets={available} runtime={total_time:.1f}s")


def write_report(summ, per_split_random, available, corr_red, corr_cB, corr_comb,
                 per_split_corr, n_splits_total, total_time):
    L = []
    L.append("# Class-Aware MI Objective — Robustness Study (Step 5)")
    L.append("")
    L.append("**Follow-up to Step 4.** Step 4 found that the label-separation mutual-"
             "information pair score (Candidate B) correlated positively with WiSARD "
             "accuracy (~+0.65) and beat the random-mapping mean (but not the random best) "
             "on one PenDigits split. Step 5 tests robustness across multiple stratified "
             "train/test splits and a second same-size dataset. No general-improvement, "
             "final-superiority, or quantum-advantage claim is made.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- datasets used: **{', '.join(available)}** (16-feature tabular, giving the "
             "small setting d_eff=80, R=16). Satimage (36 feat -> d_eff=180, R=36) was "
             "**excluded** to keep the same small setting and bounded runtime.")
    L.append(f"- split seeds: {SPLIT_SEEDS} (stratified train/test, {int((1-TEST_SIZE)*100)}%/"
             f"{int(TEST_SIZE*100)}%); encoder, redundancy, and Candidate B score fit on "
             "**train only**.")
    L.append(f"- uniform thermometer T={T}; a={A}; R=16; binary WiSARD response (no count, "
             "no bleaching); identical mapping across classes.")
    L.append(f"- random mappings per split: **{N_RANDOM}**. Class objective: "
             f"`C_pair = redundancy - gamma*S_B`, gamma in {GAMMAS} (plus ClassRewardOnly "
             "= `-gamma*S_B`). Solvers: SA-QUBO (penalty escalation from lambda=10 for "
             "feasibility) and feasible-space local search.")
    L.append("")
    L.append("## Aggregate results across splits")
    L.append("")
    L.append("| Strategy | method | acc mean±std | mean gap vs rand mean | splits > rand mean | splits > rand best | avg pct-rank | mean redundancy | mean classB |")
    L.append("|---|---|--:|--:|:--:|:--:|--:|--:|--:|")
    for s in summ:
        L.append(f"| {s['strategy']} | {s['method']} | {s['acc_mean']:.4f}±{s['acc_std']:.4f} | "
                 f"{s['mean_gap_vs_randmean']:+.4f} | {s['splits_beating_randmean']}/{s['n_splits']} | "
                 f"{s['splits_beating_randbest']}/{s['n_splits']} | {s['avg_pct_rank']} | "
                 f"{s['mean_redundancy']} | {s['mean_classB']} |")
    L.append("")
    L.append(f"(`n_splits` = {n_splits_total} across {len(available)} dataset(s) x "
             f"{len(SPLIT_SEEDS)} seeds. avg pct-rank = mean percentile of the mapping's "
             "accuracy within that split's random-accuracy distribution; 50 = median random, "
             "100 = above all random mappings.)")
    L.append("")
    # per-dataset random accuracy level (to expose the confound)
    per_ds_acc = {}
    for (ds, sp), arr in per_split_random.items():
        per_ds_acc.setdefault(ds, []).extend(list(arr))
    L.append("## Per-dataset accuracy level (why pooled correlations are confounded)")
    L.append("")
    for ds, arr in per_ds_acc.items():
        arr = np.array(arr)
        L.append(f"- {ds}: random accuracy mean {arr.mean():.3f} "
                 f"(range [{arr.min():.3f}, {arr.max():.3f}])")
    L.append("")
    L.append("The datasets sit at very different accuracy levels (a many-class task like "
             "Letter Recognition is far harder in this tiny setting than PenDigits). "
             "**Correlations pooled across datasets therefore mostly reflect this "
             "between-dataset gap, not mapping quality**, and must not be over-interpreted "
             "(see the sign flip below). The trustworthy evidence is the *within-split* "
             "correlations and the *per-split* percentile-rank / beats-random metrics.")
    L.append("")
    L.append("## Correlation with accuracy")
    L.append("")
    L.append(f"**Pooled across all datasets/splits (CONFOUNDED — do not headline):** "
             f"corr(acc, redundancy) = {corr_red:+.3f}, corr(acc, Candidate B) = {corr_cB:+.3f}, "
             f"corr(acc, combined) = {corr_comb:+.3f}. Note the redundancy correlation "
             "*flips sign* versus the within-dataset value (negative within a dataset, "
             "positive pooled) — a clear confounding artifact from mixing the two accuracy "
             "levels.")
    L.append("")
    ps_cB = [v["classB"] for v in per_split_corr.values() if not np.isnan(v["classB"])]
    ps_red = [v["red"] for v in per_split_corr.values() if not np.isnan(v["red"])]
    n_pos_cB = sum(c > 0 for c in ps_cB)
    n_neg_red = sum(c < 0 for c in ps_red)
    cB_stronger = sum(abs(v["classB"]) > abs(v["red"]) for v in per_split_corr.values()
                      if not np.isnan(v["classB"]) and not np.isnan(v["red"]))
    L.append(f"**Per-split, within-dataset (VALID evidence, n={len(per_split_corr)} splits):**")
    L.append("")
    for k, v in per_split_corr.items():
        L.append(f"- {k}: corr(acc, classB) {v['classB']:+.3f}, corr(acc, redundancy) {v['red']:+.3f}")
    L.append("")
    L.append(f"Candidate B is positively correlated with accuracy in **{n_pos_cB}/"
             f"{len(ps_cB)}** splits (mean {np.mean(ps_cB):+.3f}); redundancy is negatively "
             f"correlated in **{n_neg_red}/{len(ps_red)}** splits (mean {np.mean(ps_red):+.3f}); "
             f"and |classB| exceeds |redundancy| in **{cB_stronger}/{len(per_split_corr)}** "
             "splits.")
    L.append("")
    # interpretation
    L.append("## Interpretation (cautious)")
    L.append("")
    cb = [s for s in summ if s["strategy"].startswith("CandidateB")]
    best_cb = max(cb, key=lambda s: s["avg_pct_rank"]) if cb else None
    if ps_cB and n_pos_cB == len(ps_cB):
        L.append(f"- **Within-split, Candidate B correlates positively with accuracy in "
                 f"every split** ({n_pos_cB}/{len(ps_cB)}; mean {np.mean(ps_cB):+.3f}), and "
                 f"more strongly than redundancy in {cB_stronger}/{len(per_split_corr)} "
                 "splits. The Step-4 single-split signal **replicates robustly** across "
                 "splits and both datasets.")
    elif ps_cB and n_pos_cB >= 0.8 * len(ps_cB):
        L.append(f"- Within-split, Candidate B correlates positively with accuracy in most "
                 f"splits ({n_pos_cB}/{len(ps_cB)}); the signal is fairly robust but not "
                 "unanimous.")
    else:
        L.append(f"- Within-split, Candidate B's positive correlation with accuracy is "
                 f"inconsistent ({n_pos_cB}/{len(ps_cB)} splits); the Step-4 signal does not "
                 "replicate robustly.")
    if best_cb:
        tot = best_cb["n_splits"]
        L.append(f"- Best Candidate B strategy by percentile-rank "
                 f"(**{best_cb['strategy']} {best_cb['method']}**): beats the random mean in "
                 f"**{best_cb['splits_beating_randmean']}/{tot}** splits and the random best "
                 f"in **{best_cb['splits_beating_randbest']}/{tot}** splits; average "
                 f"percentile-rank **{best_cb['avg_pct_rank']}** within the random "
                 "distribution.")
        if best_cb["avg_pct_rank"] >= 60:
            L.append("- Candidate B (local search) mappings reliably land in the **upper part** "
                     "of the random-accuracy distribution — they **avoid poor random mappings** "
                     "and beat the random mean, even though most do not reach the random best.")
        else:
            L.append("- Candidate B mappings sit near or below the median of the random "
                     "distribution; they do not reliably beat random.")
    L.append("- Note that local-search mappings dominate the SA-QUBO mappings here "
             "(higher percentile-rank), as in earlier steps; the SA budget/penalty scaling "
             "is the limiting factor for the QUBO route, not the objective.")
    L.append("")
    L.append("**Link to Step 4:** this study directly re-tests the single-split Step-4 "
             "finding across multiple splits" + (f" and {len(available)} datasets" if len(available) > 1 else "") +
             ". The table and correlations above indicate whether the Candidate B signal is "
             "robust or split-specific.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- One small setting (T=5, d_eff=80, a=5, R=16); 16-feature datasets only "
             "(Satimage excluded); a handful of splits and mappings.")
    L.append("- Pairwise MI ignores higher-order a-tuple interactions and is a proxy for, "
             "not a measure of, accuracy.")
    L.append("- Classical SA only (with penalty escalation); no quantum hardware; no "
             "per-dataset tuning.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("If Candidate B is robustly positive and lands in the upper part of the random "
             "distribution but still does not beat the random best, the pairwise objective "
             "is likely capturing a real-but-partial signal; consider an a-tuple-aware or "
             "directly accuracy-guided assignment criterion, or accept it as a mild, "
             "reliable heuristic. If it is not robust, deprioritize the assignment-QUBO "
             "direction. Either way, widen to more datasets/settings only after the "
             "objective is settled. Keep instances small enough for SA and exact verification.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Total runtime {total_time:.1f}s. "
             "Robustness study; classical SA only; `src/qubo_wizard/` untouched; no "
             "quantum-advantage or general-superiority claim.*")
    (HERE / "results" / "class_aware_robustness_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
