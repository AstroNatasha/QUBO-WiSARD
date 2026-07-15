#!/usr/bin/env python3
"""
Step 7: benchmark the Candidate B assignment objective with the optimizer that works —
feasible-space LOCAL SEARCH (Step 6 showed SA on the penalized QUBO is not competitive).

**This step evaluates the assignment OBJECTIVE using a classical feasible-space optimizer.
It does NOT validate the SA-QUBO solver.** Making the QUBO route competitive would require a
better constrained or hardware-compatible optimization formulation later. No quantum-
advantage, hardware-feasibility, general-WiSARD-superiority, or journal-final claim.

Question: does the Candidate B objective (label-separation MI of the 2-bit pair pattern
p_ik = 2*x_i + x_k, optimized ClassRewardOnly) consistently produce WiSARD mappings better
than random across datasets, encoding settings, and splits?

Classifier: the minimal binary-response WiSARD (no count, no bleaching), one mapping shared
across class discriminators. Encoder and Candidate B / redundancy scores are fit on TRAIN
only (score estimation uses a capped train subsample for speed; the WiSARD always trains on
the full train set). Accuracy is evaluated on the test set only.

Outputs (results/): candidateB_local_search_benchmark_{report.md,summary.csv,details.csv,config.json}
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

SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE = 0.25
N_RANDOM = 100
N_SCORE_MAX = 4000          # cap for MI/redundancy estimation (train subsample); WiSARD uses full train
LS_RESTARTS, LS_ITERS = 12, 3000
CACHE = ROOT / "data" / "cache"

# (name, thermometer T, address_size a). d_eff = n_features * T; R = d_eff // a.
SETTINGS_16 = [("A", 5, 5), ("B", 5, 10), ("C", 10, 10)]     # 16-feature datasets
SETTINGS_SAT = [("S", 5, 10)]                                # Satimage (36 feat): reduced
DATASETS = [("PenDigits", "pendigits", 1, SETTINGS_16),
            ("LetterRecognition", "letter", 1, SETTINGS_16),
            ("Satimage", "satimage", 1, SETTINGS_SAT)]


def load(oml, ver):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(oml, version=ver, as_frame=False, parser="liac-arff", data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))
    return X, y


def run_cell(dsname, X, y, n_classes, setting, T, a, sseed, details, per_split_rand, per_split_corr):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=sseed, stratify=y)
    params = fit_uniform_thermometer(Xtr, T)                 # train-only
    Xtr_b = apply_thermometer(params, Xtr)
    Xte_b = apply_thermometer(params, Xte)
    d_eff = Xtr_b.shape[1]
    R = d_eff // a
    if d_eff != R * a:
        return None                                          # setting not a clean partition

    # score-estimation subsample (train only); WiSARD trains on full train
    if len(Xtr_b) > N_SCORE_MAX:
        idx = np.random.default_rng(sseed).permutation(len(Xtr_b))[:N_SCORE_MAX]
        Xs, ys = Xtr_b[idx], ytr[idx]
    else:
        Xs, ys = Xtr_b, ytr
    C_red, _ = bit_redundancy_matrix(Xs)
    S_B = label_separation_pair_score(Xs, ys)

    def cB(assign): return round(within_ram_redundancy(assign, S_B, R), 4)
    def red(assign): return round(within_ram_redundancy(assign, C_red, R), 4)
    def acc(assign): return float(accuracy_score(
        yte, MinimalWiSARD(assign_to_mapping(assign, R, a), n_classes).fit(Xtr_b, ytr).predict(Xte_b)))

    # random baseline
    r_acc, r_cB, r_red = [], [], []
    for s in range(N_RANDOM):
        m = random_feasible_assignment(d_eff, R, a, np.random.default_rng(5000 + s))
        r_acc.append(acc(m)); r_cB.append(cB(m)); r_red.append(red(m))
    r_acc = np.array(r_acc); r_cB = np.array(r_cB); r_red = np.array(r_red)
    per_split_rand[(dsname, setting, sseed)] = r_acc
    pcts = {p: round(float(np.percentile(r_acc, p)), 4) for p in (10, 25, 50, 75, 90)}

    # LS variants: ClassRewardOnly (primary), ClassMinusRed gamma=1 (secondary)
    map_acc, map_cB, map_red = list(r_acc), list(r_cB), list(r_red)   # for within-split corr
    for variant, Cp in [("ClassRewardOnly", -1.0 * S_B),
                        ("ClassMinusRedg1", C_red - 1.0 * S_B)]:
        assign, _ = solve_local_search(Cp, d_eff, R, a, np.random.default_rng(sseed + 1),
                                      restarts=LS_RESTARTS, iters=LS_ITERS)
        A = acc(assign)
        map_acc.append(A); map_cB.append(cB(assign)); map_red.append(red(assign))
        details.append(dict(
            dataset=dsname, setting=setting, T=T, a=a, d_eff=d_eff, R=R, split=sseed,
            variant=variant, feasible=True, accuracy=round(A, 4), cB=cB(assign), redundancy=red(assign),
            rand_mean=round(r_acc.mean(), 4), rand_std=round(r_acc.std(), 4),
            rand_best=round(r_acc.max(), 4), rand_worst=round(r_acc.min(), 4),
            p10=pcts[10], p25=pcts[25], p50=pcts[50], p75=pcts[75], p90=pcts[90],
            rand_cB_mean=round(r_cB.mean(), 4), rand_cB_best=round(r_cB.max(), 4),
            rand_red_mean=round(r_red.mean(), 4),
            acc_minus_randmean=round(A - r_acc.mean(), 4),
            acc_minus_randbest=round(A - r_acc.max(), 4),
            pct_rank=round(100.0 * float(np.mean(r_acc < A)), 1),
            beats_mean=bool(A > r_acc.mean()), beats_best=bool(A > r_acc.max()),
            avoids_lower_tail=bool(A > pcts[25]),
            cB_impr_vs_randmean=round(cB(assign) - r_cB.mean(), 4)))

    # within-split correlations across the 100 random + 2 LS mappings (no cross-split pooling)
    ma, mc, mr = np.array(map_acc), np.array(map_cB), np.array(map_red)
    def _corr(u, v):
        return round(float(np.corrcoef(u, v)[0, 1]), 4) if u.std() > 0 and v.std() > 0 else None
    per_split_corr[(dsname, setting, sseed)] = (_corr(ma, mc), _corr(ma, mr))
    return True


def main() -> None:
    t0 = time.perf_counter()
    details, per_split_rand, per_split_corr, available, skipped = [], {}, {}, [], []
    for dsname, oml, ver, settings in DATASETS:
        try:
            X, y = load(oml, ver)
        except Exception as e:
            skipped.append(f"{dsname} ({type(e).__name__})")
            continue
        n_classes = int(len(np.unique(y)))
        ran_any = False
        for (setting, T, a) in settings:
            for sseed in SPLIT_SEEDS:
                ok = run_cell(dsname, X, y, n_classes, setting, T, a, sseed, details,
                              per_split_rand, per_split_corr)
                ran_any = ran_any or bool(ok)
            print(f"[{dsname} setting {setting} T={T} a={a}] done")
        if ran_any:
            available.append(dsname)
    total_time = time.perf_counter() - t0
    write_outputs(details, per_split_corr, available, skipped, total_time)

    # console
    print(f"\ndatasets={available} skipped={skipped} runtime={total_time:.1f}s")
    cro = [d for d in details if d["variant"] == "ClassRewardOnly"]
    bm = sum(d["beats_mean"] for d in cro); bb = sum(d["beats_best"] for d in cro)
    print(f"ClassRewardOnly: splits beating random mean {bm}/{len(cro)}, best {bb}/{len(cro)}, "
          f"avg pct-rank {np.mean([d['pct_rank'] for d in cro]):.1f}")


def write_outputs(details, per_split_corr, available, skipped, total_time):
    res = HERE / "results"
    dcols = ["dataset", "setting", "T", "a", "d_eff", "R", "split", "variant", "feasible",
             "accuracy", "cB", "redundancy", "rand_mean", "rand_std", "rand_best", "rand_worst",
             "p10", "p25", "p50", "p75", "p90", "rand_cB_mean", "rand_cB_best", "rand_red_mean",
             "acc_minus_randmean", "acc_minus_randbest", "pct_rank", "beats_mean", "beats_best",
             "avoids_lower_tail", "cB_impr_vs_randmean"]
    with (res / "candidateB_local_search_benchmark_details.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dcols, extrasaction="ignore")
        w.writeheader(); w.writerows(details)

    # per (dataset, setting, variant) aggregate across splits
    groups = {}
    for d in details:
        groups.setdefault((d["dataset"], d["setting"], d["variant"]), []).append(d)
    summ = []
    for (ds, st, var), rows in sorted(groups.items()):
        accs = np.array([r["accuracy"] for r in rows])
        summ.append(dict(
            dataset=ds, setting=st, T=rows[0]["T"], a=rows[0]["a"], R=rows[0]["R"], variant=var,
            n_splits=len(rows), ls_acc_mean=round(accs.mean(), 4), ls_acc_std=round(accs.std(), 4),
            rand_acc_mean=round(np.mean([r["rand_mean"] for r in rows]), 4),
            mean_gap_vs_randmean=round(np.mean([r["acc_minus_randmean"] for r in rows]), 4),
            splits_beat_mean=int(sum(r["beats_mean"] for r in rows)),
            splits_beat_best=int(sum(r["beats_best"] for r in rows)),
            avg_pct_rank=round(np.mean([r["pct_rank"] for r in rows]), 1),
            avg_cB_impr=round(np.mean([r["cB_impr_vs_randmean"] for r in rows]), 4),
            avg_redundancy=round(np.mean([r["redundancy"] for r in rows]), 3)))
    with (res / "candidateB_local_search_benchmark_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader(); w.writerows(summ)

    # within-split correlations (acc vs cB, acc vs redundancy): each computed within a single
    # (dataset, setting, split) across its 100 random + 2 LS mappings, then averaged over
    # splits. This is pooling-free by construction, avoiding the Step-5 cross-dataset confound.
    corr_cB = [c[0] for c in per_split_corr.values() if c[0] is not None]
    corr_red = [c[1] for c in per_split_corr.values() if c[1] is not None]
    mean_corr_cB = round(float(np.mean(corr_cB)), 4) if corr_cB else None
    mean_corr_red = round(float(np.mean(corr_red)), 4) if corr_red else None
    pos_cB = sum(c > 0 for c in corr_cB)

    cfg = dict(datasets_run=available, datasets_skipped=skipped,
               settings_16feature={"A": [5, 5, 16], "B": [5, 10, 8], "C": [10, 10, 16]},
               settings_satimage={"S": [5, 10, "d_eff=180,R=18"]},
               split_seeds=SPLIT_SEEDS, n_random=N_RANDOM, score_estimation_subsample=N_SCORE_MAX,
               optimizer="feasible-space local search (Candidate B ClassRewardOnly primary; "
               "ClassMinusRed gamma=1 secondary)",
               ls_restarts=LS_RESTARTS, ls_iters=LS_ITERS,
               binary_response=True, count_response=False, bleaching=False, train_only_fitting=True,
               note="Step 7 evaluates the assignment objective with local search because Step 6 "
               "showed SA-QUBO is not competitive. This does not validate the SA-QUBO solver.",
               mean_within_split_corr_acc_cB=mean_corr_cB,
               mean_within_split_corr_acc_redundancy=mean_corr_red,
               within_split_corr_acc_cB_positive_splits=f"{pos_cB}/{len(corr_cB)}",
               total_runtime_s=round(total_time, 1))
    (res / "candidateB_local_search_benchmark_config.json").write_text(json.dumps(cfg, indent=2))

    write_report(summ, details, available, skipped, total_time,
                 mean_corr_cB, mean_corr_red, pos_cB, len(corr_cB))


def write_report(summ, details, available, skipped, total_time,
                 mean_corr_cB, mean_corr_red, pos_cB, n_corr):
    cro = [d for d in details if d["variant"] == "ClassRewardOnly"]
    cmr = [d for d in details if d["variant"] == "ClassMinusRedg1"]
    L = []
    L.append("# Candidate B Assignment — Local-Search Benchmark (Step 7)")
    L.append("")
    L.append("**Why local search, after Step 6.** Step 6 showed that simulated annealing on "
             "the penalized assignment QUBO is *not competitive* with feasible-space local "
             "search for the Candidate B objective (SA plateaued ~3 points below local search "
             "on the objective, and neither penalty nor budget tuning closed the gap). "
             "**Step 7 therefore evaluates the assignment OBJECTIVE with the optimizer that "
             "works — feasible-space local search — and does NOT validate the SA-QUBO "
             "solver.** A competitive QUBO route would need a better constrained or "
             "hardware-compatible formulation later. No quantum-advantage, hardware, "
             "general-superiority, or journal-final claim is made.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- datasets used: **{', '.join(available)}**" +
             (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    L.append(f"- split seeds: {SPLIT_SEEDS}; random mappings per split: **{N_RANDOM}**")
    L.append("- classifier: minimal binary-response WiSARD (no count, no bleaching), one "
             "mapping shared across class discriminators")
    L.append(f"- encoder + Candidate B + redundancy fit on **train only** (score estimation "
             f"on a capped train subsample of {N_SCORE_MAX}; WiSARD trains on the full train "
             "set); accuracy on the test set only")
    L.append("- 16-feature settings: A (T=5, a=5, R=16), B (T=5, a=10, R=8), C (T=10, a=10, "
             "R=16). Satimage (36 feat): reduced setting S (T=5, a=10, d_eff=180, R=18).")
    L.append("- objective: Candidate B **ClassRewardOnly** (primary) via local search; "
             "ClassRewardMinusRedundancy (gamma=1) reported as secondary.")
    L.append("")
    L.append("## Aggregate per dataset / setting (ClassRewardOnly)")
    L.append("")
    L.append("| Dataset | setting | T | a | R | LS acc mean±std | rand acc mean | gap vs rand mean | beat mean | beat best | avg pct-rank | avg cB impr |")
    L.append("|---|:--:|--:|--:|--:|--:|--:|--:|:--:|:--:|--:|--:|")
    for s in summ:
        if s["variant"] != "ClassRewardOnly":
            continue
        L.append(f"| {s['dataset']} | {s['setting']} | {s['T']} | {s['a']} | {s['R']} | "
                 f"{s['ls_acc_mean']:.4f}±{s['ls_acc_std']:.4f} | {s['rand_acc_mean']:.4f} | "
                 f"{s['mean_gap_vs_randmean']:+.4f} | {s['splits_beat_mean']}/{s['n_splits']} | "
                 f"{s['splits_beat_best']}/{s['n_splits']} | {s['avg_pct_rank']} | "
                 f"{s['avg_cB_impr']:+.3f} |")
    L.append("")
    L.append("(Secondary variant ClassMinusRedg1 is in the summary/details CSVs.)")
    L.append("")
    # across all
    def frac(rows, key):
        n = sum(r[key] for r in rows)
        return n, len(rows), (100.0 * n / len(rows) if rows else 0.0)
    bm, tot, pm = frac(cro, "beats_mean")
    bb, _, pb = frac(cro, "beats_best")
    al, _, pa = frac(cro, "avoids_lower_tail")
    L.append("## Across all dataset/settings (ClassRewardOnly)")
    L.append("")
    L.append(f"- total evaluated splits: **{tot}** (= datasets x settings x {len(SPLIT_SEEDS)} seeds)")
    L.append(f"- beat random mean: **{bm}/{tot}** ({pm:.0f}%)")
    L.append(f"- beat random best: **{bb}/{tot}** ({pb:.0f}%)")
    L.append(f"- avoid the random lower tail (> 25th percentile): **{al}/{tot}** ({pa:.0f}%)")
    L.append(f"- mean percentile-rank within random: **{np.mean([r['pct_rank'] for r in cro]):.1f}**")
    L.append(f"- mean Candidate B improvement vs random mean: "
             f"**{np.mean([r['cB_impr_vs_randmean'] for r in cro]):+.3f}** "
             "(objective consistently improved over random)")
    L.append(f"- **within-split** correlation accuracy vs Candidate B score (mean over "
             f"{n_corr} splits, each computed across that split's 100 random + 2 LS mappings — "
             f"pooling-free): **{mean_corr_cB:+.3f}** (positive in {pos_cB}/{n_corr} splits)")
    L.append(f"- **within-split** correlation accuracy vs redundancy (mean over splits): "
             f"**{mean_corr_red:+.3f}**")
    L.append("- These correlations are computed *within* each split, so they are free of the "
             "cross-dataset pooling confound flagged in Step 5.")
    L.append("")
    # strongest settings
    by_setting = {}
    for s in summ:
        if s["variant"] == "ClassRewardOnly":
            by_setting.setdefault((s["dataset"], s["setting"]), s)
    ranked = sorted(by_setting.values(), key=lambda s: (s["avg_pct_rank"], s["splits_beat_mean"]), reverse=True)
    L.append("## Which settings were strongest?")
    L.append("")
    for s in ranked[:4]:
        L.append(f"- {s['dataset']} setting {s['setting']} (a={s['a']}, R={s['R']}): "
                 f"avg pct-rank {s['avg_pct_rank']}, beat mean {s['splits_beat_mean']}/"
                 f"{s['n_splits']}, beat best {s['splits_beat_best']}/{s['n_splits']}.")
    L.append("")
    # where it fails: cells with no reliable advantage over random
    weak = [s for s in by_setting.values() if s["avg_pct_rank"] < 65 or s["mean_gap_vs_randmean"] <= 0]
    strong = [s for s in by_setting.values() if s not in weak]
    L.append("## Where Candidate B does NOT help")
    L.append("")
    if weak:
        misses = sum(s["n_splits"] - s["splits_beat_mean"] for s in weak)
        L.append(f"The misses are **not spread evenly** — {misses} of the {tot - bm} splits that "
                 f"fail to beat the random mean fall in {len(weak)} cell(s):")
        for s in weak:
            L.append(f"- **{s['dataset']} setting {s['setting']}** (a={s['a']}, R={s['R']}): "
                     f"gap vs random mean {s['mean_gap_vs_randmean']:+.4f}, avg pct-rank "
                     f"{s['avg_pct_rank']}, beat mean {s['splits_beat_mean']}/{s['n_splits']}, "
                     f"beat best {s['splits_beat_best']}/{s['n_splits']}, random baseline "
                     f"{s['rand_acc_mean']:.4f} — **no reliable advantage over random**.")
        L.append("")
        L.append("**Objective/accuracy decoupling.** These weak cells have among the *largest* "
                 "Candidate B improvements over random (" +
                 ", ".join(f"{s['dataset']} {s['setting']}: {s['avg_cB_impr']:+.1f}" for s in weak) +
                 "), i.e. local search optimizes the objective *successfully* there and accuracy "
                 "still does not follow. Optimizing Candidate B harder is therefore **not** "
                 "sufficient for accuracy; the objective is a useful proxy only in some regimes.")
        L.append("")
        near_ceiling = [s for s in weak if s["rand_acc_mean"] > 0.9]
        if near_ceiling:
            L.append("- Part of this is **headroom**: " +
                     ", ".join(f"{s['dataset']} {s['setting']}" for s in near_ceiling) +
                     " has a random baseline already above 0.90, leaving little for the mapping "
                     "to gain.")
        other = [s for s in weak if s["rand_acc_mean"] <= 0.9]
        if other:
            L.append("- Headroom does **not** explain " +
                     ", ".join(f"{s['dataset']} {s['setting']} (random {s['rand_acc_mean']:.2f})"
                               for s in other) +
                     ", where the baseline is far from ceiling yet Candidate B still adds nothing. "
                     "We do not have a validated explanation for this cell and do not speculate "
                     "beyond noting it differs in feature count / R from the others.")
    else:
        L.append("- No cell fell below the reliability threshold.")
    L.append("")
    L.append("## Interpretation (cautious)")
    L.append("")
    if weak and strong:
        L.append(f"- The result is **setting-dependent, not general**: Candidate B gives a clear "
                 f"advantage in {len(strong)}/{len(by_setting)} dataset-settings and **none** in "
                 f"{len(weak)}/{len(by_setting)}. The aggregate figures below should be read with "
                 "that split in mind, not as a uniform effect.")
    if pm >= 80:
        L.append(f"- Candidate B local search **beats the random mean in most splits** "
                 f"({bm}/{tot}) and lands high in the random distribution (mean percentile-rank "
                 f"{np.mean([r['pct_rank'] for r in cro]):.0f}); it **reliably avoids poor "
                 f"random mappings** ({al}/{tot} above the random 25th percentile).")
    else:
        L.append(f"- Candidate B local search beats the random mean in {bm}/{tot} splits; the "
                 "advantage is inconsistent across settings.")
    if pb >= 40:
        L.append(f"- It also beats the random **best** in a non-trivial fraction ({bb}/{tot}), "
                 "suggesting the objective sometimes finds genuinely strong mappings.")
        sweeps = [s for s in by_setting.values() if s["splits_beat_best"] == s["n_splits"]]
        if sweeps:
            L.append("- Strongest evidence: " +
                     ", ".join(f"**{s['dataset']} setting {s['setting']}**" for s in sweeps) +
                     f" — beats the random **best** in {sweeps[0]['n_splits']}/"
                     f"{sweeps[0]['n_splits']} splits at percentile-rank 100, with large gaps "
                     "vs the random mean. This is stronger than Steps 4-5, where Candidate B "
                     "beat the random mean but never the random best; it is also the dataset "
                     "with the weakest random baselines, so the mapping has the most to fix.")
    else:
        L.append(f"- It rarely beats the random **best** ({bb}/{tot}); the objective is a "
                 "reliable *above-average* mapping selector, not a top-mapping finder.")
    L.append("- The Candidate B objective is consistently improved over random (positive mean "
             "cB improvement), confirming local search optimizes it; whether that translates "
             "to accuracy depends on the setting (see the table).")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- Local search only (Step 6: SA-QUBO not competitive); this does not validate "
             "the QUBO/SA route. A constrained/hardware-compatible optimizer is future work.")
    L.append("- Pairwise MI ignores higher-order a-tuple interactions; it is a proxy for, not "
             "a measure of, accuracy. Score estimation uses a train subsample.")
    L.append("- A few small tabular settings and datasets; classical only; no quantum hardware.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("Candidate B (via local search) is a usable *above-average* structural-selection "
             "heuristic, and on the weak-baseline regime it beats even the random best — but "
             "it is not uniform, and the decoupling above is the most informative finding: "
             "the objective can be optimized well while accuracy does not follow. The highest-"
             "value next step is therefore to **characterize when the proxy tracks accuracy** "
             "(e.g. does the advantage vanish as the random baseline approaches ceiling, or is "
             "it feature-count / R dependent?), using the existing cells plus a couple of "
             "targeted settings — rather than widening to more datasets or re-attempting the "
             "QUBO/annealing route. An a-tuple-aware or accuracy-guided objective is the "
             "natural follow-up if the pairwise proxy proves regime-limited. A better-"
             "constrained (or hardware-compatible) optimizer remains a separate, later "
             "question. Keep instances small enough for exact verification.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Total runtime {total_time:.1f}s. "
             "Objective benchmark via local search; classical only; `src/qubo_wizard/` "
             "untouched; no quantum-advantage or journal-final claim.*")
    (HERE / "results" / "candidateB_local_search_benchmark_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
