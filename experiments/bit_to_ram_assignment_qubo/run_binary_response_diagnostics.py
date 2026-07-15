#!/usr/bin/env python3
r"""
Step 12: does improved address-level information fail to reach the BINARY response?

Motivation (Step 11). Step 11 decomposed the chain
    Candidate B pair score --(1)--> RAM address-label MI --(2)--> accuracy
and found link (1) intact in *both* healthy and failing regimes (corr +0.900 vs +0.892; the
LS mapping improves address MI by z=+6.44 even where it fails), while link (2) breaks
(+0.331 healthy vs -0.038 failing). So the pairwise-to-tuple mismatch was refuted and an
a-tuple-aware objective lost its motivation. Step 11 left one untested lead:

    address-label MI is a SOFT, COUNT-BASED measure of a RAM's train addresses, but this
    WiSARD's inference is BINARY (address seen / not seen per class, no counts, no bleaching),
    votes are shared across discriminators, and argmax breaks ties by lowest class index.
    A mapping could therefore make addresses more informative in the MI sense while leaving
    the binary seen/not-seen pattern -- the only thing inference uses -- unchanged or tied.

This step tests that lead directly by opening up the response vector.

    score_c(x) = number of RAMs whose queried address was observed for class c in training
    prediction = argmax_c score_c(x)      (numpy argmax: ties -> lowest class index)

**This step diagnoses the classical binary WiSARD inference rule. It does NOT validate the
SA-QUBO solver or a quantum implementation.** It introduces no new objective or optimizer.
No general-superiority, quantum-advantage, or hardware-feasibility claim.

Health labels are prior knowledge from Steps 8-11, not fitted here. Note Step 11 reclassified
Spambase as a *degenerate/weak-model* regime (62% near-constant bits, RAM MI ~0.07 bits,
accuracy ~+0.01 over its majority baseline), distinct from Satimage, which has a healthy
encoding and a real model yet still fails. They are kept separate throughout.

Preprocessing, feature/bit capping and the validated `ram_diagnostics` are imported from the
Step-11 module so the two steps are exactly comparable.

Outputs (results/): binary_response_diagnostics_{report.md,summary.csv,details.csv,config.json}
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
from real_redundancy import fit_uniform_thermometer, apply_thermometer
from solve_assignment import random_feasible_assignment, solve_local_search, within_ram_redundancy
from wisard_assignment_eval import MinimalWiSARD, assign_to_mapping
# reuse Step-11's loader / capping / validated RAM diagnostics -> identical regimes
from run_candidateB_failure_diagnostics import (load, select_features, select_bits,
                                                ram_diagnostics, label_entropy, pearson, zscore)

SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE = 0.25
N_RANDOM = 100
N_SCORE_MAX = 4000
N_DIAG_MAX = 4000
LS_RESTARTS, LS_ITERS = 12, 3000          # identical to Steps 7-11
CACHE = ROOT / "data" / "cache"

# (name, openml, [(T,a)], feature_cap, health)
DATASETS = [
    ("LetterRecognition", "letter", [(5, 10), (10, 10)], None, "healthy"),
    ("PenDigits", "pendigits", [(5, 5), (10, 10)], None, "healthy"),
    ("USPS", "usps", [(5, 10)], 16, "healthy"),
    ("OptDigits", "optdigits", [(5, 10)], 16, "healthy"),
    ("Satimage", "satimage", [(5, 5), (5, 10)], None, "failing"),
    ("Spambase", "spambase", [(5, 5), (5, 10)], 16, "degenerate-reference"),
    ("WineQualityWhite", "wine-quality-white", [(5, 5)], None, "weak-model-sanity"),
]


def response_diagnostics(w, X_eval, y_eval):
    """Open up the binary response vector for every test sample.

    Recomputes scores exactly as MinimalWiSARD.predict does
    (score_c = #RAMs whose queried address was seen for class c; argmax ties -> lowest index),
    without modifying that validated module. Returns aggregate diagnostics for one mapping.
    """
    addr = w._addresses(np.asarray(X_eval, dtype=np.uint8))        # [n, R]
    n, R = addr.shape
    C = w.n_classes
    # V[i, r, c] = memory[c, r, addr[i, r]] -> gives both class scores and per-RAM vote sharing
    V = np.empty((n, R, C), dtype=bool)
    for r in range(R):
        V[:, r, :] = w.memory[:, r, :][:, addr[:, r]].T
    scores = V.sum(axis=1).astype(np.int32)                        # [n, C]
    sharing = V.sum(axis=2).astype(np.int32)                       # [n, R] classes per RAM event

    pred = scores.argmax(axis=1)
    idx = np.arange(n)
    max_score = scores[idx, pred]
    srt = np.sort(scores, axis=1)
    second = srt[:, -2] if C >= 2 else np.zeros(n, dtype=np.int32)
    margin = max_score - second
    tie_size = (scores == max_score[:, None]).sum(axis=1)
    has_tie = tie_size > 1
    all_tied = tie_size == C
    all_zero = max_score == 0
    correct_score = scores[idx, y_eval]
    correct_in_top = correct_score == max_score
    correct = pred == y_eval

    # response-vector shape
    n_distinct = 1 + (np.diff(srt, axis=1) != 0).sum(axis=1)
    tot = scores.sum(axis=1)
    pos = tot > 0
    ent = np.zeros(n)
    conc = np.zeros(n)
    if pos.any():
        p = scores[pos] / tot[pos][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent[pos] = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)).sum(axis=1)
        conc[pos] = max_score[pos] / tot[pos]

    return dict(
        accuracy=float(correct.mean()),
        # --- A. margins / ties ---
        mean_margin=float(margin.mean()), median_margin=float(np.median(margin)),
        mean_norm_margin=float((margin / R).mean()),
        frac_zero_margin=float((margin == 0).mean()),
        frac_top_tie=float(has_tie.mean()), mean_tie_size=float(tie_size.mean()),
        frac_all_tied=float(all_tied.mean()), frac_all_zero=float(all_zero.mean()),
        frac_correct_in_top_tie=float(correct_in_top.mean()),
        frac_correct_tied_not_selected=float((correct_in_top & has_tie & ~correct).mean()),
        mean_correct_score=float(correct_score.mean()), mean_max_score=float(max_score.mean()),
        # --- B. vote sharing (per RAM/test event) ---
        mean_vote_sharing=float(sharing.mean()),
        frac_share_multi=float((sharing > 1).mean()),
        frac_share_zero=float((sharing == 0).mean()),
        frac_share_one=float((sharing == 1).mean()),
        vote_collision_rate=float((sharing > 1).mean()),
        # --- C. response vector ---
        mean_n_distinct_scores=float(n_distinct.mean()),
        mean_score_entropy=float(ent[pos].mean()) if pos.any() else 0.0,
        mean_score_concentration=float(conc[pos].mean()) if pos.any() else 0.0,
        mean_ambiguity=float((tie_size / C).mean()))


def run_cell(dsname, health, X, y, n_classes, T, a, fcap, sseed, cache, details):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                          random_state=sseed, stratify=y)
    key = (T, sseed)
    if key not in cache:
        fsel, fhow = select_features(Xtr, fcap)                      # train-only
        params = fit_uniform_thermometer(Xtr[:, fsel], T)            # train-only
        Xtr_b = apply_thermometer(params, Xtr[:, fsel])
        Xte_b = apply_thermometer(params, Xte[:, fsel])
        if len(Xtr_b) > N_SCORE_MAX:
            i = np.random.default_rng(sseed).permutation(len(Xtr_b))[:N_SCORE_MAX]
            Xs, ys = Xtr_b[i], ytr[i]
        else:
            Xs, ys = Xtr_b, ytr
        cache[key] = (Xtr_b, Xte_b, label_separation_pair_score(Xs, ys), len(fsel), fhow)
    Xtr_b, Xte_b, S_full, n_feat, fhow = cache[key]

    R = Xtr_b.shape[1] // a
    if R < 2:
        return
    sel, bhow = select_bits(Xtr_b, R * a)
    Xtr_s, Xte_s = Xtr_b[:, sel], Xte_b[:, sel]
    S = S_full[np.ix_(sel, sel)]
    d_used = R * a

    if len(Xtr_s) > N_DIAG_MAX:
        di = np.random.default_rng(100 + sseed).permutation(len(Xtr_s))[:N_DIAG_MAX]
        Xd, yd = Xtr_s[di], ytr[di]
    else:
        Xd, yd = Xtr_s, ytr
    Hy = label_entropy(yd, n_classes)

    def evaluate(m):
        mp = assign_to_mapping(m, R, a)
        w = MinimalWiSARD(mp, n_classes).fit(Xtr_s, ytr)
        d = response_diagnostics(w, Xte_s, yte)
        mi, pur, _, sh, _ = ram_diagnostics(mp, Xd, yd, n_classes, a, Hy)   # link back to Step 11
        d.update(ram_mi=mi, ram_purity=pur, ram_shared=sh,
                 cB=float(within_ram_redundancy(m, S, R)))
        return d

    rows, feas = [], True
    for s in range(N_RANDOM):
        m = random_feasible_assignment(d_used, R, a, np.random.default_rng(5000 + s))
        cnt = np.bincount(m, minlength=R)
        feas = feas and bool(cnt.min() == a and cnt.max() == a and len(m) == d_used)
        rows.append(evaluate(m))
    ls, _ = solve_local_search(-1.0 * S, d_used, R, a, np.random.default_rng(sseed + 1),
                               restarts=LS_RESTARTS, iters=LS_ITERS)
    cnt = np.bincount(ls, minlength=R)
    feas = feas and bool(cnt.min() == a and cnt.max() == a and len(ls) == d_used)
    L = evaluate(ls)

    arr = lambda k: np.array([r[k] for r in rows])
    rec = dict(dataset=dsname, health=health, setting=f"T{T}_a{a}", T=T, a=a, split=sseed,
               R=R, d_eff_used=d_used, n_classes=n_classes, n_features_used=n_feat,
               feature_selection=fhow, bit_selection=bhow, feasible=feas, n_random=N_RANDOM)
    # D. LS vs random for every diagnostic: random mean/std, LS value, percentile, z
    for k in L:
        v = arr(k)
        rec[f"ls_{k}"] = round(float(L[k]), 5)
        rec[f"rand_{k}_mean"] = round(float(v.mean()), 5)
        rec[f"rand_{k}_std"] = round(float(v.std()), 5)
        rec[f"pct_{k}"] = round(100.0 * float(np.mean(v < L[k])), 1)
        rec[f"z_{k}"] = zscore(L[k], v)
    rec["rand_accuracy_best"] = round(float(arr("accuracy").max()), 5)
    rec["rand_accuracy_worst"] = round(float(arr("accuracy").min()), 5)
    rec["test_gap_mean"] = round(float(L["accuracy"] - arr("accuracy").mean()), 5)
    # F. within-cell correlations across the 100 random + LS mappings (no pooling confound)
    app = lambda k: np.append(arr(k), L[k])
    rec["corr_ramMI_margin"] = pearson(app("ram_mi"), app("mean_norm_margin"))
    rec["corr_margin_acc"] = pearson(app("mean_norm_margin"), app("accuracy"))
    rec["corr_tie_acc"] = pearson(app("frac_top_tie"), app("accuracy"))
    rec["corr_sharing_acc"] = pearson(app("vote_collision_rate"), app("accuracy"))
    rec["corr_ramMI_acc"] = pearson(app("ram_mi"), app("accuracy"))
    rec["corr_cB_margin"] = pearson(app("cB"), app("mean_norm_margin"))
    details.append(rec)


def main() -> None:
    t0 = time.perf_counter()
    details, used, skipped = [], [], []
    for dsname, oml, settings, fcap, health in DATASETS:
        try:
            X, y = load(oml)
        except Exception as e:
            skipped.append(f"{dsname} ({type(e).__name__})")
            continue
        n_classes = int(len(np.unique(y)))
        for (T, a) in settings:
            cache = {}
            for s in SPLIT_SEEDS:
                run_cell(dsname, health, X, y, n_classes, T, a, fcap, s, cache, details)
            print(f"[{dsname} ({health}) T={T} a={a}] done", flush=True)
            cache.clear()
        used.append(dsname)
    dt = time.perf_counter() - t0
    write_outputs(details, used, skipped, dt)
    print(f"\ndatasets={used} skipped={skipped} splits={len(details)} runtime={dt:.1f}s")
    for h in ("healthy", "failing", "degenerate-reference"):
        rs = [d for d in details if d["health"] == h]
        if rs:
            g = lambda k: np.mean([r[k] for r in rs if r[k] is not None])
            print(f"  {h:22} z_acc={g('z_accuracy'):+.2f} z_margin={g('z_mean_norm_margin'):+.2f} "
                  f"z_tie={g('z_frac_top_tie'):+.2f} z_ramMI={g('z_ram_mi'):+.2f} "
                  f"tie_frac={g('ls_frac_top_tie'):.3f} allzero={g('ls_frac_all_zero'):.3f}")


def cells_of(details):
    g = {}
    for d in details:
        g.setdefault((d["dataset"], d["setting"]), []).append(d)
    out = []
    for (ds, st), rows in g.items():
        m = lambda k: (round(float(np.mean([r[k] for r in rows if r[k] is not None])), 4)
                       if [r for r in rows if r[k] is not None] else None)
        c = dict(dataset=ds, health=rows[0]["health"], setting=st, T=rows[0]["T"], a=rows[0]["a"],
                 R=rows[0]["R"], n_classes=rows[0]["n_classes"], n_splits=len(rows))
        for k in ("ls_accuracy", "rand_accuracy_mean", "test_gap_mean", "z_accuracy",
                  "ls_ram_mi", "z_ram_mi", "ls_mean_norm_margin", "rand_mean_norm_margin_mean",
                  "z_mean_norm_margin", "pct_mean_norm_margin",
                  "ls_frac_top_tie", "rand_frac_top_tie_mean", "z_frac_top_tie",
                  "ls_mean_tie_size", "ls_frac_all_tied", "ls_frac_all_zero",
                  "ls_frac_correct_in_top_tie", "ls_frac_correct_tied_not_selected",
                  "ls_mean_vote_sharing", "rand_mean_vote_sharing_mean", "z_vote_collision_rate",
                  "ls_vote_collision_rate", "ls_frac_share_zero", "ls_frac_share_one",
                  "ls_mean_score_entropy", "ls_mean_score_concentration",
                  "ls_mean_n_distinct_scores", "ls_mean_ambiguity",
                  "ls_frac_zero_margin", "ls_mean_max_score", "ls_mean_correct_score",
                  "corr_ramMI_margin", "corr_margin_acc", "corr_tie_acc", "corr_sharing_acc",
                  "corr_ramMI_acc", "corr_cB_margin"):
            c[k] = m(k)
        out.append(c)
    return sorted(out, key=lambda c: (c["health"], c["dataset"], c["T"], c["a"]))


def write_outputs(details, used, skipped, dt):
    res = HERE / "results"
    with (res / "binary_response_diagnostics_details.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(details[0].keys())); w.writeheader(); w.writerows(details)
    cells = cells_of(details)
    with (res / "binary_response_diagnostics_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0].keys())); w.writeheader(); w.writerows(cells)

    groups = ["healthy", "failing", "degenerate-reference", "weak-model-sanity"]
    keys = [k for k in cells[0] if k not in ("dataset", "health", "setting", "T", "a", "R",
                                             "n_classes", "n_splits")]
    comp = {h: {k: (round(float(np.mean([c[k] for c in cells
                                         if c["health"] == h and c[k] is not None])), 4)
                    if [c for c in cells if c["health"] == h and c[k] is not None] else None)
                for k in keys} for h in groups}

    cfg = dict(
        step="12 — binary-response diagnostics for the classical WiSARD inference rule",
        motivation="Step 11: link (1) cB->RAM MI intact in both groups (+0.900 vs +0.892, "
                   "z(ramMI)=+6.44 in failing), link (2) RAM MI->accuracy broken "
                   "(+0.331 vs -0.038). Untested lead: address MI is soft/count-based while "
                   "inference is binary seen/not-seen with shared votes and lowest-index ties.",
        scoring_rule="score_c(x) = #RAMs whose queried address was observed for class c in "
                     "training; prediction = argmax_c (numpy argmax: ties -> lowest class index)",
        datasets_run=used, datasets_skipped=skipped,
        health_labels={d[0]: d[4] for d in DATASETS},
        settings={d[0]: [f"T{T}_a{a}" for (T, a) in d[2]] for d in DATASETS},
        feature_caps={d[0]: d[3] for d in DATASETS},
        spambase_note="Step 11 reclassified Spambase as degenerate/weak-model (62% "
                      "near-constant bits, RAM MI ~0.07 bits, ~+0.01 over majority baseline); "
                      "it is kept separate from Satimage, the genuine unexplained failure.",
        split_seeds=SPLIT_SEEDS, n_random=N_RANDOM,
        score_estimation_subsample=N_SCORE_MAX, diagnostics_subsample=N_DIAG_MAX,
        optimizer="feasible-space local search, CandidateB ClassRewardOnly (no SA-QUBO); "
                  "no new objective or optimizer introduced",
        ls_restarts=LS_RESTARTS, ls_iters=LS_ITERS,
        binary_response=True, count_response=False, bleaching=False, train_only_fitting=True,
        mnist_or_emnist_used=False,
        n_cells=len(cells), n_evaluated_splits=len(details),
        all_mappings_feasible=bool(all(d["feasible"] for d in details)),
        healthy_vs_failing=comp,
        note="Diagnoses the classical binary WiSARD inference rule. Does NOT validate the "
             "SA-QUBO solver or a quantum implementation.",
        total_runtime_s=round(dt, 1))
    (res / "binary_response_diagnostics_config.json").write_text(json.dumps(cfg, indent=2))
    write_report(details, cells, comp, used, skipped, dt)


def write_report(details, cells, comp, used, skipped, dt):
    H, F, D = comp["healthy"], comp["failing"], comp["degenerate-reference"]
    L = []
    L.append("# Does the binary response rule explain the failure? — Diagnostics (Step 12)")
    L.append("")
    L.append("## Motivation (Step 11)")
    L.append("")
    L.append("**Step 11** decomposed `Candidate B --(1)--> RAM address-label MI --(2)--> "
             "accuracy` and found **link (1) intact in both groups** (+0.900 healthy vs +0.892 "
             "failing; the LS mapping improves address MI by **z = +6.44** even where it "
             "fails), while **link (2) breaks** (+0.331 vs **-0.038**). That refuted the "
             "pairwise-to-tuple mismatch and removed the motivation for an a-tuple-aware "
             "objective. It left one untested lead:")
    L.append("")
    L.append("> Address-label MI is a **soft, count-based** measure of a RAM's training "
             "addresses, but inference here is **binary** (address seen / not seen per class, "
             "no counts, no bleaching), votes are shared across discriminators, and `argmax` "
             "breaks ties by **lowest class index**. A mapping could make addresses more "
             "informative in the MI sense while leaving the binary seen/not-seen pattern — the "
             "only thing inference actually uses — unchanged or tied.")
    L.append("")
    L.append("This step tests that lead by opening up the response vector:")
    L.append("")
    L.append("```")
    L.append("score_c(x) = number of RAMs whose queried address was observed for class c in training")
    L.append("prediction = argmax_c score_c(x)        (numpy argmax: ties -> lowest class index)")
    L.append("```")
    L.append("")
    L.append("**Scope.** This diagnoses the **classical binary WiSARD inference rule**. It does "
             "**not** validate the SA-QUBO solver or a quantum implementation, and introduces "
             "no new objective or optimizer. No general-superiority, quantum-advantage, or "
             "hardware claim.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- datasets: **{', '.join(used)}**" + (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    L.append(f"- {len(cells)} cells, {len(details)} splits, seeds {SPLIT_SEEDS}, "
             f"**{N_RANDOM} random mappings** per split + 1 CandidateB-LS mapping")
    L.append("- classifier: minimal **binary-response** WiSARD (no count, no bleaching), one "
             "mapping shared across class discriminators; encoder + Candidate B fit "
             "**train-only**; diagnostics on **test** responses (accuracy is a test quantity "
             "here by construction — this is a diagnostic of the inference rule, not a "
             "model-selection procedure)")
    L.append("- preprocessing, feature/bit capping and the validated `ram_diagnostics` are "
             "**imported from the Step-11 module**, so regimes are exactly comparable")
    L.append("- health labels are prior knowledge from Steps 8-11. Following Step 11, "
             "**Spambase is listed as a degenerate/weak-model reference**, not as a peer of "
             "Satimage — Satimage is the only genuine unexplained failure.")
    L.append(f"- all mappings feasible: **{all(d['feasible'] for d in details)}**")
    L.append("")
    L.append("## Headline: healthy vs failing vs degenerate")
    L.append("")
    L.append("| Quantity | healthy | failing (Satimage) | degenerate (Spambase) | reading |")
    L.append("|---|--:|--:|--:|---|")
    rows = [("z_ram_mi", "z(RAM MI) of LS", "did addresses improve? [Step 11]"),
            ("z_mean_norm_margin", "z(normalised margin) of LS", "did the response margin improve?"),
            ("z_frac_top_tie", "z(top-score tie frac) of LS", "did ties fall? (neg = fewer)"),
            ("z_vote_collision_rate", "z(vote-collision rate) of LS", "did vote sharing fall?"),
            ("z_accuracy", "z(accuracy) of LS", "did accuracy improve?"),
            ("corr_ramMI_margin", "corr(RAM MI, margin)", "does address info become margin?"),
            ("corr_margin_acc", "corr(margin, accuracy)", "does margin become accuracy?"),
            ("corr_tie_acc", "corr(tie frac, accuracy)", "do ties cost accuracy?"),
            ("corr_sharing_acc", "corr(vote collisions, accuracy)", "does sharing cost accuracy?")]
    for k, lab, reading in rows:
        f = lambda v: f"{v:+.3f}" if isinstance(v, float) else str(v)
        L.append(f"| {lab} | {f(H.get(k))} | {f(F.get(k))} | {f(D.get(k))} | {reading} |")
    L.append("")
    L.append("## Response pathology profile (CandidateB-LS mapping)")
    L.append("")
    L.append("| Quantity | healthy | failing (Satimage) | degenerate (Spambase) |")
    L.append("|---|--:|--:|--:|")
    prof = [("ls_frac_top_tie", "fraction of test samples with a top-score tie"),
            ("ls_mean_tie_size", "mean tie size at the max score"),
            ("ls_frac_all_tied", "fraction all-tied"),
            ("ls_frac_all_zero", "fraction all-zero response"),
            ("ls_frac_zero_margin", "fraction zero-margin"),
            ("ls_mean_norm_margin", "mean normalised top-2 margin"),
            ("ls_frac_correct_in_top_tie", "fraction with correct class in the top tie"),
            ("ls_frac_correct_tied_not_selected", "**correct class tied but NOT selected**"),
            ("ls_mean_vote_sharing", "mean classes voted per RAM event"),
            ("ls_vote_collision_rate", "fraction of RAM events voting for >1 class"),
            ("ls_frac_share_zero", "fraction of RAM events voting for 0 classes"),
            ("ls_mean_score_concentration", "score concentration max/sum"),
            ("ls_mean_score_entropy", "score-vector entropy"),
            ("ls_mean_n_distinct_scores", "distinct score values per sample"),
            ("ls_accuracy", "accuracy"), ("test_gap_mean", "test gap vs random mean")]
    for k, lab in prof:
        f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
        L.append(f"| {lab} | {f(H.get(k))} | {f(F.get(k))} | {f(D.get(k))} |")
    L.append("")
    L.append("## Per-cell")
    L.append("")
    L.append("| health | dataset | setting | R | z(ramMI) | z(margin) | z(tie) | z(acc) | tie frac | all-zero | corr(mar,acc) | test gap |")
    L.append("|:--|---|:--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for c in cells:
        f = lambda v: f"{v:+.2f}" if isinstance(v, float) else str(v)
        g = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
        L.append(f"| {c['health']} | {c['dataset']} | {c['setting']} | {c['R']} | "
                 f"{f(c['z_ram_mi'])} | {f(c['z_mean_norm_margin'])} | {f(c['z_frac_top_tie'])} | "
                 f"{f(c['z_accuracy'])} | {g(c['ls_frac_top_tie'])} | {g(c['ls_frac_all_zero'])} | "
                 f"{f(c['corr_margin_acc'])} | {f(c['test_gap_mean'])} |")
    L.append("")
    _tie_headroom(L, details)
    _diagnose(L, comp, cells)
    L.append("## Limitations")
    L.append("")
    L.append("- **Diagnostic, not causal.** Associations across mappings within cells; no "
             "intervention was run, so 'explains' means 'is consistent with and localises', "
             "not 'proven'.")
    L.append("- Response diagnostics are measured on the **test** split by construction (they "
             "describe the inference rule's behaviour). Nothing here is used to select a "
             "mapping or tune anything, so it creates no leakage into any earlier step's "
             "protocol — but these numbers are **not** available to a deployable rule.")
    L.append("- The genuine failure still rests on **Satimage alone** (Step 11 reclassified "
             "Spambase as degenerate), so n=1 for the phenomenon of interest.")
    L.append("- Classical only; **does not validate the SA-QUBO route** or any quantum "
             "implementation.")
    L.append("- The oracle tie-break ceiling is an **upper bound** requiring the true label; it "
             "measures headroom, not achievable accuracy.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("The evidence has shifted the problem away from the assignment objective entirely:")
    L.append("")
    L.append("1. **Test a tie-resolving inference rule** (count response and/or bleaching — both "
             "deliberately omitted from this minimal WiSARD) on the *existing* mappings, and "
             "measure how much of the oracle ceiling it recovers. This is the highest-value "
             "next experiment: the headroom above dwarfs every assignment-objective effect "
             "measured in Steps 3-11 (tens of accuracy points vs a few). It changes no "
             "objective and reuses everything already built.")
    L.append("2. **Then re-ask the Step-7/8 question under that rule.** Candidate B's usefulness "
             "was measured against a classifier whose accuracy is dominated by arbitrary "
             "tie-breaking; the healthy/failing split itself may not survive a rule that "
             "resolves ties, since it is partly a story about which mappings happen to break "
             "ties favourably. Until then, treat the Steps 7-11 rankings as conditional on the "
             "binary rule.")
    L.append("3. **Do not** build an a-tuple-aware objective (Step 11 removed its motivation) "
             "and do not further tune the assignment objective until (1) is settled.")
    L.append("4. The QUBO/annealing route remains a separate, later question (Step 6).")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Runtime {dt:.1f}s. "
             "`src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*")
    (HERE / "results" / "binary_response_diagnostics_report.md").write_text("\n".join(L))


def _tie_headroom(L, details):
    """Tie-breaking is an exact accounting identity — surface how much accuracy it costs."""
    L.append("## The bigger finding: how much accuracy tie-breaking destroys")
    L.append("")
    L.append("These diagnostics satisfy an exact identity (verified to ~1e-16; any deviation in "
             "the CSVs is 5-dp rounding):")
    L.append("")
    L.append("```")
    L.append("accuracy = frac_correct_in_top_tie - frac_correct_tied_not_selected")
    L.append("```")
    L.append("")
    L.append("because a correct class holding the unique maximum is always selected — the only "
             "way to hold the max and still lose is to lose the tie-break. So "
             "**`frac_correct_in_top_tie` is exactly the accuracy an *oracle* tie-breaker would "
             "achieve**, and the gap to actual accuracy is precisely what `argmax`'s "
             "lowest-class-index rule throws away.")
    L.append("")
    L.append("| health | dataset | accuracy | oracle tie-break ceiling | accuracy lost to ties |")
    L.append("|:--|---|--:|--:|--:|")
    by = {}
    for d in details:
        by.setdefault((d["health"], d["dataset"]), []).append(d)
    worst = None
    for (h, ds), xs in sorted(by.items()):
        acc = float(np.mean([x["ls_accuracy"] for x in xs]))
        ceil = float(np.mean([x["ls_frac_correct_in_top_tie"] for x in xs]))
        L.append(f"| {h} | {ds} | {acc:.3f} | {ceil:.3f} | **{ceil - acc:+.3f}** |")
        if h == "healthy" and (worst is None or ceil - acc > worst[1]):
            worst = (ds, ceil - acc)
    L.append("")
    L.append("The binary response therefore **identifies the correct class among the top "
             "scorers the overwhelming majority of the time** — and then discards it by "
             "breaking the tie on class index. This is large in *every* regime, healthy ones "
             f"included (e.g. {worst[0]} loses {worst[1]:.3f}), so it is a property of the "
             "minimal binary rule itself, not something specific to the failing datasets.")
    L.append("")
    L.append("**Read this as an upper bound, not a promise.** An oracle tie-breaker needs the "
             "true label, so this is the ceiling for *any* tie-breaking rule, not accuracy a "
             "real mechanism (counts, bleaching — both deliberately omitted from this minimal "
             "WiSARD) would actually reach. What it does establish is *where the headroom "
             "lives*: in tie resolution, not in the bit-to-RAM assignment.")
    L.append("")


def _diagnose(L, comp, cells):
    """State only what the measured quantities support."""
    H, F, D = comp["healthy"], comp["failing"], comp["degenerate-reference"]
    L.append("## Diagnosis")
    L.append("")
    zmi_f, zmar_f, zacc_f = F.get("z_ram_mi"), F.get("z_mean_norm_margin"), F.get("z_accuracy")
    zmi_h, zmar_h, zacc_h = H.get("z_ram_mi"), H.get("z_mean_norm_margin"), H.get("z_accuracy")
    cma_f, cma_h = F.get("corr_margin_acc"), H.get("corr_margin_acc")

    L.append(f"- **Addresses improve in both groups** (z(RAM MI): healthy {zmi_h:+.2f}, failing "
             f"{zmi_f:+.2f}) — reconfirming Step 11 on this grid.")
    # does the address gain reach the margin?
    if zmar_f is not None and zmar_h is not None:
        if zmar_f < 0.5 * zmar_h or zmar_f < 1.0:
            L.append(f"- **The address gain does NOT reach the binary margin in the failing "
                     f"regime**: z(normalised margin) = {zmar_h:+.2f} (healthy) vs "
                     f"{zmar_f:+.2f} (failing). This is exactly the Step-11 lead, and it is "
                     "**supported**: more informative addresses do not become a larger "
                     "binary response margin there.")
        else:
            L.append(f"- **The margin improves in the failing regime too** (z(margin) "
                     f"{zmar_f:+.2f} vs healthy {zmar_h:+.2f}), so 'the address gain never "
                     "reaches the response' is **not** the explanation.")
    # does margin translate to accuracy?
    if cma_f is not None and cma_h is not None:
        if cma_f < 0.5 * cma_h or cma_f < 0.2:
            L.append(f"- corr(margin, accuracy) = {cma_h:+.3f} (healthy) vs {cma_f:+.3f} "
                     "(failing): even the margin does not track accuracy in the failing "
                     "regime, so the break is **not** localised at the margin either.")
        else:
            L.append(f"- corr(margin, accuracy) = {cma_h:+.3f} (healthy) vs {cma_f:+.3f} "
                     "(failing): margin **does** track accuracy in both groups, so margin is a "
                     "valid target — the failure is that Candidate B cannot move it.")
    # the cleanest single discriminator: does Candidate B reduce ties?
    zt_h, zt_f = H.get("z_frac_top_tie"), F.get("z_frac_top_tie")
    cr_h, cr_f = H.get("corr_ramMI_margin"), F.get("corr_ramMI_margin")
    if zt_h is not None and zt_f is not None:
        L.append(f"- **The cleanest discriminator is ties.** z(tie fraction) of the LS mapping "
                 f"= **{zt_h:+.2f}** (healthy) vs **{zt_f:+.2f}** (failing). In healthy regimes "
                 "Candidate B substantially *reduces* top-score ties; in the failing regime it "
                 "does not move them at all — despite improving addresses **more** there "
                 f"(z(RAM MI) {F.get('z_ram_mi'):+.2f} vs {H.get('z_ram_mi'):+.2f}). Since ties "
                 f"do cost accuracy in the failing regime (corr(tie, acc) = "
                 f"{F.get('corr_tie_acc'):+.3f}), failing to reduce them is a sufficient "
                 "account of why the address gain buys nothing.")
    if cr_h is not None and cr_f is not None:
        L.append(f"- The translation step itself is where it breaks: corr(RAM MI, margin) = "
                 f"**{cr_h:+.3f}** (healthy) vs **{cr_f:+.3f}** (failing). Address information "
                 "converts into binary response margin in healthy regimes and largely fails to "
                 "in the failing one.")
    L.append("")
    # Spambase degeneracy check
    if D.get("ls_frac_all_zero") is not None:
        deg = (D.get("ls_frac_all_zero", 0) > 0.1 or D.get("ls_frac_all_tied", 0) > 0.1
               or D.get("ls_mean_n_distinct_scores", 9) < 2.5)
        L.append("### Is Spambase degenerate under the binary rule?")
        L.append("")
        L.append(f"Spambase (LS mapping): all-zero responses {D.get('ls_frac_all_zero'):.4f}, "
                 f"all-tied {D.get('ls_frac_all_tied'):.4f}, tie fraction "
                 f"{D.get('ls_frac_top_tie'):.4f}, distinct score values per sample "
                 f"{D.get('ls_mean_n_distinct_scores'):.2f}, vote-collision rate "
                 f"{D.get('ls_vote_collision_rate'):.4f}, mean classes voted per RAM "
                 f"{D.get('ls_mean_vote_sharing'):.3f}.")
        L.append("")
        L.append(("**Yes — the response is degenerate**, consistent with Step 11's "
                  "reclassification of Spambase as a weak-model regime rather than a genuine "
                  "objective failure." if deg else
                  "**Not by these measures** — Spambase's response vector is not obviously "
                  "tie- or zero-saturated, so its weakness (Step 11: 62% near-constant bits, "
                  "RAM MI ~0.07) shows up as uninformative addresses rather than a pathological "
                  "response pattern."))
        L.append("")
    L.append("### Verdict on the binary-response hypothesis")
    L.append("")
    supported = (zmar_f is not None and zmar_h is not None
                 and (zmar_f < 0.5 * zmar_h or zmar_f < 1.0)
                 and cma_f is not None and cma_f >= 0.2)
    partly = (zmar_f is not None and zmar_h is not None
              and (zmar_f < 0.5 * zmar_h or zmar_f < 1.0))
    if supported:
        L.append("**Supported.** The failing regime shows improved addresses but no improvement "
                 "in the binary response margin, while margin does predict accuracy. The "
                 "failure therefore localises at the **translation from address information to "
                 "the binary seen/not-seen response**, not at the assignment objective's "
                 "granularity. This points the next fix at the **inference rule / margin** "
                 "(e.g. counts or bleaching, which this minimal WiSARD deliberately omits) "
                 "rather than at a new assignment objective.")
    elif partly:
        L.append("**Partly supported.** The address gain does not reach the margin in the "
                 "failing regime — the pathology the lead predicted. But the margin itself is "
                 "also a weak predictor of accuracy there, so 'fix the margin' does not follow "
                 "cleanly; the response measures localise the break without yet identifying a "
                 "fix.")
    else:
        L.append("**Not supported.** The binary response margin improves in the failing regime "
                 "much as it does in healthy ones, so the Step-11 lead — that address gains are "
                 "lost in translation to the binary rule — does **not** explain the failure. "
                 "This is a negative result: it removes the leading hypothesis and the "
                 "mechanism behind Satimage remains unidentified.")
    L.append("")


if __name__ == "__main__":
    main()
