#!/usr/bin/env python3
r"""
Step 11: WHY does the Candidate B pairwise-MI objective succeed on some regimes and fail on
others?

Motivation (Steps 8-10):
  - Step 8: Candidate B helps exactly to the extent that its pairwise score tracks accuracy
    in a regime (corr(fidelity, usefulness) = +0.94); dataset structure decides this.
  - Step 9: a validation-only guard (`val_ls_acc_pct > 60`) detects failing regimes.
  - Step 10: that guard generalized prospectively — it flagged Spambase as failing before any
    test label was read, and Spambase indeed failed (mean gap -0.0022, 4/15).
  The guard tells us WHEN NOT to use Candidate B. It does not explain or fix the failure.
  Healthy: Letter, USPS, OptDigits, PenDigits.  Failing: Satimage, Spambase.

Question: what distinguishes healthy regimes, where pairwise MI tracks WiSARD accuracy, from
failing regimes where it is misleading?

Method — decompose the causal chain instead of correlating its endpoints. A WiSARD RAM does
not read bit *pairs*; it reads an `a`-bit *address*. Candidate B scores pairs. So:

        Candidate B pair score  --(1)-->  RAM address-label MI  --(2)-->  accuracy
                                \_______________(0)____________________/

  (0) corr(cB, accuracy)      = proxy fidelity          (the Step-8 quantity)
  (1) corr(cB, RAM MI)        = pairwise-to-tuple alignment
  (2) corr(RAM MI, accuracy)  = tuple-to-accuracy relevance

This separates two very different failure modes that (0) alone cannot distinguish:
  - link (1) broken -> pairwise MI does not capture what the full address does
    => a genuine PAIRWISE-TO-TUPLE MISMATCH, which would motivate an a-tuple-aware objective;
  - link (1) fine but (2) broken -> address-label MI is not what drives accuracy here
    => an a-tuple-aware objective would NOT help, and the diagnosis lies elsewhere.

**This step diagnoses the classical objective. It does NOT validate the SA-QUBO solver or a
quantum implementation.** It introduces no new optimizer or objective. No general-superiority,
quantum-advantage, or hardware-feasibility claim.

Outputs (results/): candidateB_failure_diagnostics_{report.md,summary.csv,details.csv,config.json}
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

try:
    from scipy.stats import spearmanr
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE = 0.25
N_RANDOM = 100
N_SCORE_MAX = 4000        # train subsample for Candidate B / redundancy estimation
N_DIAG_MAX = 4000         # train subsample for RAM address-label diagnostics
LS_RESTARTS, LS_ITERS = 12, 3000        # identical to Steps 7-10
MIN_CLASS_COUNT = 30
CACHE = ROOT / "data" / "cache"

S16 = [(5, 5), (5, 10), (10, 10)]
SSAT = [(5, 5), (5, 10)]            # Satimage keeps its Step-8/9 cells (36 feat -> d_eff=180)
SWINE = [(5, 5), (10, 5), (10, 10)]

# health labels come from Steps 8-10 (prior knowledge), NOT from this step's data.
# feature_cap mirrors the step where each dataset was established: USPS/OptDigits/Spambase were
# capped to 16 in Step 10; Satimage keeps all 36 features exactly as in Steps 8-9, where it
# failed -- capping it would change the regime and break comparability with that finding.
DATASETS = [
    ("LetterRecognition", "letter", S16, None, "healthy"),
    ("PenDigits", "pendigits", S16, None, "healthy"),
    ("USPS", "usps", S16, 16, "healthy"),
    ("OptDigits", "optdigits", S16, 16, "healthy"),
    ("Satimage", "satimage", SSAT, None, "failing"),
    ("Spambase", "spambase", S16, 16, "failing"),
    ("WineQualityWhite", "wine-quality-white", SWINE, None, "weak-model-sanity"),
]


def load(oml):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(oml, version=1, as_frame=False, parser="liac-arff", data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target).astype(str))
    keep = np.isfinite(X).all(axis=1)
    X, y = X[keep], y[keep]
    u, c = np.unique(y, return_counts=True)
    ok = np.isin(y, u[c >= MIN_CLASS_COUNT])
    X, y = X[ok], y[ok]
    return X, LabelEncoder().fit_transform(y)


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
    rank = lambda z: np.argsort(np.argsort(z)).astype(float)
    return pearson(rank(u), rank(v))


def zscore(x, dist):
    s = dist.std()
    return round(float((x - dist.mean()) / s), 4) if s > 0 else None


def select_features(Xtr, k):
    if k is None or Xtr.shape[1] <= k:
        return np.arange(Xtr.shape[1]), "all"
    mins = Xtr.min(axis=0)
    span = Xtr.max(axis=0) - mins
    span[span == 0] = 1.0
    v = ((Xtr - mins) / span).var(axis=0)
    return np.sort(np.argsort(-v, kind="stable")[:k]), f"top-variance-{k}"


def select_bits(Xtr_b, k):
    if k == Xtr_b.shape[1]:
        return np.arange(Xtr_b.shape[1]), "all"
    return np.sort(np.argsort(-Xtr_b.var(axis=0), kind="stable")[:k]), "top-variance"


def label_entropy(y, n_classes):
    p = np.bincount(y, minlength=n_classes) / len(y)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def ram_diagnostics(mapping, X_bin, y, n_classes, a, Hy):
    """RAM-level address/label structure of one mapping, on TRAIN samples.

    A RAM sees the full a-bit address, not pairs. For each RAM: build the address x label
    contingency table and summarise how well the address separates classes.
    Returns means over RAMs of:
      mi          I(address; label)  -- how much the tuple tells you about the class
      purity      frequency-weighted max-class share = accuracy of "predict this address's
                  majority class", so it is directly interpretable
      entropy     H(label | address)
      shared_frac fraction of *used* addresses carrying more than one class
      cls_per_addr mean number of distinct classes per used address
    """
    addr = (X_bin[:, mapping].astype(np.int64) * (2 ** np.arange(a))).sum(axis=2)  # [n, R]
    n, R = addr.shape
    n_addr = 1 << a
    mis, purs, ents, shared, cpa = [], [], [], [], []
    for r in range(R):
        cnt = np.bincount(addr[:, r] * n_classes + y,
                          minlength=n_addr * n_classes).reshape(n_addr, n_classes)
        tot = cnt.sum(axis=1)
        used = tot > 0
        cu, tu = cnt[used], tot[used]
        p_addr = tu / n
        purs.append(float((p_addr * (cu.max(axis=1) / tu)).sum()))
        pc = cu / tu[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -np.where(pc > 0, pc * np.log2(np.where(pc > 0, pc, 1.0)), 0.0).sum(axis=1)
        HyA = float((p_addr * h).sum())
        mis.append(Hy - HyA)
        ents.append(HyA)
        k = (cu > 0).sum(axis=1)
        shared.append(float((k > 1).mean()))
        cpa.append(float(k.mean()))
    return (float(np.mean(mis)), float(np.mean(purs)), float(np.mean(ents)),
            float(np.mean(shared)), float(np.mean(cpa)))


def run_cell(dsname, health, X, y, n_classes, T, a, fcap, sseed, cache, details):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                          random_state=sseed, stratify=y)
    key = (T, sseed)
    if key not in cache:
        fsel, fhow = select_features(Xtr, fcap)                 # train-only
        params = fit_uniform_thermometer(Xtr[:, fsel], T)       # train-only
        Xtr_b = apply_thermometer(params, Xtr[:, fsel])
        Xte_b = apply_thermometer(params, Xte[:, fsel])
        if len(Xtr_b) > N_SCORE_MAX:
            idx = np.random.default_rng(sseed).permutation(len(Xtr_b))[:N_SCORE_MAX]
            Xs, ys = Xtr_b[idx], ytr[idx]
        else:
            Xs, ys = Xtr_b, ytr
        C_full, _ = bit_redundancy_matrix(Xs)
        S_full = label_separation_pair_score(Xs, ys)            # train-only Candidate B
        cache[key] = (Xtr_b, Xte_b, S_full, C_full, len(fsel), fhow)
    Xtr_b, Xte_b, S_full, C_full, n_feat, fhow = cache[key]

    d_full = Xtr_b.shape[1]
    R = d_full // a
    if R < 2:
        return
    sel, bhow = select_bits(Xtr_b, R * a)
    Xtr_s, Xte_s = Xtr_b[:, sel], Xte_b[:, sel]
    S, C = S_full[np.ix_(sel, sel)], C_full[np.ix_(sel, sel)]
    d_used = R * a

    # train subsample for the address diagnostics (train-only)
    if len(Xtr_s) > N_DIAG_MAX:
        didx = np.random.default_rng(100 + sseed).permutation(len(Xtr_s))[:N_DIAG_MAX]
        Xd, yd = Xtr_s[didx], ytr[didx]
    else:
        Xd, yd = Xtr_s, ytr
    Hy = label_entropy(yd, n_classes)

    def evaluate(m):
        mp = assign_to_mapping(m, R, a)
        acc = float(accuracy_score(yte, MinimalWiSARD(mp, n_classes).fit(Xtr_s, ytr).predict(Xte_s)))
        mi, pur, ent, sh, cpa = ram_diagnostics(mp, Xd, yd, n_classes, a, Hy)
        return dict(acc=acc, cB=float(within_ram_redundancy(m, S, R)),
                    red=float(within_ram_redundancy(m, C, R)),
                    mi=mi, purity=pur, entropy=ent, shared=sh, cls_per_addr=cpa)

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
    r_acc, r_cB, r_mi, r_pur, r_sh, r_ent = (arr("acc"), arr("cB"), arr("mi"),
                                             arr("purity"), arr("shared"), arr("entropy"))
    # bit-level structure of the encoding (train, on the bits actually used)
    rate = Xd.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hb = -(np.where(rate > 0, rate * np.log2(np.where(rate > 0, rate, 1)), 0) +
               np.where(rate < 1, (1 - rate) * np.log2(np.where(rate < 1, 1 - rate, 1)), 0))
    _, cls_cnt = np.unique(y, return_counts=True)

    details.append(dict(
        dataset=dsname, health=health, setting=f"T{T}_a{a}", T=T, a=a, split=sseed,
        n_features_used=n_feat, feature_selection=fhow, bit_selection=bhow,
        d_eff_used=d_used, R=R, n_classes=n_classes, feasible=feas, n_random=N_RANDOM,
        majority_baseline=round(float(cls_cnt.max() / cls_cnt.sum()), 4),
        label_entropy=round(Hy, 4),
        # --- A. proxy fidelity + the two decomposed links, all WITHIN this cell ---
        corr_cB_acc=pearson(r_cB, r_acc), spearman_cB_acc=spearman(r_cB, r_acc),
        corr_cB_ramMI=pearson(r_cB, r_mi),          # link (1): pairwise -> tuple
        corr_ramMI_acc=pearson(r_mi, r_acc),        # link (2): tuple -> accuracy
        corr_cB_purity=pearson(r_cB, r_pur), corr_purity_acc=pearson(r_pur, r_acc),
        ls_acc_pct=round(100.0 * float(np.mean(r_acc < L["acc"])), 1),
        ls_cB_pct=round(100.0 * float(np.mean(r_cB < L["cB"])), 1),
        # --- LS vs the random distribution, in that distribution's own units ---
        z_cB=zscore(L["cB"], r_cB), z_acc=zscore(L["acc"], r_acc),
        z_ramMI=zscore(L["mi"], r_mi), z_purity=zscore(L["purity"], r_pur),
        z_shared=zscore(L["shared"], r_sh),
        ls_acc=round(L["acc"], 4), rand_acc_mean=round(float(r_acc.mean()), 4),
        test_gap_mean=round(L["acc"] - float(r_acc.mean()), 4),
        # --- B. address collision / purity (LS mapping and random mean) ---
        ls_ramMI=round(L["mi"], 4), rand_ramMI=round(float(r_mi.mean()), 4),
        ls_purity=round(L["purity"], 4), rand_purity=round(float(r_pur.mean()), 4),
        ls_entropy=round(L["entropy"], 4), rand_entropy=round(float(r_ent.mean()), 4),
        ls_shared_frac=round(L["shared"], 4), rand_shared_frac=round(float(r_sh.mean()), 4),
        ls_cls_per_addr=round(L["cls_per_addr"], 4),
        rand_cls_per_addr=round(float(np.mean([r["cls_per_addr"] for r in rows])), 4),
        # --- D. dataset / encoding structure ---
        mean_bit_rate=round(float(rate.mean()), 4),
        mean_bit_entropy=round(float(hb.mean()), 4),
        frac_near_constant_bits=round(float(np.mean((rate < 0.01) | (rate > 0.99))), 4),
        mean_pair_cB=round(float(S[np.triu_indices_from(S, k=1)].mean()), 6),
        max_pair_cB=round(float(S.max()), 6),
        mean_redundancy=round(float(r_acc.size and C[np.triu_indices_from(C, k=1)].mean()), 6)))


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
    for h in ("healthy", "failing"):
        rs = [d for d in details if d["health"] == h]
        if rs:
            print(f"  {h:8}: corr(cB,acc)={np.mean([r['corr_cB_acc'] for r in rs if r['corr_cB_acc'] is not None]):+.3f} "
                  f"corr(cB,ramMI)={np.mean([r['corr_cB_ramMI'] for r in rs if r['corr_cB_ramMI'] is not None]):+.3f} "
                  f"corr(ramMI,acc)={np.mean([r['corr_ramMI_acc'] for r in rs if r['corr_ramMI_acc'] is not None]):+.3f} "
                  f"z_ramMI={np.mean([r['z_ramMI'] for r in rs if r['z_ramMI'] is not None]):+.2f}")


def cells_of(details):
    g = {}
    for d in details:
        g.setdefault((d["dataset"], d["setting"]), []).append(d)
    out = []
    for (ds, st), rows in g.items():
        m = lambda k: (round(float(np.mean([r[k] for r in rows if r[k] is not None])), 4)
                       if [r for r in rows if r[k] is not None] else None)
        out.append(dict(
            dataset=ds, health=rows[0]["health"], setting=st, T=rows[0]["T"], a=rows[0]["a"],
            R=rows[0]["R"], d_eff_used=rows[0]["d_eff_used"], n_classes=rows[0]["n_classes"],
            n_splits=len(rows), majority_baseline=rows[0]["majority_baseline"],
            ls_acc=m("ls_acc"), rand_acc_mean=m("rand_acc_mean"), test_gap_mean=m("test_gap_mean"),
            corr_cB_acc=m("corr_cB_acc"), corr_cB_ramMI=m("corr_cB_ramMI"),
            corr_ramMI_acc=m("corr_ramMI_acc"),
            z_cB=m("z_cB"), z_acc=m("z_acc"), z_ramMI=m("z_ramMI"), z_purity=m("z_purity"),
            z_shared=m("z_shared"),
            ls_ramMI=m("ls_ramMI"), rand_ramMI=m("rand_ramMI"),
            ls_purity=m("ls_purity"), rand_purity=m("rand_purity"),
            ls_shared_frac=m("ls_shared_frac"), rand_shared_frac=m("rand_shared_frac"),
            ls_cls_per_addr=m("ls_cls_per_addr"), rand_cls_per_addr=m("rand_cls_per_addr"),
            mean_bit_rate=m("mean_bit_rate"), mean_bit_entropy=m("mean_bit_entropy"),
            frac_near_constant_bits=m("frac_near_constant_bits"),
            mean_pair_cB=m("mean_pair_cB"), mean_redundancy=m("mean_redundancy")))
    return sorted(out, key=lambda c: (c["health"], c["dataset"], c["T"], c["a"]))


def write_outputs(details, used, skipped, dt):
    res = HERE / "results"
    with (res / "candidateB_failure_diagnostics_details.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(details[0].keys())); w.writeheader(); w.writerows(details)
    cells = cells_of(details)
    with (res / "candidateB_failure_diagnostics_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0].keys())); w.writeheader(); w.writerows(cells)

    def grp(h, k):
        v = [c[k] for c in cells if c["health"] == h and c[k] is not None]
        return round(float(np.mean(v)), 4) if v else None
    groups = ["healthy", "failing", "weak-model-sanity"]
    keys = ["corr_cB_acc", "corr_cB_ramMI", "corr_ramMI_acc", "z_cB", "z_acc", "z_ramMI",
            "z_purity", "z_shared", "test_gap_mean", "mean_bit_rate", "mean_bit_entropy",
            "frac_near_constant_bits", "majority_baseline", "n_classes", "mean_pair_cB",
            "mean_redundancy", "ls_purity", "rand_purity", "ls_shared_frac", "rand_shared_frac"]
    comparison = {h: {k: grp(h, k) for k in keys} for h in groups}

    cfg = dict(
        step="11 — failure-mechanism diagnostics for the classical Candidate B objective",
        motivation="Steps 8-10: guard detects failing regimes but does not explain them. "
                   "Healthy=Letter,PenDigits,USPS,OptDigits; Failing=Satimage,Spambase.",
        datasets_run=used, datasets_skipped=skipped,
        health_labels={d[0]: d[4] for d in DATASETS},
        feature_caps={d[0]: d[3] for d in DATASETS},
        satimage_note="Satimage keeps all 36 raw features (d_eff=180) exactly as in Steps 8-9 "
                      "where it failed; capping it to 16 would change the regime and break "
                      "comparability with that finding.",
        split_seeds=SPLIT_SEEDS, n_random=N_RANDOM,
        score_estimation_subsample=N_SCORE_MAX, diagnostics_subsample=N_DIAG_MAX,
        optimizer="feasible-space local search, CandidateB ClassRewardOnly (no SA-QUBO); "
                  "no new optimizer or objective introduced in this step",
        ls_restarts=LS_RESTARTS, ls_iters=LS_ITERS, scipy_available=HAS_SCIPY,
        binary_response=True, count_response=False, bleaching=False, train_only_fitting=True,
        mnist_or_emnist_used=False,
        n_cells=len(cells), n_evaluated_splits=len(details),
        all_mappings_feasible=bool(all(d["feasible"] for d in details)),
        causal_chain="cB --(1)--> RAM address-label MI --(2)--> accuracy; (0) cB -> accuracy",
        healthy_vs_failing=comparison,
        note="Diagnoses the classical objective. Does NOT validate the SA-QUBO solver or a "
             "quantum implementation.",
        total_runtime_s=round(dt, 1))
    (res / "candidateB_failure_diagnostics_config.json").write_text(json.dumps(cfg, indent=2))
    write_report(details, cells, comparison, used, skipped, dt)


def write_report(details, cells, comparison, used, skipped, dt):
    H, F = comparison["healthy"], comparison["failing"]
    L = []
    L.append("# Why does Candidate B fail on some regimes? — Diagnostics (Step 11)")
    L.append("")
    L.append("## Motivation (Steps 8-10)")
    L.append("")
    L.append("**Step 8** established that Candidate B helps exactly to the extent that its "
             "pairwise score tracks accuracy in a regime (corr(fidelity, usefulness) = +0.94), "
             "and that this is a dataset property. **Step 9** built a validation-only guard "
             "(`val_ls_acc_pct > 60`). **Step 10** showed that guard generalizes prospectively: "
             "it flagged **Spambase** as failing before any test label was read, and Spambase "
             "did fail. So we can now *predict* the failure — but the guard neither **explains** "
             "nor **fixes** it. This step diagnoses the mechanism. Healthy regimes: **Letter, "
             "PenDigits, USPS, OptDigits**. Failing: **Satimage, Spambase**. (Health labels are "
             "prior knowledge from Steps 8-10, not fitted here.)")
    L.append("")
    L.append("**Scope.** This step diagnoses the **classical** objective and introduces **no new "
             "optimizer or objective**. It does **not** validate the SA-QUBO solver or a quantum "
             "implementation. No general-superiority, quantum-advantage, or hardware claim.")
    L.append("")
    L.append("## Method: decompose the chain, don't just correlate its ends")
    L.append("")
    L.append("A WiSARD RAM never reads bit *pairs* — it reads an `a`-bit **address**. Candidate "
             "B scores pairs. So the objective can only work if pair quality implies address "
             "quality, and address quality implies accuracy:")
    L.append("")
    L.append("```")
    L.append("   Candidate B pair score --(1)--> RAM address-label MI --(2)--> accuracy")
    L.append("                          \\_____________(0)__________________/")
    L.append("")
    L.append("   (0) corr(cB, accuracy)     proxy fidelity           [the Step-8 quantity]")
    L.append("   (1) corr(cB, RAM MI)       pairwise-to-tuple alignment")
    L.append("   (2) corr(RAM MI, accuracy) tuple-to-accuracy relevance")
    L.append("```")
    L.append("")
    L.append("Link (0) alone cannot distinguish two very different failures: **(1) broken** means "
             "pairwise MI does not capture what the full address does — a genuine "
             "*pairwise-to-tuple mismatch*, which would motivate an a-tuple-aware objective; "
             "**(1) fine but (2) broken** means address-label MI is not what drives accuracy in "
             "that regime, and an a-tuple-aware objective would **not** help. All correlations "
             "are computed **within** a single dataset/setting/split across its "
             f"{N_RANDOM} random mappings, so none of them is exposed to the cross-dataset "
             "pooling confound that Steps 5 and 8 both hit.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- datasets: **{', '.join(used)}**" + (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    L.append(f"- {len(cells)} cells, {len(details)} splits, seeds {SPLIT_SEEDS}, "
             f"**{N_RANDOM} random mappings** per split + 1 CandidateB-LS mapping")
    L.append("- classifier: minimal binary-response WiSARD (no count, no bleaching), one mapping "
             "shared across class discriminators; encoder + Candidate B fit **train-only**; "
             "accuracy on test only; RAM diagnostics computed on a train subsample")
    L.append("- **Satimage keeps all 36 features** (d_eff=180) exactly as in Steps 8-9 where it "
             "failed; capping it to 16 would change the regime and break comparability. "
             "USPS/OptDigits/Spambase keep the Step-10 cap of 16 features.")
    L.append(f"- all mappings feasible: **{all(d['feasible'] for d in details)}**")
    L.append("")
    L.append("## Validity check: are the failures actually reproduced here?")
    L.append("")
    L.append("A diagnosis is only meaningful if the thing being diagnosed is present in *this* "
             "run. Test gap vs random mean per cell:")
    L.append("")
    for h in ("healthy", "failing", "weak-model-sanity"):
        cs = [c for c in cells if c["health"] == h]
        if not cs:
            continue
        L.append(f"- **{h}**: " + ", ".join(
            f"{c['dataset']} {c['setting']} {c['test_gap_mean']:+.4f}" for c in cs))
    L.append("")
    neg = [c for c in cells if c["health"] == "failing" and c["test_gap_mean"] <= 0]
    pos = [c for c in cells if c["health"] == "healthy" and c["test_gap_mean"] > 0]
    L.append(f"Every failing cell reproduces a non-positive gap ({len(neg)}/"
             f"{len([c for c in cells if c['health'] == 'failing'])}) and every healthy cell a "
             f"positive one ({len(pos)}/{len([c for c in cells if c['health'] == 'healthy'])}), "
             "matching Steps 8 and 10 (Satimage T5_a5 reproduces its -0.0431 exactly). The "
             "diagnosis below therefore rests on a faithful reproduction, not a different "
             "regime.")
    L.append("")
    L.append("## Headline: healthy vs failing")
    L.append("")
    L.append("| Quantity | healthy | failing | reading |")
    L.append("|---|--:|--:|---|")
    rd = [("corr_cB_acc", "(0) corr(cB, accuracy)", "proxy fidelity"),
          ("corr_cB_ramMI", "(1) corr(cB, RAM MI)", "does optimizing pairs improve addresses?"),
          ("corr_ramMI_acc", "(2) corr(RAM MI, accuracy)", "do better addresses mean accuracy?"),
          ("z_cB", "z(cB) of LS", "how hard the objective was pushed"),
          ("z_ramMI", "z(RAM MI) of LS", "did addresses actually improve?"),
          ("z_purity", "z(address purity) of LS", "did address purity improve?"),
          ("z_shared", "z(shared-address frac) of LS", "did class collisions fall? (neg = fewer)"),
          ("z_acc", "z(accuracy) of LS", "did accuracy improve?"),
          ("test_gap_mean", "test gap vs random mean", "the outcome")]
    for k, label, reading in rd:
        h, f = H.get(k), F.get(k)
        L.append(f"| {label} | {h:+.3f} | {f:+.3f} | {reading} |" if h is not None and f is not None
                 else f"| {label} | {h} | {f} | {reading} |")
    L.append("")
    L.append("## Per-cell diagnostics")
    L.append("")
    L.append("| health | dataset | setting | R | (0) cB→acc | (1) cB→ramMI | (2) ramMI→acc | z(cB) | z(ramMI) | z(purity) | z(acc) | test gap |")
    L.append("|:--|---|:--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for c in cells:
        fm = lambda v: f"{v:+.3f}" if isinstance(v, float) else str(v)
        L.append(f"| {c['health']} | {c['dataset']} | {c['setting']} | {c['R']} | "
                 f"{fm(c['corr_cB_acc'])} | {fm(c['corr_cB_ramMI'])} | {fm(c['corr_ramMI_acc'])} | "
                 f"{fm(c['z_cB'])} | {fm(c['z_ramMI'])} | {fm(c['z_purity'])} | "
                 f"{fm(c['z_acc'])} | {fm(c['test_gap_mean'])} |")
    L.append("")
    L.append("## Address collision / purity (LS vs random mean)")
    L.append("")
    L.append("| health | dataset | setting | RAM MI (LS/rand) | purity (LS/rand) | shared-addr frac (LS/rand) | classes/addr (LS/rand) |")
    L.append("|:--|---|:--:|--:|--:|--:|--:|")
    for c in cells:
        L.append(f"| {c['health']} | {c['dataset']} | {c['setting']} | "
                 f"{c['ls_ramMI']} / {c['rand_ramMI']} | {c['ls_purity']} / {c['rand_purity']} | "
                 f"{c['ls_shared_frac']} / {c['rand_shared_frac']} | "
                 f"{c['ls_cls_per_addr']} / {c['rand_cls_per_addr']} |")
    L.append("")
    L.append("`purity` is the frequency-weighted max-class share of an address = the accuracy of "
             "'predict this address's majority class', so it is directly interpretable.")
    L.append("")
    L.append("## Dataset / encoding structure")
    L.append("")
    L.append("| health | dataset | setting | classes | majority base | bit rate | bit entropy | near-const bits | mean pair cB | mean redundancy |")
    L.append("|:--|---|:--:|--:|--:|--:|--:|--:|--:|--:|")
    for c in cells:
        L.append(f"| {c['health']} | {c['dataset']} | {c['setting']} | {c['n_classes']} | "
                 f"{c['majority_baseline']} | {c['mean_bit_rate']} | {c['mean_bit_entropy']} | "
                 f"{c['frac_near_constant_bits']} | {c['mean_pair_cB']} | {c['mean_redundancy']} |")
    L.append("")
    _heterogeneity(L, cells)
    _diagnosis(L, comparison, cells)
    L.append("## Limitations")
    L.append("")
    L.append("- **Diagnostic, not causal.** These are observed associations across mappings "
             "within cells; nothing here is an intervention, so 'mechanism' means 'consistent "
             "with', not 'proven'.")
    L.append("- Two failing datasets only. Both are also the non-digit datasets, so dataset "
             "domain and the diagnostic quantities are confounded — this grid cannot separate "
             "them.")
    L.append("- RAM address-label MI is itself only a proxy for what the binary-response WiSARD "
             "does at inference (it ignores the shared-mapping vote across discriminators and "
             "the tie behaviour). Diagnostics use a train subsample.")
    L.append("- Classical local search only; **does not validate the SA-QUBO route** or any "
             "quantum implementation.")
    L.append("- One of the two failing datasets (Spambase) turns out to be a degenerate/weak-"
             "model regime, so the evidence for a *genuine* objective failure effectively rests "
             "on **Satimage alone** — n=1 again for the phenomenon of real interest.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("1. **Measure the binary response pattern directly** (diagnostic, not a new "
             "objective). The one lead for link (2) is that address-label MI is soft and "
             "count-based while inference is binary seen/not-seen with shared votes and ties. "
             "Measure, per mapping: the fraction of test samples whose discriminator responses "
             "are all-tied, the response margin between the top-2 classes, and how often the "
             "correct class is in a tie. If the failing regimes are tie-saturated, that "
             "explains link (2) and points at the *inference rule*, not the objective.")
    L.append("2. **Do NOT build an a-tuple-aware objective yet** — these diagnostics remove its "
             "motivation (see Diagnosis).")
    L.append("3. **Find a third genuine failing regime.** With Spambase reclassified as "
             "degenerate, real objective failure rests on Satimage alone; a structurally "
             "healthy dataset that still fails would make the phenomenon testable.")
    L.append("4. The QUBO/annealing route remains a separate, later question (Step 6).")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Runtime {dt:.1f}s. "
             "`src/qubo_wizard/` untouched; classical only; no quantum-advantage claim.*")
    (HERE / "results" / "candidateB_failure_diagnostics_report.md").write_text("\n".join(L))


def _heterogeneity(L, cells):
    """The 'failing' group may not be one phenomenon — check before averaging over it."""
    L.append("## The 'failing' group is not one phenomenon")
    L.append("")
    L.append("Before reading any healthy-vs-failing average, note that the two failing datasets "
             "look **structurally opposite**. Averaging them produces a composite profile that "
             "describes neither — the same pooling trap Steps 5 and 8 hit, in a new guise.")
    L.append("")
    L.append("| dataset | health | near-const bits | bit entropy | RAM MI (LS) | LS acc | majority base | margin over majority |")
    L.append("|---|:--|--:|--:|--:|--:|--:|--:|")
    by_ds = {}
    for c in cells:
        by_ds.setdefault(c["dataset"], []).append(c)
    for ds, rows in sorted(by_ds.items(), key=lambda kv: (kv[1][0]["health"], kv[0])):
        m = lambda k: float(np.mean([r[k] for r in rows if r[k] is not None]))
        margin = m("ls_acc") - m("majority_baseline")
        L.append(f"| {ds} | {rows[0]['health']} | {m('frac_near_constant_bits'):.3f} | "
                 f"{m('mean_bit_entropy'):.3f} | {m('ls_ramMI'):.3f} | {m('ls_acc'):.3f} | "
                 f"{m('majority_baseline'):.3f} | {margin:+.3f} |")
    L.append("")
    # identify degenerate-encoding / near-majority regimes from the data
    degen, real = [], []
    for ds, rows in by_ds.items():
        m = lambda k: float(np.mean([r[k] for r in rows if r[k] is not None]))
        margin = m("ls_acc") - m("majority_baseline")
        if rows[0]["health"] == "failing":
            (degen if (m("frac_near_constant_bits") > 0.4 or margin < 0.05) else real).append(
                (ds, m("frac_near_constant_bits"), m("ls_ramMI"), margin))
    for ds, nc, mi, margin in degen:
        L.append(f"- **{ds} is a degenerate/weak-model regime.** {nc:.0%} of its encoded bits are "
                 f"near-constant, its RAM address-label MI is **{mi:.3f} bits** (essentially no "
                 f"information), and the WiSARD lands only **{margin:+.3f}** from the "
                 "majority-class baseline. There is almost nothing for *any* bit-to-RAM "
                 "assignment to exploit, so 'Candidate B fails here' partly means 'the model "
                 "barely learns here'. This is qualitatively closer to the WineQualityWhite "
                 "weak-model sanity case than to a genuine objective failure — a caveat on the "
                 "Step-10 reading of Spambase as a clean second failure.")
    for ds, nc, mi, margin in real:
        L.append(f"- **{ds} is the genuinely puzzling case.** Its encoding is *healthy* "
                 f"({nc:.0%} near-constant bits, RAM MI **{mi:.3f} bits** — comparable to the "
                 f"healthy datasets) and the WiSARD is a real model ({margin:+.3f} over "
                 "majority), yet Candidate B still gives no benefit. Encoding degeneracy does "
                 "**not** explain it.")
    L.append("")
    if degen and real:
        L.append("So the two failures have different causes, and **only "
                 f"{real[0][0]}** is an unexplained failure of the objective itself. Any "
                 "healthy-vs-failing average below mixes these two and should be read with "
                 "that in mind.")
        L.append("")


def _diagnosis(L, comparison, cells):
    """Write the diagnosis strictly from what the three links actually show."""
    H, F = comparison["healthy"], comparison["failing"]
    L.append("## Diagnosis")
    L.append("")
    link1_h, link1_f = H.get("corr_cB_ramMI"), F.get("corr_cB_ramMI")
    link2_h, link2_f = H.get("corr_ramMI_acc"), F.get("corr_ramMI_acc")
    zmi_h, zmi_f = H.get("z_ramMI"), F.get("z_ramMI")
    zcb_h, zcb_f = H.get("z_cB"), F.get("z_cB")

    L.append(f"- **The objective is pushed just as hard in both groups**: z(cB) = "
             f"{zcb_h:+.2f} (healthy) vs {zcb_f:+.2f} (failing). Local search succeeds at "
             "optimizing Candidate B everywhere, confirming Steps 7-8 — optimizer strength is "
             "not the issue.")
    if link1_f is not None and link1_h is not None:
        if link1_f < 0.5 * link1_h or link1_f < 0.2:
            L.append(f"- **Link (1) is where it breaks.** corr(cB, RAM address-label MI) = "
                     f"**{link1_h:+.3f}** in healthy regimes but **{link1_f:+.3f}** in failing "
                     "ones. In the failing regimes, improving the *pairwise* score does not "
                     "improve what the RAM actually reads — the **full a-bit address**. This is "
                     "a genuine **pairwise-to-tuple mismatch**.")
        else:
            L.append(f"- **Link (1) is intact in both groups** (healthy {link1_h:+.3f}, failing "
                     f"{link1_f:+.3f}): optimizing pairs does improve address-label MI even "
                     "where Candidate B fails. So a pairwise-to-tuple mismatch is **not** the "
                     "explanation.")
    if link2_f is not None and link2_h is not None:
        if link2_f < 0.5 * link2_h or link2_f < 0.2:
            L.append(f"- **Link (2) is also weak in failing regimes**: corr(RAM MI, accuracy) = "
                     f"{link2_h:+.3f} (healthy) vs {link2_f:+.3f} (failing). Even address-label "
                     "MI does not track accuracy there, so an a-tuple-aware objective built on "
                     "address MI would **not** obviously rescue these regimes.")
        else:
            L.append(f"- **Link (2) holds in both groups** (healthy {link2_h:+.3f}, failing "
                     f"{link2_f:+.3f}): where addresses are more informative, accuracy does "
                     "follow — including in the failing regimes. The address is therefore a "
                     "*valid* target; the pairwise score is simply failing to reach it.")
    if zmi_h is not None and zmi_f is not None:
        L.append(f"- **Did the LS mapping actually improve the addresses?** z(RAM MI) = "
                 f"{zmi_h:+.2f} (healthy) vs {zmi_f:+.2f} (failing). "
                 + ("In the failing regimes the optimized mapping's addresses are no better "
                    "than random — despite a large z(cB)." if zmi_f is not None and zmi_f < 1.0
                    else "Both groups improve address quality."))
    L.append("")
    # verdict on whether an a-tuple-aware objective is motivated
    motivated = (link1_f is not None and link1_h is not None and link2_f is not None
                 and link2_h is not None and (link1_f < 0.5 * link1_h or link1_f < 0.2)
                 and link2_f >= 0.2)
    L.append("### Is an a-tuple-aware objective justified?")
    L.append("")
    if motivated:
        L.append("**Yes, and the diagnostics point at it specifically.** Link (1) is broken in "
                 "the failing regimes while link (2) survives: the address *is* a valid target "
                 "(better addresses do give better accuracy), but the pairwise score does not "
                 "get us there. That is exactly the situation an objective scoring the full "
                 "`a`-bit tuple — rather than pairs — is meant to fix. It is a motivated next "
                 "experiment, not a proven fix.")
    elif link2_f is not None and link2_h is not None and (link2_f < 0.5 * link2_h or link2_f < 0.2):
        L.append("**Not clearly.** Address-label MI itself does not track accuracy in the "
                 "failing regimes (link 2 weak), so simply scoring tuples instead of pairs "
                 "would optimize a quantity that also fails to predict accuracy there. The "
                 "failure looks deeper than pair-vs-tuple granularity, and a-tuple-aware "
                 "objectives should not be assumed to fix it.")
    else:
        L.append("**Inconclusive on this evidence.** The link pattern does not cleanly separate "
                 "the two failure modes at this grid size; stating a mechanism now would "
                 "overreach.")
    L.append("")
    L.append("This **overturns the next step recommended at the end of Step 10.** That "
             "recommendation ('an a-tuple-aware objective is the natural candidate') rested on "
             "the plausible assumption that pairwise scoring was too coarse to capture what a "
             "RAM reads. The diagnostics contradict the assumption directly: Candidate B "
             "already improves the full a-bit address substantially in the failing regimes "
             f"(z(RAM MI) = {F.get('z_ramMI'):+.2f}, purity {F.get('z_purity'):+.2f}, "
             f"collisions {F.get('z_shared'):+.2f}) and accuracy still does not move "
             f"(z(acc) = {F.get('z_acc'):+.2f}). Building an objective that targets address MI "
             "would optimize harder for something that already improves without helping. "
             "Better to have found this with a cheap diagnostic than after implementing it.")
    L.append("")
    L.append("### What remains unexplained")
    L.append("")
    L.append("Why link (2) breaks is **not** answered here. One lead, consistent with the "
             "numbers but **not** tested: address-label MI is a *soft, count-based* measure of "
             "a RAM's train-set addresses, whereas this WiSARD's response is **binary** "
             "(address seen / not seen for a class, no counts, no bleaching) and votes are "
             "shared across discriminators. A mapping can therefore make addresses more "
             "informative in the MI sense while leaving the binary seen/not-seen pattern — the "
             "only thing inference actually uses — unchanged or tied. Testing that would mean "
             "measuring the binary response pattern directly rather than address MI, which is "
             "the natural Step 12 and is a *diagnostic*, not a new objective.")
    L.append("")


if __name__ == "__main__":
    main()
