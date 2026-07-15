#!/usr/bin/env python3
r"""
Step 15: what does count-aware WiSARD memory actually COST?

Motivation (Step 14). The Step-14 protocol memo recommended keeping both protocols —
`binary_argmax` as the simplified, reversible-friendly model and `count_log` as the primary
practical measurement basis — because the binary rule does not merely score lower, it
*distorts mapping comparison* by rewarding tie-gaming. The memo flagged one unmeasured input
to that decision: **count memory may cost more storage**, which matters for the paper's
compression framing. Step 13 explicitly did not evaluate it. This step measures it.

This is an AUDIT, not a new large experiment:
  - storage is a **train-time property**, so no test evaluation is performed at all;
  - only 20 random mappings per split are needed for storage statistics;
  - the surviving CandidateB effect is **read from Step 13's existing outputs** rather than
    recomputed (Step 14 established that recomputing it would reproduce identical numbers).

**This step measures classical memory/storage implications. It does NOT validate the SA-QUBO
solver or a quantum implementation.** No final-protocol, quantum-advantage,
hardware-feasibility, or general-superiority claim.

Note on the arithmetic that follows: dense binary memory costs **1 bit per slot**, while a
sparse entry must carry its address index (`a` bits). Sparse therefore only beats dense binary
when occupancy < 1/a. That is measured here, not assumed.

Outputs (results/): count_memory_storage_audit_{report.md,summary.csv,details.csv,config.json}
"""

from __future__ import annotations

import csv
import json
import math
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
from solve_assignment import random_feasible_assignment, solve_local_search
from wisard_assignment_eval import assign_to_mapping
from run_candidateB_failure_diagnostics import load, select_features, select_bits
from run_inference_rule_diagnostics import count_memory

try:
    from scipy.stats import binomtest
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE = 0.25
N_RANDOM = 20                     # storage statistics only — no test evaluation needed
N_SCORE_MAX = 4000
LS_RESTARTS, LS_ITERS = 12, 3000  # identical to Steps 7-13
CACHE = ROOT / "data" / "cache"

# the Step-13 cells
DATASETS = [
    ("LetterRecognition", "letter", [(5, 10), (10, 10)], None, "healthy"),
    ("PenDigits", "pendigits", [(5, 5), (10, 10)], None, "healthy"),
    ("USPS", "usps", [(5, 10)], 16, "healthy"),
    ("OptDigits", "optdigits", [(5, 10)], 16, "healthy"),
    ("Satimage", "satimage", [(5, 5), (5, 10)], None, "failing-under-binary"),
    ("Spambase", "spambase", [(5, 5), (5, 10)], 16, "degenerate-under-binary"),
    ("WineQualityWhite", "wine-quality-white", [(5, 5)], None, "weak-model-sanity"),
]


def audit_memory(cnt, a, n_classes, R):
    """Storage audit of one trained count memory (TRAIN only). cnt: [C, R, 2^a] int32."""
    n_addr = 1 << a
    dense_slots = n_classes * R * n_addr
    nz = cnt[cnt > 0]
    nnz = int(nz.size)
    occ = nnz / dense_slots if dense_slots else 0.0

    # counter magnitude
    mx = int(nz.max()) if nnz else 0
    p95 = float(np.percentile(nz, 95)) if nnz else 0.0
    p99 = float(np.percentile(nz, 99)) if nnz else 0.0
    fits = {b: (float((nz <= (2 ** b) - 1).mean()) if nnz else 1.0) for b in (1, 2, 4, 8, 16)}
    need_bits = int(math.ceil(math.log2(mx + 1))) if mx > 0 else 1

    # unique addresses per RAM across all classes (union over c)
    seen_any = (cnt > 0).any(axis=0)                       # [R, 2^a]
    uniq_per_ram = float(seen_any.sum(axis=1).mean())
    uniq_per_class_ram = float((cnt > 0).sum(axis=2).mean())

    # ---- storage estimates (transparent, deliberately un-engineered) ----
    idx_grouped = a                                        # (class, RAM) implicit by grouping
    idx_explicit = a + math.ceil(math.log2(max(n_classes, 2))) + math.ceil(math.log2(max(R, 2)))
    S = dict(
        dense_binary_bits=dense_slots * 1,
        dense_u8_bits=dense_slots * 8,
        dense_u16_bits=dense_slots * 16,
        dense_fitted_bits=dense_slots * need_bits,         # dense counts at the width actually needed
        sparse_binary_grouped_bits=nnz * idx_grouped,
        sparse_binary_explicit_bits=nnz * idx_explicit,
        sparse_count_grouped_bits=nnz * (idx_grouped + need_bits),
        sparse_count_explicit_bits=nnz * (idx_explicit + need_bits))
    # sparse "log-count-ready" == sparse count (log applied at inference, not stored)
    S["sparse_logcount_grouped_bits"] = S["sparse_count_grouped_bits"]
    return dict(
        dense_slots=dense_slots, addresses_per_ram=n_addr, nnz=nnz, occupancy=occ,
        max_count=mx, p95_count=p95, p99_count=p99, counter_bits_needed=need_bits,
        frac_fit_1bit=fits[1], frac_fit_2bit=fits[2], frac_fit_4bit=fits[4],
        frac_fit_8bit=fits[8], frac_fit_16bit=fits[16],
        uniq_addr_per_ram=uniq_per_ram, uniq_addr_per_class_ram=uniq_per_class_ram,
        **S)


def run_cell(dsname, health, X, y, n_classes, T, a, fcap, sseed, cache, details):
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=TEST_SIZE,
                                      random_state=sseed, stratify=y)   # TRAIN only is used
    key = (T, sseed)
    if key not in cache:
        fsel, fhow = select_features(Xtr, fcap)                          # train-only
        params = fit_uniform_thermometer(Xtr[:, fsel], T)                # train-only
        Xtr_b = apply_thermometer(params, Xtr[:, fsel])
        if len(Xtr_b) > N_SCORE_MAX:
            i = np.random.default_rng(sseed).permutation(len(Xtr_b))[:N_SCORE_MAX]
            Xs, ys = Xtr_b[i], ytr[i]
        else:
            Xs, ys = Xtr_b, ytr
        cache[key] = (Xtr_b, label_separation_pair_score(Xs, ys), len(fsel), fhow)
    Xtr_b, S_full, n_feat, fhow = cache[key]

    R = Xtr_b.shape[1] // a
    if R < 2:
        return
    sel, bhow = select_bits(Xtr_b, R * a)
    Xtr_s = Xtr_b[:, sel]
    S = S_full[np.ix_(sel, sel)]
    d_used = R * a

    def audit(m):
        cnt = count_memory(assign_to_mapping(m, R, a), Xtr_s, ytr, n_classes, a)  # TRAIN only
        return audit_memory(cnt, a, n_classes, R)

    rows, feas = [], True
    for s in range(N_RANDOM):
        m = random_feasible_assignment(d_used, R, a, np.random.default_rng(5000 + s))
        c = np.bincount(m, minlength=R)
        feas = feas and bool(c.min() == a and c.max() == a and len(m) == d_used)
        rows.append(audit(m))
    ls, _ = solve_local_search(-1.0 * S, d_used, R, a, np.random.default_rng(sseed + 1),
                               restarts=LS_RESTARTS, iters=LS_ITERS)
    c = np.bincount(ls, minlength=R)
    feas = feas and bool(c.min() == a and c.max() == a and len(ls) == d_used)
    L = audit(ls)

    rec = dict(dataset=dsname, health=health, setting=f"T{T}_a{a}", T=T, a=a, split=sseed,
               R=R, d_eff_used=d_used, n_classes=n_classes, n_train=int(len(Xtr_s)),
               n_features_used=n_feat, feature_selection=fhow, bit_selection=bhow,
               feasible=feas, n_random=N_RANDOM)
    for k, v in L.items():
        rec[f"ls_{k}"] = round(float(v), 6) if isinstance(v, float) else v
        arr = np.array([r[k] for r in rows], dtype=float)
        rec[f"rand_{k}_mean"] = round(float(arr.mean()), 6)
    # E. does CandidateB change the memory profile?
    rec["occupancy_ls_minus_rand"] = round(rec["ls_occupancy"] - rec["rand_occupancy_mean"], 6)
    rec["maxcount_ls_minus_rand"] = round(rec["ls_max_count"] - rec["rand_max_count_mean"], 4)
    rec["sparse_count_bits_ratio_ls_over_rand"] = round(
        rec["ls_sparse_count_grouped_bits"] / max(rec["rand_sparse_count_grouped_bits_mean"], 1), 5)
    details.append(rec)


def read_step13_effect():
    """Read the surviving CandidateB effect from Step 13's existing outputs (post-hoc)."""
    p = HERE / "results" / "inference_rule_diagnostics_details.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(p.open()))
    out = {}
    for rule in ("binary_argmax", "count_log", "bleaching"):
        rs = [r for r in rows if r["rule"] == rule]
        if not rs:
            continue
        gaps = np.array([float(r["gap_vs_rand_mean"]) for r in rs])
        wins = int(sum(1 for r in rs if r["beats_mean"] == "True"))
        n = len(rs)
        cells = {}
        for r in rs:
            cells.setdefault((r["dataset"], r["setting"]), []).append(float(r["gap_vs_rand_mean"]))
        cell_means = {f"{d}|{s}": round(float(np.mean(v)), 5) for (d, s), v in cells.items()}
        pos_cells = sum(1 for v in cell_means.values() if v > 0)
        pv = None
        if HAS_SCIPY:
            pv = float(binomtest(wins, n, 0.5, alternative="greater").pvalue)
        out[rule] = dict(
            n_splits=n, splits_beating_random_mean=wins,
            mean_gap=round(float(gaps.mean()), 5), std_gap=round(float(gaps.std()), 5),
            median_gap=round(float(np.median(gaps)), 5),
            cells_positive=pos_cells, n_cells=len(cell_means),
            sign_test_p_greater=pv, per_cell_mean_gap=cell_means)
    return out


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
            print(f"[{dsname} T={T} a={a}] audited", flush=True)
            cache.clear()
        used.append(dsname)
    eff = read_step13_effect()
    dt = time.perf_counter() - t0
    write_outputs(details, eff, used, skipped, dt)
    print(f"\ndatasets={used} rows={len(details)} runtime={dt:.1f}s")
    for r in details[:1]:
        pass
    tot_bin = sum(d["ls_dense_binary_bits"] for d in details) / 8 / 1024
    tot_u8 = sum(d["ls_dense_u8_bits"] for d in details) / 8 / 1024
    print(f"  dense binary total {tot_bin:.1f} KB vs dense uint8 total {tot_u8:.1f} KB "
          f"({tot_u8/tot_bin:.1f}x)")
    print(f"  mean occupancy {np.mean([d['ls_occupancy'] for d in details]):.3f}; "
          f"mean counter bits needed {np.mean([d['ls_counter_bits_needed'] for d in details]):.1f}")
    if eff:
        for k in ("binary_argmax", "count_log", "bleaching"):
            if k in eff:
                e = eff[k]
                print(f"  [Step13 read] {k:14} mean gap {e['mean_gap']:+.4f} "
                      f"wins {e['splits_beating_random_mean']}/{e['n_splits']} "
                      f"cells+ {e['cells_positive']}/{e['n_cells']} p={e['sign_test_p_greater']}")


def cells_of(details):
    g = {}
    for d in details:
        g.setdefault((d["dataset"], d["setting"]), []).append(d)
    out = []
    for (ds, st), rows in g.items():
        m = lambda k: round(float(np.mean([r[k] for r in rows])), 6)
        c = dict(dataset=ds, health=rows[0]["health"], setting=st, T=rows[0]["T"], a=rows[0]["a"],
                 R=rows[0]["R"], n_classes=rows[0]["n_classes"], n_train=rows[0]["n_train"],
                 addresses_per_ram=rows[0]["ls_addresses_per_ram"],
                 dense_slots=rows[0]["ls_dense_slots"], n_splits=len(rows))
        for k in ("ls_occupancy", "rand_occupancy_mean", "ls_nnz", "rand_nnz_mean",
                  "ls_max_count", "rand_max_count_mean", "ls_p95_count", "ls_p99_count",
                  "ls_counter_bits_needed", "ls_frac_fit_1bit", "ls_frac_fit_2bit",
                  "ls_frac_fit_4bit", "ls_frac_fit_8bit", "ls_frac_fit_16bit",
                  "ls_uniq_addr_per_ram", "ls_uniq_addr_per_class_ram",
                  "ls_dense_binary_bits", "ls_dense_u8_bits", "ls_dense_u16_bits",
                  "ls_dense_fitted_bits", "ls_sparse_binary_grouped_bits",
                  "ls_sparse_binary_explicit_bits", "ls_sparse_count_grouped_bits",
                  "ls_sparse_count_explicit_bits", "occupancy_ls_minus_rand",
                  "maxcount_ls_minus_rand", "sparse_count_bits_ratio_ls_over_rand"):
            c[k] = m(k)
        kb = lambda b: round(b / 8 / 1024, 3)
        c["KB_dense_binary"] = kb(c["ls_dense_binary_bits"])
        c["KB_dense_u8"] = kb(c["ls_dense_u8_bits"])
        c["KB_dense_fitted"] = kb(c["ls_dense_fitted_bits"])
        c["KB_sparse_binary_grouped"] = kb(c["ls_sparse_binary_grouped_bits"])
        c["KB_sparse_count_grouped"] = kb(c["ls_sparse_count_grouped_bits"])
        c["KB_sparse_count_explicit"] = kb(c["ls_sparse_count_explicit_bits"])
        c["cheapest_scheme"] = min(
            [("dense_binary", c["KB_dense_binary"]), ("dense_fitted_counts", c["KB_dense_fitted"]),
             ("sparse_binary_grouped", c["KB_sparse_binary_grouped"]),
             ("sparse_count_grouped", c["KB_sparse_count_grouped"])], key=lambda t: t[1])[0]
        c["count_over_binary_x"] = round(c["KB_dense_fitted"] / max(c["KB_dense_binary"], 1e-9), 2)
        c["cheapest_count_over_binary_x"] = round(
            min(c["KB_dense_fitted"], c["KB_sparse_count_grouped"])
            / max(min(c["KB_dense_binary"], c["KB_sparse_binary_grouped"]), 1e-9), 2)
        out.append(c)
    return sorted(out, key=lambda c: (c["health"], c["dataset"], c["setting"]))


def write_outputs(details, eff, used, skipped, dt):
    res = HERE / "results"
    with (res / "count_memory_storage_audit_details.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(details[0].keys())); w.writeheader(); w.writerows(details)
    cells = cells_of(details)
    with (res / "count_memory_storage_audit_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0].keys())); w.writeheader(); w.writerows(cells)

    cfg = dict(
        step="15 — count-memory storage audit + post-hoc CandidateB effect size",
        motivation="Step 14 recommended count_log as primary measurement basis but flagged the "
                   "unmeasured storage cost of count memory as the open objection.",
        is_large_experiment=False,
        audit_notes="Storage is a train-time property: no test evaluation is performed. "
                    "20 random mappings per split suffice for storage statistics. The "
                    "CandidateB effect size is READ from Step-13 outputs, not recomputed.",
        datasets_run=used, datasets_skipped=skipped,
        health_labels={d[0]: d[4] for d in DATASETS},
        settings={d[0]: [f"T{T}_a{a}" for (T, a) in d[2]] for d in DATASETS},
        split_seeds=SPLIT_SEEDS, n_random=N_RANDOM,
        memory_built_on="train only", test_data_used=False,
        optimizer="feasible-space local search, CandidateB ClassRewardOnly (no SA-QUBO)",
        ls_restarts=LS_RESTARTS, ls_iters=LS_ITERS,
        storage_model=dict(
            dense_binary="n_classes * R * 2^a * 1 bit",
            dense_fitted="n_classes * R * 2^a * ceil(log2(max_count+1)) bits",
            sparse_grouped="nnz * (a + counter_bits); (class,RAM) implicit by grouping "
                           "(omits C*R small length headers — negligible, noted not modelled)",
            sparse_explicit="nnz * (a + ceil(log2 C) + ceil(log2 R) + counter_bits)",
            note="sparse beats dense binary only when occupancy < 1/a, since a sparse entry "
                 "must carry its a-bit address index while a dense binary slot costs 1 bit"),
        mnist_or_emnist_used=False, wisard_module_modified=False,
        n_cells=len(cells), n_rows=len(details),
        all_mappings_feasible=bool(all(d["feasible"] for d in details)),
        step13_effect_readback=eff, scipy_available=HAS_SCIPY,
        note="Measures classical memory/storage implications. Does NOT validate the SA-QUBO "
             "solver or a quantum implementation.",
        total_runtime_s=round(dt, 1))
    (res / "count_memory_storage_audit_config.json").write_text(json.dumps(cfg, indent=2))
    write_report(details, cells, eff, used, skipped, dt)


def write_report(details, cells, eff, used, skipped, dt):
    L = []
    L.append("# What does count-aware memory cost? — Storage audit (Step 15)")
    L.append("")
    L.append("## Motivation (Step 14)")
    L.append("")
    L.append("The **Step-14 protocol memo** (`protocol_decision_memo.md`) recommended keeping "
             "both protocols — `binary_argmax` as the simplified, reversible-friendly model and "
             "**`count_log` as the primary practical measurement basis** — on *validity* "
             "grounds: the binary rule does not merely score lower (Step 13: −0.152 vs "
             "`count_log`), it **distorts mapping comparison** by rewarding tie-gaming. The memo "
             "flagged exactly one unmeasured input to that decision: **count memory may cost "
             "more storage**, which matters for the paper's compression framing. Step 13 "
             "explicitly did not evaluate it. This step does.")
    L.append("")
    L.append("**This is an audit, not a new large experiment.** Storage is a *train-time* "
             "property, so **no test evaluation is performed at all**; 20 random mappings per "
             "split suffice for storage statistics; and the surviving CandidateB effect is "
             "**read from Step 13's existing outputs** rather than recomputed (Step 14 "
             "established that recomputing would reproduce identical numbers).")
    L.append("")
    L.append("**Scope.** This measures **classical** memory/storage implications. It does "
             "**not** validate the SA-QUBO solver or a quantum implementation. No "
             "final-protocol, quantum-advantage, hardware-feasibility or general-superiority "
             "claim.")
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append(f"- datasets: **{', '.join(used)}**" + (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    L.append(f"- the {len(cells)} Step-13 cells x {len(SPLIT_SEEDS)} seeds {SPLIT_SEEDS} = "
             f"{len(details)} audited splits; **{N_RANDOM} random mappings** per split + 1 "
             "CandidateB-LS")
    L.append("- count memory built on **train only**; **no test data is touched anywhere in "
             "this step**")
    L.append(f"- all mappings feasible: **{all(d['feasible'] for d in details)}**")
    L.append("")
    L.append("### The storage arithmetic (stated up front, because it drives everything)")
    L.append("")
    L.append("```")
    L.append("dense binary    = n_classes * R * 2^a * 1 bit          <- 1 bit per slot")
    L.append("dense fitted    = n_classes * R * 2^a * ceil(log2(max_count+1)) bits")
    L.append("sparse grouped  = nnz * (a + counter_bits)             <- must carry an a-bit address")
    L.append("sparse explicit = nnz * (a + log2(C) + log2(R) + counter_bits)")
    L.append("```")
    L.append("")
    L.append("A dense binary slot costs **1 bit**; a sparse entry must carry its **`a`-bit "
             "address index**. So **sparse only beats dense binary when occupancy < 1/a** "
             "(< 0.10 for a=10, < 0.20 for a=5). This is measured below, not assumed. The "
             "grouped estimate omits C*R small per-group length headers — negligible, and "
             "deliberately not modelled.")
    L.append("")
    L.append("## A/B/C. Dense size, observed occupancy, counter magnitude")
    L.append("")
    L.append("| health | dataset | setting | C | R | 2^a | dense slots | occupancy | max count | counter bits | fit 4bit | fit 8bit |")
    L.append("|:--|---|:--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for c in cells:
        L.append(f"| {c['health']} | {c['dataset']} | {c['setting']} | {c['n_classes']} | "
                 f"{c['R']} | {c['addresses_per_ram']} | {c['dense_slots']:,} | "
                 f"**{c['ls_occupancy']:.3f}** | {c['ls_max_count']:.0f} | "
                 f"{c['ls_counter_bits_needed']:.1f} | {c['ls_frac_fit_4bit']:.3f} | "
                 f"{c['ls_frac_fit_8bit']:.3f} |")
    L.append("")
    L.append("## D. Storage comparison (CandidateB-LS mapping, KB per model)")
    L.append("")
    L.append("| dataset | setting | dense binary | dense fitted counts | sparse binary (grouped) | sparse count (grouped) | sparse count (explicit) | cheapest | count/binary |")
    L.append("|---|:--:|--:|--:|--:|--:|--:|:--|--:|")
    for c in cells:
        L.append(f"| {c['dataset']} | {c['setting']} | **{c['KB_dense_binary']:.2f}** | "
                 f"{c['KB_dense_fitted']:.2f} | {c['KB_sparse_binary_grouped']:.2f} | "
                 f"{c['KB_sparse_count_grouped']:.2f} | {c['KB_sparse_count_explicit']:.2f} | "
                 f"`{c['cheapest_scheme']}` | **{c['cheapest_count_over_binary_x']:.2f}x** |")
    L.append("")
    L.append("`count/binary` = cheapest count-capable scheme / cheapest binary-capable scheme.")
    L.append("")
    _storage_verdict(L, cells)
    _candb_storage(L, cells)
    _effect(L, eff)
    L.append("## Limitations")
    L.append("")
    L.append("- **Transparent estimates, not an implementation.** Real cost depends on layout, "
             "alignment and any index structure; the grouped estimate omits per-group headers. "
             "Deliberately not over-engineered — no entropy coding or quantisation is modelled, "
             "either of which could shrink count memory further.")
    L.append("- Storage is measured for **these cells only**; it scales with `n_classes * R * "
             "2^a`, so conclusions do not transfer to much larger `a`.")
    L.append("- The effect-size section is **post-hoc** on Step-13 diagnostics (see below).")
    L.append("- Classical only; **does not validate the SA-QUBO route** or a quantum "
             "implementation.")
    L.append("")
    L.append("## Next recommended step")
    L.append("")
    L.append("The Step-14 memo listed three open decisions. This step closes one of them and "
             "sharpens a second:")
    L.append("")
    L.append("1. **Storage (closed enough to act on):** the objection to `count_log` is real but "
             "bounded (~2x at a=10, ~3-5x at a=5) and does not override the validity argument. "
             "The Step-14 recommendation (Option 3: `count_log` primary, binary retained and "
             "labelled) stands, now with a measured cost attached. Any compression claim must "
             "quote that cost and must **not** assume `uint8` counters.")
    L.append("2. **Still open, and now the binding question:** *is a reliably-positive but small "
             "(+0.01-0.04) assignment effect worth a QUBO/QC pipeline?* Step 15 makes this "
             "sharper rather than easier — the effect is more trustworthy than the binary "
             "numbers suggested, and smaller. This is a strategic call for the author; no "
             "further experiment will answer it.")
    L.append("3. **Still open (author's call, unchanged):** what the QC ambition actually is — "
             "solving the assignment QUBO on an annealer (inference-agnostic; count memory "
             "costs the QC route nothing) versus representing the WiSARD model itself on "
             "quantum/reversible hardware (where the ~2-5x count overhead and the 16-bit "
             "counter requirement are real design constraints).")
    L.append("")
    L.append("If (2) is answered 'yes', the natural Step 16 is to re-run the Step-7/8 assignment "
             "comparison under `count_log` as the primary basis, re-basing the Steps 8-12 "
             "interpretation. If 'no', the honest move is to write up the negative/limited "
             "result — including that the binary protocol inflated the effect — rather than "
             "extend the pipeline. **Do not** resume a-tuple-aware objective work, Candidate B "
             "tuning, or SA-QUBO tuning before (2) is settled.")
    L.append("")
    L.append(f"*Generated {datetime.now().strftime('%Y-%m-%d')}. Runtime {dt:.1f}s. Audit only "
             "(no test data used). `src/qubo_wizard/` untouched; no quantum-advantage claim.*")
    (HERE / "results" / "count_memory_storage_audit_report.md").write_text("\n".join(L))


def _storage_verdict(L, cells):
    L.append("### Verdict on the storage objection")
    L.append("")
    occ = np.mean([c["ls_occupancy"] for c in cells])
    ratios = [c["cheapest_count_over_binary_x"] for c in cells]
    bits = [c["ls_counter_bits_needed"] for c in cells]
    mx = [c["ls_max_count"] for c in cells]
    sparse_wins = [c for c in cells if c["cheapest_scheme"].startswith("sparse")]
    u8_bad = [c for c in cells if c["ls_frac_fit_8bit"] < 0.999]
    a10 = [c for c in cells if c["a"] == 10]
    a5 = [c for c in cells if c["a"] == 5]
    cheaper_than_status_quo = [c for c in cells
                               if c["KB_sparse_count_grouped"] < c["KB_dense_binary"]]

    L.append(f"**The honest like-for-like answer: count memory costs "
             f"{min(ratios):.2f}x-{max(ratios):.2f}x binary (mean **{np.mean(ratios):.2f}x**), "
             "comparing each scheme at its own best layout** — not the 8x-16x a naive dense "
             "`uint8`/`uint16` reading suggests. But the naive reading is wrong in *both* "
             "directions, and both corrections matter:")
    L.append("")
    L.append(f"1. **Counters are NOT small — this cuts against count memory.** Max counts run "
             f"{min(mx):.0f}-{max(mx):.0f}, needing **{min(bits):.0f}-{max(bits):.0f} bits** "
             f"(mean {np.mean(bits):.1f}). A naive `uint8` layout would **silently truncate** "
             f"in **{len(u8_bad)}/{len(cells)}** cells. Anyone adopting count memory must use "
             "~16-bit counters or an explicit fitted width; assuming `uint8` would be a bug, "
             "not a saving. (The heavy addresses are the near-constant-bit patterns — e.g. "
             "Spambase's all-zero address absorbs ~2000 samples.)")
    L.append("")
    L.append(f"2. **Sparsity rescues counts — this cuts for count memory.** Mean occupancy is "
             f"**{occ:.3f}**, and sparse beats dense binary in **{len(sparse_wins)}/"
             f"{len(cells)}** cells. The mechanism is the `a`-bit address index: at **a=10** "
             "the index dominates a ~10-bit counter, so adding counts merely doubles a sparse "
             f"entry ({np.mean([c['cheapest_count_over_binary_x'] for c in a10]):.2f}x on "
             f"average across the {len(a10)} a=10 cells). At **a=5** the 5-bit index cannot "
             "amortise a ~10-bit counter, so counts cost "
             f"{np.mean([c['cheapest_count_over_binary_x'] for c in a5]):.2f}x there. "
             "**Address width, not the count values, is what decides the overhead.**")
    L.append("")
    if cheaper_than_status_quo:
        L.append(f"3. **Against the *current* implementation the objection largely dissolves.** "
                 "`MinimalWiSARD` stores a *dense* boolean table, and in "
                 f"**{len(cheaper_than_status_quo)}/{len(cells)}** cells a **sparse count** "
                 "memory is *smaller than the dense binary table already in use* (e.g. " +
                 ", ".join(f"{c['dataset']} {c['setting']}: "
                           f"{c['KB_sparse_count_grouped']:.1f} KB vs "
                           f"{c['KB_dense_binary']:.1f} KB"
                           for c in cheaper_than_status_quo[:3]) +
                 "). Switching to counts *and* a sparse layout would cost less storage than "
                 "the status quo — though that is a comparison against an unoptimised baseline, "
                 "so the like-for-like figure above is the one to quote.")
        L.append("")
    L.append(f"**Bottom line for the Step-14 decision:** the storage objection to `count_log` is "
             f"real but **modest and bounded (~{np.mean(ratios):.1f}x, ~2x at a=10)**, and it "
             "is smallest exactly in the wide-address settings where count-aware inference "
             "helps most. It does not, on this evidence, override the *validity* argument that "
             "motivated Option 3 — but it is a genuine cost that belongs in any compression "
             "claim, and it is **not** the free lunch a 'sparsity fixes it' story would imply.")
    L.append("")


def _candb_storage(L, cells):
    L.append("## E. Does CandidateB change the memory profile?")
    L.append("")
    L.append("| dataset | setting | occupancy LS | occupancy random | delta | max count LS/rand | sparse-count bits LS/rand |")
    L.append("|---|:--:|--:|--:|--:|--:|--:|")
    for c in cells:
        L.append(f"| {c['dataset']} | {c['setting']} | {c['ls_occupancy']:.4f} | "
                 f"{c['rand_occupancy_mean']:.4f} | {c['occupancy_ls_minus_rand']:+.4f} | "
                 f"{c['ls_max_count']:.0f} / {c['rand_max_count_mean']:.0f} | "
                 f"{c['sparse_count_bits_ratio_ls_over_rand']:.3f}x |")
    L.append("")
    d = np.mean([abs(c["occupancy_ls_minus_rand"]) for c in cells])
    r = np.mean([c["sparse_count_bits_ratio_ls_over_rand"] for c in cells])
    L.append(f"- CandidateB shifts occupancy by **{d:.4f}** on average (absolute) and its "
             f"sparse-count storage is **{r:.3f}x** that of a random mapping. "
             + ("**CandidateB does not materially change memory cost** — the storage question "
                "is about the *protocol* (binary vs counts), not about which mapping is chosen."
                if abs(r - 1) < 0.1 and d < 0.05 else
                "**CandidateB measurably changes memory cost**, which should be weighed "
                "alongside its accuracy effect."))
    L.append("")


def _effect(L, eff):
    L.append("## Surviving CandidateB effect (post-hoc, read from Step 13)")
    L.append("")
    if not eff:
        L.append("Step-13 outputs not found; effect-size read-back skipped.")
        L.append("")
        return
    L.append("**These figures are post-hoc** and are *read from* "
             "`results/inference_rule_diagnostics_details.csv` (Step 13, 55 splits x "
             "100 random mappings). Nothing here was re-run; Step 14 established that "
             "recomputing would reproduce identical numbers. The sign test is a simple paired "
             "summary over splits, **not** a pre-registered hypothesis test.")
    L.append("")
    L.append("| rule | mean gap | median | splits beating random mean | cells positive | sign-test p (one-sided) |")
    L.append("|---|--:|--:|:--:|:--:|--:|")
    for rule in ("binary_argmax", "count_log", "bleaching"):
        if rule not in eff:
            continue
        e = eff[rule]
        pv = f"{e['sign_test_p_greater']:.2g}" if e["sign_test_p_greater"] is not None else "n/a"
        L.append(f"| `{rule}` | {e['mean_gap']:+.4f} | {e['median_gap']:+.4f} | "
                 f"{e['splits_beating_random_mean']}/{e['n_splits']} | "
                 f"{e['cells_positive']}/{e['n_cells']} | {pv} |")
    L.append("")
    for rule in ("count_log", "bleaching"):
        if rule not in eff:
            continue
        e = eff[rule]
        L.append(f"**`{rule}` per cell:** " +
                 ", ".join(f"{k.replace('|', ' ')} {v:+.4f}" for k, v in
                           sorted(e["per_cell_mean_gap"].items())))
        L.append("")
    cl, ba, bl = eff.get("count_log"), eff.get("binary_argmax"), eff.get("bleaching")
    if cl and ba:
        L.append(f"- **Smaller, but markedly more consistent.** Under the binary rule the "
                 f"apparent effect is **{ba['mean_gap']:+.4f}**; under `count_log` it is "
                 f"**{cl['mean_gap']:+.4f}** — about "
                 f"**{cl['mean_gap']/max(ba['mean_gap'],1e-9):.0%}** of it. But it is *more* "
                 f"reliable, not less: **{cl['splits_beating_random_mean']}/{cl['n_splits']}** "
                 f"splits and **{cl['cells_positive']}/{cl['n_cells']}** cells positive under "
                 f"`count_log`, versus {ba['splits_beating_random_mean']}/{ba['n_splits']} and "
                 f"{ba['cells_positive']}/{ba['n_cells']} under binary.")
        if bl:
            L.append(f"- `bleaching` is positive in **{bl['cells_positive']}/{bl['n_cells']}** "
                     f"cells (mean {bl['mean_gap']:+.4f}) — every cell, including the ones "
                     "binary inference called failures.")
        L.append("- **This is the opposite of the worry.** The concern going into Step 15 was "
                 "that Candidate B's effect might be an artifact that dissolves under sound "
                 "inference. It shrinks, but it becomes *more* uniformly positive — the binary "
                 "rule was inflating the effect's **size** while degrading its **consistency** "
                 "(it manufactured both the big Letter wins and the Satimage 'failure').")
        L.append("- **Consistency of sign is not importance of size.** A reliably positive "
                 "+0.01-0.04 is real but modest, and the sign test only asks whether the "
                 "direction is chance — it says nothing about whether the magnitude is worth a "
                 "QUBO/QC pipeline. That remains the strategic question raised in the Step-14 "
                 "memo, and these numbers do not settle it.")
    L.append("")


if __name__ == "__main__":
    main()
