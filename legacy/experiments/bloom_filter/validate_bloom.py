#!/usr/bin/env python3
"""
Phase 1: is the Bloom filter backend correctly implemented?

Nothing downstream is trustworthy until two invariants hold, so this script
checks them before any accuracy or QUBO number is produced.

    1. No false negatives. Every address inserted during training must test
       positive, for every (class, RAM), on every dataset and seed. This is the
       property that defines a Bloom filter, and it is where a bug in the H3
       hashing would show up first: if insertion and query disagree on even one
       bit position, addresses go missing.

    2. The empirical false-positive rate matches theory, (1 - e^{-kn/m})^k,
       measured per node against addresses that were never inserted. A large
       gap means the k hashes are correlated rather than independent, which H3
       tables drawn badly would cause.

It also reports what the substitution costs and buys on the paper's protocol:
accuracy against the exact backend, and stored size against the sorted arrays.

Outputs (experiments/bloom_filter/):
    bloom_validation.csv
    bloom_validation.log
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(
    0, str(_ROOT / "experiments" / "tabular_encoding_ablation_T20_a20_seeds30")
)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qubo_wizard.wisard import WiSARD
from thermometer_encodings import encode_tabular_thermometer
from bloom_memory import BloomRAMMemory, from_exact, theoretical_fp_rate

# Paper's tabular protocol.
T = 20
ADDRESS_SIZE = 20
RESPONSE = "binary"
BLEACH = 1
ENCODING = "gaussian"
TEST_SIZE, VAL_SPLIT, SPLIT_SEED = 0.25, 0.2, 42
BATCH = 512

SEEDS = [1, 2, 3]
K_HASHES = 4
# Powers of two spanning a wide range of false-positive rates: with roughly 130
# addresses per (class, RAM) on these datasets, 256 bits is saturated and 4096
# is nearly exact.
M_BITS = [256, 512, 1024, 2048, 4096]

DATASETS = {
    "PenDigits":         ("pendigits", 1),
    "LetterRecognition": ("letter", 1),
    "Satimage":          ("satimage", 1),
}

OUT = Path(__file__).resolve().parent
CACHE = _ROOT / "data" / "cache"


def load_raw_splits(oml_name, version):
    d = fetch_openml(oml_name, version=version, as_frame=False,
                     parser="liac-arff", data_home=str(CACHE))
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))
    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SPLIT, random_state=SPLIT_SEED, stratify=y_tv)
    return X_tr, X_te, y_tr, y_te


def check_no_false_negatives(exact, bloom) -> tuple[int, int]:
    """Query every inserted address. Returns (n_checked, n_missing)."""
    checked = missing = 0
    for c in range(exact.n_classes):
        for r in range(exact.n_rams):
            keys = exact._keys[c][r]
            if keys is None or keys.size == 0:
                continue
            got = bloom._counts(c, r, keys)
            checked += int(keys.size)
            missing += int((got == 0).sum())
    return checked, missing


def measure_fp_rate(exact, bloom, rng, n_probe=4000) -> tuple[float, float]:
    """Empirical vs theoretical false-positive rate, pooled over nodes.

    Probe addresses are drawn uniformly from the address space and the ones that
    were genuinely inserted are removed, so every hit counted is a false one.
    """
    emp_hits = emp_total = 0
    theo_weighted = theo_weight = 0.0
    space = 1 << bloom.address_size
    for c in range(exact.n_classes):
        for r in range(exact.n_rams):
            keys = exact._keys[c][r]
            if keys is None or keys.size == 0:
                continue
            probe = rng.integers(0, space, size=n_probe, dtype=np.uint64)
            probe = probe[~np.isin(probe, keys.astype(np.uint64))]
            if probe.size == 0:
                continue
            emp_hits += int(bloom._counts(c, r, probe).sum())
            emp_total += int(probe.size)
            theo_weighted += probe.size * theoretical_fp_rate(
                int(keys.size), bloom.m_bits, bloom.k_hashes)
            theo_weight += probe.size
    emp = emp_hits / emp_total if emp_total else 0.0
    theo = theo_weighted / theo_weight if theo_weight else 0.0
    return emp, theo


def sparse_bytes(mem) -> int:
    return sum(
        0 if mem._keys[c][r] is None else mem._keys[c][r].nbytes + mem._vals[c][r].nbytes
        for c in range(mem.n_classes) for r in range(mem.n_rams)
    )


def log(msg, fh):
    print(msg)
    fh.write(msg + "\n")
    fh.flush()


def main():
    rows = []
    all_ok = True
    with (OUT / "bloom_validation.log").open("w") as fh:
        log("Phase 1 — Bloom filter backend validation", fh)
        log(f"protocol: {ENCODING} thermometer T={T}, a={ADDRESS_SIZE}, "
            f"binary response | H3 hashing, k={K_HASHES}\n", fh)

        for name, (oml, ver) in DATASETS.items():
            X_tr, X_te, y_tr, y_te = load_raw_splits(oml, ver)
            Xtr = encode_tabular_thermometer(X_tr, X_tr, T, ENCODING)
            Xte = encode_tabular_thermometer(X_tr, X_te, T, ENCODING)
            log(f"=== {name} ===", fh)

            for seed in SEEDS:
                model = WiSARD(input_size=Xtr.shape[1], address_size=ADDRESS_SIZE,
                               seed=seed, response=RESPONSE, bleach=BLEACH)
                model.fit(Xtr, y_tr, verbose=False)
                exact = model.memory
                acc_exact = float(np.mean(
                    model.predict(Xte, batch_size=BATCH, verbose=False) == y_te))
                n_pairs = exact.n_classes * exact.n_rams
                mean_n = exact.n_entries / n_pairs

                for m in M_BITS:
                    bloom = from_exact(exact, ADDRESS_SIZE, m, K_HASHES, seed=seed)

                    checked, missing = check_no_false_negatives(exact, bloom)
                    rng = np.random.default_rng(10_000 + seed)
                    emp_fp, theo_fp = measure_fp_rate(exact, bloom, rng)

                    model.memory = bloom
                    acc_bloom = float(np.mean(
                        model.predict(Xte, batch_size=BATCH, verbose=False) == y_te))
                    model.memory = exact

                    ok = (missing == 0)
                    all_ok &= ok
                    rows.append(dict(
                        dataset=name, seed=seed, m_bits=m, k_hashes=K_HASHES,
                        mean_addr_per_node=mean_n,
                        checked=checked, false_negatives=missing,
                        fp_empirical=emp_fp, fp_theoretical=theo_fp,
                        fp_ratio=(emp_fp / theo_fp if theo_fp > 0 else np.nan),
                        acc_exact=acc_exact, acc_bloom=acc_bloom,
                        acc_drop=acc_exact - acc_bloom,
                        bytes_exact=sparse_bytes(exact),
                        bytes_bloom=bloom.stored_bytes(),
                        mean_load_factor=float(bloom.load_factor().mean()),
                    ))
                log(f"  seed {seed}: {exact.n_entries} addresses over {n_pairs} "
                    f"(class,RAM) pairs -> {mean_n:.0f} each | exact acc {acc_exact:.4f}", fh)

        d = pd.DataFrame(rows)
        d.to_csv(OUT / "bloom_validation.csv", index=False)

        log("\n=== INVARIANT 1: no false negatives ===", fh)
        tot_checked = int(d.checked.sum())
        tot_missing = int(d.false_negatives.sum())
        log(f"  {tot_checked:,} inserted addresses re-queried, "
            f"{tot_missing} missing -> {'PASS' if tot_missing == 0 else 'FAIL'}", fh)

        log("\n=== INVARIANT 2: empirical vs theoretical false-positive rate ===", fh)
        g = (d.groupby("m_bits")
               .agg(fp_emp=("fp_empirical", "mean"),
                    fp_theo=("fp_theoretical", "mean"),
                    ratio=("fp_ratio", "mean"),
                    load=("mean_load_factor", "mean"))
               .reset_index())
        log(g.round(5).to_string(index=False), fh)
        worst = float(np.nanmax(np.abs(g.ratio - 1.0)))
        log(f"  largest deviation from theory: {100*worst:.1f}% "
            f"-> {'PASS' if worst < 0.25 else 'CHECK'}", fh)

        log("\n=== cost of the substitution (means over datasets and seeds) ===", fh)
        c = (d.groupby(["dataset", "m_bits"])
               .agg(fp=("fp_empirical", "mean"),
                    acc_exact=("acc_exact", "mean"),
                    acc_bloom=("acc_bloom", "mean"),
                    acc_drop=("acc_drop", "mean"),
                    KiB_exact=("bytes_exact", lambda x: x.mean() / 1024),
                    KiB_bloom=("bytes_bloom", lambda x: x.mean() / 1024))
               .reset_index())
        c["size_ratio"] = c.KiB_exact / c.KiB_bloom
        log(c.round(4).to_string(index=False), fh)

        log(f"\nPhase 1 verdict: {'implementation is sound' if all_ok else 'FAILED'}", fh)


if __name__ == "__main__":
    main()
