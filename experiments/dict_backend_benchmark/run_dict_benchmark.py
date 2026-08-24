#!/usr/bin/env python3
"""
Hash-map RAM nodes vs the sorted-array backend used throughout the paper.

The reported experiments store each RAM node as two parallel sorted arrays
(uint32 addresses, uint16 counts) looked up with np.searchsorted, which is an
associative map with O(log M) lookup. The question this answers is what changes
if the node is instead a literal dictionary, i.e. a hash map with O(1) lookup,
which is how wisardpkg-style implementations store RAM contents.

Nothing about the model changes: both backends hold exactly the same
(address, count) pairs and must return exactly the same predictions. Only the
storage layout and the lookup mechanism differ, so the comparison is purely
about stored size and inference latency.

Protocol is the paper's tabular one, imported unchanged in spirit: Gaussian
thermometer T=20, address_size=20, binary response, bleach=1, stratified split
with seed 42. Latency is measured on the full model and at kappa=0.6, since
what drives inference cost is how many RAM nodes are active, not which ones.

Outputs (experiments/dict_backend_benchmark/):
    dict_backend_detailed.csv   one row per (dataset, seed, backend, budget)
    dict_backend_summary.csv    means per (dataset, backend, budget)
    dict_backend.log
"""

from __future__ import annotations

import sys
import time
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

from qubo_wizard.inference import predict_sparse, random_baseline_weights
from qubo_wizard.wisard import WiSARD
from thermometer_encodings import encode_tabular_thermometer

# Paper's tabular protocol.
T = 20
ADDRESS_SIZE = 20
RESPONSE = "binary"
BLEACH = 1
ENCODING = "gaussian"
TEST_SIZE = 0.25
VAL_SPLIT = 0.2
SPLIT_SEED = 42
BATCH = 512

SEEDS = [1, 2, 3]
BUDGETS = [1.0, 0.6]          # full model, and the aggressive-compression point
REPEATS = 3                   # timing repeats; the minimum is reported

DATASETS = {
    "PenDigits":         ("pendigits", 1),
    "LetterRecognition": ("letter", 1),
    "Satimage":          ("satimage", 1),
}

OUT = Path(__file__).resolve().parent
CACHE = _ROOT / "data" / "cache"


# ---------------------------------------------------------------------------
# The dictionary backend
# ---------------------------------------------------------------------------
class DictRAMMemory:
    """Hash-map replacement for SparseRAMMemory.

    Interface-compatible with SparseRAMMemory: the WiSARD model reads memory
    only through set_ram and all_classes, so this is a drop-in substitution.
    Each (class, RAM) pair holds a plain dict mapping address -> count, which is
    the structure the question is about.

    Lookup is necessarily a Python-level loop: a dict cannot be probed with a
    vectorised NumPy call the way np.searchsorted probes a sorted array. That
    asymmetry is the honest content of the timing result and is discussed in the
    report rather than engineered away.
    """

    def __init__(self, n_classes: int, n_rams: int,
                 response: str = "count", bleach: int = 1) -> None:
        self.n_classes = n_classes
        self.n_rams = n_rams
        if response not in ("count", "binary"):
            raise ValueError(f"response must be 'count' or 'binary', got {response!r}")
        self.response = response
        self.bleach = int(bleach)
        self._maps: list[list] = [[None] * n_rams for _ in range(n_classes)]

    def set_ram(self, c_idx: int, ram_id: int, keys, vals) -> None:
        self._maps[c_idx][ram_id] = {int(k): int(v) for k, v in zip(keys, vals)}

    def _counts(self, c_idx: int, ram_id: int, addr: np.ndarray) -> np.ndarray:
        m = self._maps[c_idx][ram_id]
        if not m:
            return np.zeros(addr.shape[0], dtype=np.uint32)
        get = m.get
        out = np.fromiter((get(int(a), 0) for a in addr),
                          dtype=np.uint32, count=addr.shape[0])
        if self.response == "binary":
            out = (out >= self.bleach).astype(np.uint32)
        return out

    def all_classes(self, ram_id: int, addr: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_classes, addr.shape[0]), dtype=np.uint32)
        for c_idx in range(self.n_classes):
            out[c_idx] = self._counts(c_idx, ram_id, addr)
        return out

    def class_rams(self, c_idx: int, ram_ids: np.ndarray,
                   addr_cols: np.ndarray) -> np.ndarray:
        """Counts for a set of RAMs of one class, one address column per RAM.

        Mirrors SparseRAMMemory.class_rams, which is the entry point
        predict_sparse actually uses.
        """
        hits = np.zeros((ram_ids.shape[0], addr_cols.shape[0]), dtype=np.uint32)
        for i in range(ram_ids.shape[0]):
            hits[i] = self._counts(c_idx, int(ram_ids[i]), addr_cols[:, i])
        return hits

    @property
    def n_entries(self) -> int:
        return self.stored_entries()

    # -- accounting ---------------------------------------------------------
    def stored_entries(self) -> int:
        return sum(len(m) for row in self._maps for m in row if m)

    def stored_bytes(self) -> int:
        """Resident size of the hash tables plus the int objects they hold.

        Python caches small ints, so key/value objects are shared in practice;
        this counts them once each per distinct object to avoid double-charging
        the interned range. It is an upper bound on the table and a lower bound
        on the true object graph, and is reported as such.
        """
        total = 0
        seen: set[int] = set()
        for row in self._maps:
            for m in row:
                if not m:
                    continue
                total += sys.getsizeof(m)
                for k, v in m.items():
                    for obj in (k, v):
                        if id(obj) not in seen:
                            seen.add(id(obj))
                            total += sys.getsizeof(obj)
        return total


def sparse_stored_bytes(mem) -> int:
    """Bytes held by the sorted-array backend: uint32 keys + uint16 counts."""
    total = 0
    for c_idx in range(mem.n_classes):
        for ram_id in range(mem.n_rams):
            k = mem._keys[c_idx][ram_id]
            v = mem._vals[c_idx][ram_id]
            if k is not None:
                total += k.nbytes + v.nbytes
    return total


def sparse_stored_entries(mem) -> int:
    return sum(
        0 if mem._keys[c][r] is None else int(mem._keys[c][r].size)
        for c in range(mem.n_classes) for r in range(mem.n_rams)
    )


def to_dict_backend(model) -> DictRAMMemory:
    """Copy a fitted model's memory into a hash-map backend, contents identical."""
    src = model.memory
    dst = DictRAMMemory(src.n_classes, src.n_rams,
                        response=src.response, bleach=src.bleach)
    for c in range(src.n_classes):
        for r in range(src.n_rams):
            k, v = src._keys[c][r], src._vals[c][r]
            if k is None:
                dst.set_ram(c, r, np.empty(0, np.uint32), np.empty(0, np.uint16))
            else:
                dst.set_ram(c, r, k, v)
    return dst


# ---------------------------------------------------------------------------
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


def timed_predict(model, X, weights, repeats=REPEATS):
    """Minimum wall-clock over `repeats` runs, plus the predictions themselves."""
    best, preds = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        p = predict_sparse(model, X, weights, batch_size=BATCH, verbose=False)
        dt = time.perf_counter() - t0
        if dt < best:
            best, preds = dt, p
    return best, preds


def log(msg, fh):
    print(msg)
    fh.write(msg + "\n")
    fh.flush()


def main():
    rows = []
    with (OUT / "dict_backend.log").open("w") as fh:
        log("backend comparison: sorted arrays + binary search  vs  dict (hash map)", fh)
        log(f"protocol: {ENCODING} thermometer T={T}, a={ADDRESS_SIZE}, "
            f"response={RESPONSE}, seeds={SEEDS}\n", fh)

        for name, (oml, ver) in DATASETS.items():
            X_tr, X_te, y_tr, y_te = load_raw_splits(oml, ver)
            Xtr = encode_tabular_thermometer(X_tr, X_tr, T, ENCODING)
            Xte = encode_tabular_thermometer(X_tr, X_te, T, ENCODING)
            log(f"=== {name}: {Xtr.shape[1]} bits, {len(np.unique(y_tr))} classes, "
                f"{len(y_te)} test samples ===", fh)

            for seed in SEEDS:
                model = WiSARD(input_size=Xtr.shape[1], address_size=ADDRESS_SIZE,
                               seed=seed, response=RESPONSE, bleach=BLEACH)
                model.fit(Xtr, y_tr, verbose=False)

                sparse_mem = model.memory
                dict_mem = to_dict_backend(model)

                n_classes = len(model.classes_)
                n_rams = model.n_rams
                size = {
                    "sparse": sparse_stored_bytes(sparse_mem),
                    "dict": dict_mem.stored_bytes(),
                }
                entries = sparse_stored_entries(sparse_mem)
                assert entries == dict_mem.stored_entries(), "backends disagree on content"

                for budget in BUDGETS:
                    if budget >= 1.0:
                        W = np.ones((n_classes, n_rams), dtype=np.uint8)
                    else:
                        W = random_baseline_weights(
                            n_classes, n_rams, k_ratio=budget, seed=seed)

                    ref_preds = None
                    for backend in ("sparse", "dict"):
                        model.memory = sparse_mem if backend == "sparse" else dict_mem
                        dt, preds = timed_predict(model, Xte, W)
                        acc = float(np.mean(preds == y_te))
                        if ref_preds is None:
                            ref_preds = preds
                            identical = True
                        else:
                            identical = bool(np.array_equal(preds, ref_preds))

                        rows.append(dict(
                            dataset=name, seed=seed, backend=backend, budget=budget,
                            n_rams=n_rams, n_classes=n_classes,
                            stored_entries=entries, stored_bytes=size[backend],
                            infer_s=dt,
                            us_per_sample=1e6 * dt / len(y_te),
                            accuracy=acc,
                            identical_to_sparse=identical,
                        ))
                    model.memory = sparse_mem
                log(f"  seed {seed}: {entries} entries | "
                    f"sparse {size['sparse']/1024:.0f} KiB, "
                    f"dict {size['dict']/1024:.0f} KiB", fh)

        d = pd.DataFrame(rows)
        d.to_csv(OUT / "dict_backend_detailed.csv", index=False)

        s = (d.groupby(["dataset", "budget", "backend"])
               .agg(us_per_sample=("us_per_sample", "mean"),
                    stored_KiB=("stored_bytes", lambda x: x.mean() / 1024),
                    accuracy=("accuracy", "mean"),
                    all_identical=("identical_to_sparse", "all"))
               .reset_index())
        s.to_csv(OUT / "dict_backend_summary.csv", index=False)

        log("\n=== summary ===", fh)
        log(s.round(4).to_string(index=False), fh)

        piv = s.pivot_table(index=["dataset", "budget"], columns="backend",
                            values=["us_per_sample", "stored_KiB"])
        log("\n=== dict relative to sparse ===", fh)
        for (ds, b), r in piv.iterrows():
            log(f"  {ds:<20} budget={b}: "
                f"latency {r[('us_per_sample','dict')]/r[('us_per_sample','sparse')]:.2f}x, "
                f"size {r[('stored_KiB','dict')]/r[('stored_KiB','sparse')]:.2f}x", fh)

        bad = d[~d.identical_to_sparse]
        log(f"\npredictions identical in every cell: {bad.empty}", fh)


if __name__ == "__main__":
    main()
