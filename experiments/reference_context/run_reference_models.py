"""Reference context: where does a compressed WiSARD sit among standard models?

This is deliberately not a competition. The paper's claim is about compressing a trained
WiSARD, not about WiSARD being the most accurate classifier available, and a table that
pitted them on accuracy alone would answer a question the paper does not ask.

What the table is for is orientation. A reader is entitled to know whether the model
being compressed is a reasonable one, and on what axis it is attractive. We therefore
report accuracy together with the two quantities the paper actually argues about: the
stored size of the model and its inference latency.

All models see the same stratified split (test 0.25, then val 0.2 of the remainder,
seed 42). The dense models take the raw continuous features, which is their natural
input; the WiSARD takes the thermometer encoding, which is its natural input. Giving
each model the representation it is designed for is the fair comparison.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
# knapsack_qubo is a local experiment module, not part of qubo_wisard.
for _p in (str(_ROOT / "experiments" / "memory_knapsack"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import neal  # noqa: E402

from qubo_wisard.encoding import DATASETS, load_tabular_splits  # noqa: E402
from knapsack_qubo import ram_memory_sizes  # noqa: E402
from qubo_wisard.activation import build_activation_tensor  # noqa: E402
from qubo_wisard.inference import predict_sparse  # noqa: E402
from qubo_wisard.qubo import build_qubo_matrix  # noqa: E402
from qubo_wisard.redundancy import compute_redundancy_matrix  # noqa: E402
from qubo_wisard.utility import compute_margin_utility  # noqa: E402
from qubo_wisard.wisard import WiSARD  # noqa: E402

T, ADDRESS_SIZE, ENCODING = 20, 20, "gaussian"
ALPHA, BETA, LAM = 3.0, 0.2, 1.5
KAPPA = 0.6
SEEDS = (1, 2, 3, 4, 5)
BYTES_PER_ENTRY = 6          # uint32 address + uint16 count
OUT = Path(__file__).resolve().parent


def _timed(fn, *a, repeats=3, **kw):
    ts, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def raw_splits(dataset):
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    name, version = DATASETS[dataset]
    d = fetch_openml(name, version=version, as_frame=False, parser="liac-arff")
    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.25, random_state=42,
                                              stratify=y)
    X_tr, _, y_tr, _ = train_test_split(X_tv, y_tv, test_size=0.2, random_state=42,
                                        stratify=y_tv)
    return X_tr, y_tr, X_te, y_te


def rf_bytes(model):
    """Stored size of a forest: each node keeps a threshold, a feature id and counts."""
    return sum(t.tree_.node_count * (8 + 4 + 4 * model.n_classes_)
               for t in model.estimators_)


def mlp_bytes(model):
    return int(sum(c.size for c in model.coefs_) +
               sum(b.size for b in model.intercepts_)) * 4      # float32


def run_dataset(dataset, seeds=SEEDS, verbose=True):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    X_tr, y_tr, X_te, y_te = raw_splits(dataset)
    data = load_tabular_splits(dataset, T=T, method=ENCODING)
    n_classes = data["n_classes"]
    rows = []

    for seed in seeds:
        # --- dense reference models, raw features -------------------------
        rf = RandomForestClassifier(n_estimators=100, random_state=int(seed), n_jobs=-1)
        rf.fit(X_tr, y_tr)
        yh, t = _timed(rf.predict, X_te)
        rows.append(dict(dataset=dataset, seed=seed, model="Random Forest (100 trees)",
                         accuracy=float(np.mean(yh == y_te)), kib=rf_bytes(rf) / 1024,
                         infer_ms=t * 1000))

        sc = StandardScaler().fit(X_tr)
        mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400,
                            random_state=int(seed))
        mlp.fit(sc.transform(X_tr), y_tr)
        yh, t = _timed(mlp.predict, sc.transform(X_te))
        rows.append(dict(dataset=dataset, seed=seed, model="MLP (128-64)",
                         accuracy=float(np.mean(yh == y_te)), kib=mlp_bytes(mlp) / 1024,
                         infer_ms=t * 1000))

        # --- WiSARD, full and compressed ----------------------------------
        m = WiSARD(input_size=data["B_train"].shape[1], address_size=ADDRESS_SIZE,
                   seed=int(seed), n_classes=n_classes, response="binary", bleach=1)
        m.fit(data["B_train"], data["y_train"])
        sizes = ram_memory_sizes(m, n_classes, m.n_rams)
        yh, t = _timed(m.predict, data["B_test"])
        rows.append(dict(dataset=dataset, seed=seed, model="WiSARD (full)",
                         accuracy=float(np.mean(yh == data["y_test"])),
                         kib=sizes.sum() * BYTES_PER_ENTRY / 1024, infer_ms=t * 1000))

        A = build_activation_tensor(m, data["B_val"])
        U = compute_margin_utility(A, data["y_val"])
        R = compute_redundancy_matrix(A)
        k = int(np.floor(KAPPA * m.n_rams))
        w = np.zeros((n_classes, m.n_rams), dtype=np.int8)
        for c in range(n_classes):
            b = neal.SimulatedAnnealingSampler().sample_qubo(
                build_qubo_matrix(U[c], R, ALPHA, BETA, LAM, k),
                num_reads=500, num_sweeps=2000, seed=int(seed)).first.sample
            w[c] = np.array([b[i] for i in range(m.n_rams)], dtype=np.int8)
        yh, t = _timed(predict_sparse, m, data["B_test"], w, verbose=False)
        rows.append(dict(dataset=dataset, seed=seed,
                         model=f"QUBO-WiSARD ($\\kappa$={KAPPA})",
                         accuracy=float(np.mean(yh == data["y_test"])),
                         kib=(w * sizes).sum() * BYTES_PER_ENTRY / 1024,
                         infer_ms=t * 1000))
        if verbose:
            print(f"  [{dataset}] seed {seed} ok", flush=True)
    return rows


def main():
    rows = []
    for ds in ("PenDigits", "LetterRecognition", "Satimage"):
        print(f"=== {ds} ===", flush=True)
        rows += run_dataset(ds)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reference_detailed.csv", index=False)
    g = df.groupby(["dataset", "model"]).agg(
        acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        kib=("kib", "mean"), ms=("infer_ms", "mean")).reset_index()
    g.to_csv(OUT / "reference_summary.csv", index=False)

    print("\n" + "=" * 76)
    print("REFERENCE CONTEXT (same split; each model gets its natural input)")
    print("=" * 76)
    print(f"\n{'dataset':<18}{'model':<28}{'accuracy':>10}{'size KiB':>10}{'infer ms':>10}")
    print("-" * 76)
    order = ["Random Forest (100 trees)", "MLP (128-64)", "WiSARD (full)",
             f"QUBO-WiSARD ($\\kappa$={KAPPA})"]
    for ds in ("PenDigits", "LetterRecognition", "Satimage"):
        for mo in order:
            r = g[(g.dataset == ds) & (g.model == mo)]
            if r.empty:
                continue
            r = r.iloc[0]
            print(f"{ds if mo==order[0] else '':<18}{mo:<28}{r.acc:>10.4f}"
                  f"{r.kib:>10.1f}{r.ms:>10.1f}")
        print()
    return df, g


if __name__ == "__main__":
    main()
