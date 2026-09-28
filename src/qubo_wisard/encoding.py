"""Thermometer encoding and dataset splits for the tabular protocol.

Used by the tabular experiments (experiments/tabular_T20_a20/,
experiments/tabular_encoding_ablation_T20_a20*/, and others) to produce
thermometer-encoded splits comparable across runs.

Protocol, taken from experiments/tabular_T20_a20/run_tabular.py:

    thermometer T = 20 bits per feature   (16 features -> 320 binary dims)
    address_size = 20                     (-> 16 RAMs per class)
    response = "binary", bleach = 1
    sparse RAM backend
    stratified split: test 0.25 of all, val 0.2 of the remainder, split seed 42

Three threshold placements, all emitting exactly T ordered bits per feature so the
comparison is cost controlled:

    uniform  : per-feature min-max on train, thresholds equally spaced at
               p_i = (i+1)/(T+1)
    quantile : empirical quantiles of each training feature at p_i
    gaussian : mu + sigma * Phi^-1(p_i) per feature, mu/sigma fit on train

`verify_against_reference()` checks this implementation against
experiments/tabular_encoding_ablation_T20_a20/thermometer_encodings.py (not tracked
in git) whenever that file is present.

Thresholds are always fit on TRAIN ONLY and applied unchanged to val/test.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "METHODS",
    "T_DEFAULT",
    "ADDRESS_SIZE_DEFAULT",
    "TEST_SIZE",
    "VAL_SPLIT",
    "SPLIT_SEED",
    "DATASETS",
    "fit_thresholds",
    "apply_thresholds",
    "encode_thermometer",
    "load_tabular_splits",
    "verify_against_reference",
]

METHODS = ("uniform", "quantile", "gaussian")
_EPS = 1e-8

# Protocol constants, matching the tabular experiments.
T_DEFAULT = 20
ADDRESS_SIZE_DEFAULT = 20
TEST_SIZE = 0.25
VAL_SPLIT = 0.2
SPLIT_SEED = 42

DATASETS = {
    "PenDigits": ("pendigits", 1),
    "LetterRecognition": ("letter", 1),
    "Satimage": ("satimage", 1),
}


def _probs(T):
    """Interior probabilities p_i = (i+1)/(T+1), avoiding always-0/always-1 bits."""
    return (np.arange(T) + 1.0) / (T + 1.0)


def fit_thresholds(X_train, T=T_DEFAULT, method="gaussian"):
    """Fit per-feature thermometer thresholds on the training set only."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    X_train = np.asarray(X_train, dtype=np.float64)
    p = _probs(T)

    if method == "uniform":
        mins = X_train.min(axis=0)
        span = X_train.max(axis=0) - mins
        span[span == 0] = 1.0                      # guard constant features
        return dict(method="uniform", mins=mins, span=span, taus=p, T=T)

    if method == "quantile":
        taus = np.quantile(X_train, p, axis=0).T   # [n_features, T]
        return dict(method="quantile", taus=taus, T=T)

    from scipy.stats import norm
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma_safe = np.where(sigma < _EPS, 1.0, sigma)
    taus = mu[:, None] + sigma_safe[:, None] * norm.ppf(p)[None, :]
    return dict(method="gaussian", taus=taus, mu=mu, sigma=sigma, T=T)


def apply_thresholds(params, X):
    """Apply fitted thresholds -> uint8 array [n_samples, n_features * T]."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if params["method"] == "uniform":
        Xn = np.clip((X - params["mins"]) / params["span"], 0.0, 1.0)
        bits = (Xn[..., None] > params["taus"]).astype(np.uint8)
    else:
        bits = (X[:, :, None] > params["taus"][None, :, :]).astype(np.uint8)
    return bits.reshape(n, -1)


def encode_thermometer(X_train, X, T=T_DEFAULT, method="gaussian"):
    """Fit thresholds on X_train, encode X."""
    return apply_thresholds(fit_thresholds(X_train, T, method), X)


def load_tabular_splits(dataset="LetterRecognition", T=T_DEFAULT, method="gaussian",
                        cache_dir=None):
    """Load an OpenML tabular dataset and return thermometer-encoded splits.

    Uses the same stratified split and seed as the tabular experiments, so the
    resulting accuracies are directly comparable with their reported tables.
    """
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {list(DATASETS)}")
    oml_name, version = DATASETS[dataset]

    kwargs = dict(version=version, as_frame=False, parser="liac-arff")
    if cache_dir is not None:
        kwargs["data_home"] = str(cache_dir)
    d = fetch_openml(oml_name, **kwargs)

    X = np.asarray(d.data, dtype=np.float64)
    y = LabelEncoder().fit_transform(np.asarray(d.target))

    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SPLIT, random_state=SPLIT_SEED, stratify=y_tv)

    params = fit_thresholds(X_tr, T, method)
    enc = lambda Z: apply_thresholds(params, Z)

    return {
        "dataset": dataset,
        "B_train": enc(X_tr), "y_train": y_tr,
        "B_val": enc(X_val), "y_val": y_val,
        "B_test": enc(X_te), "y_test": y_te,
        "n_features": X.shape[1],
        "n_classes": int(len(np.unique(y))),
        "d_eff": int(X_tr.shape[1] * T),
        "T": T,
        "encoding": method,
    }


def verify_against_reference(X_train, X, T=T_DEFAULT):
    """Compare this module against the untracked reference implementation.

    Returns None when the reference file is absent, otherwise a dict reporting
    whether every method produces bit-identical output.
    """
    import importlib.util
    from pathlib import Path

    # parents[0] = qubo_wisard/, [1] = src/, [2] = repository root.
    ref = (Path(__file__).resolve().parents[2] / "experiments"
           / "tabular_encoding_ablation_T20_a20" / "thermometer_encodings.py")
    if not ref.exists():
        return None

    spec = importlib.util.spec_from_file_location("_ref_thermo", ref)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out = {}
    for method in METHODS:
        mine = encode_thermometer(X_train, X, T, method)
        theirs = mod.encode_tabular_thermometer(X_train, X, T, method)
        out[method] = {
            "identical": bool(np.array_equal(mine, theirs)),
            "n_differing_bits": int(np.sum(mine != theirs)),
            "shape": mine.shape,
        }
    out["all_identical"] = all(v["identical"] for v in out.values()
                               if isinstance(v, dict))
    return out
