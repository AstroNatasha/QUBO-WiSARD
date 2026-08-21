"""
Experiment-local thermometer encodings for the tabular encoding ablation.

Shared entry point:

    encode_tabular_thermometer(X_train, X, T, method) -> uint8 array [n_samples, n_features*T]

All three methods emit **exactly T ordered bits per feature**, so for a fixed T
they produce identical encoded dimensionality (n_features * T), identical RAM
count (⌊d_eff/a⌋), and therefore identical QUBO variables/couplers. Only the
*placement* of the T thresholds differs — this is what makes the comparison
cost-controlled.

Thresholds are always fit on X_train ONLY and applied unchanged to X (train,
val, or test), so there is no leakage. Interior probabilities p_i = (i+1)/(T+1),
i = 0..T-1, are used by all three methods (avoids the degenerate always-0 /
always-1 bits that p=0 or p=1 would give).

methods
-------
"uniform"  : per-feature min-max scaling on train, then T thresholds equally
             spaced in [0,1] at p_i. Reproduces the existing tabular_T20_a20
             encoding exactly (same scaler, same thresholds, same bit order).
"quantile" : distributive thermometer — thresholds are the empirical quantiles
             of each training feature at p_i (equal-frequency bins). No scaling;
             thresholds live in the feature's own units. Distribution-free.
"gaussian" : thresholds at Gaussian quantiles — mu + sigma * Phi^{-1}(p_i) per
             feature, mu/sigma fit on train. Near-zero-variance features are
             handled safely (sigma clamped), producing well-defined (near
             constant) bits rather than NaNs.

Nothing in src/qubo_wizard/ is modified or imported here.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

__all__ = ["encode_tabular_thermometer", "fit_thresholds", "apply_thresholds",
           "METHODS"]

METHODS = ("uniform", "quantile", "gaussian")
_EPS = 1e-8


def _probs(T: int) -> np.ndarray:
    """Interior probabilities p_i = (i+1)/(T+1), i = 0..T-1."""
    return (np.arange(T) + 1.0) / (T + 1.0)


def fit_thresholds(X_train: np.ndarray, T: int, method: str) -> dict:
    """Fit per-feature thresholds on the training set only."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    X_train = np.asarray(X_train, dtype=np.float64)
    p = _probs(T)

    if method == "uniform":
        mins = X_train.min(axis=0)
        span = X_train.max(axis=0) - mins
        span[span == 0] = 1.0                       # guard constant features
        # thresholds are the same p for every feature, applied in scaled space
        return dict(method="uniform", mins=mins, span=span, taus=p, T=T)

    if method == "quantile":
        # empirical quantiles per feature -> [n_features, T]
        taus = np.quantile(X_train, p, axis=0).T
        return dict(method="quantile", taus=taus, T=T)

    # gaussian
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    near_zero = sigma < _EPS
    sigma_safe = np.where(near_zero, 1.0, sigma)     # avoid NaN/degenerate spread
    z = norm.ppf(p)                                   # [T]
    taus = mu[:, None] + sigma_safe[:, None] * z[None, :]   # [n_features, T]
    return dict(method="gaussian", taus=taus, mu=mu, sigma=sigma,
                near_zero=near_zero, T=T)


def apply_thresholds(params: dict, X: np.ndarray) -> np.ndarray:
    """Apply fitted thresholds to X -> uint8 [n_samples, n_features*T]."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if params["method"] == "uniform":
        Xn = np.clip((X - params["mins"]) / params["span"], 0.0, 1.0)   # [n, d]
        taus = params["taus"]                                            # [T]
        bits = (Xn[..., None] > taus).astype(np.uint8)                   # [n, d, T]
    else:
        taus = params["taus"]                                            # [d, T]
        bits = (X[:, :, None] > taus[None, :, :]).astype(np.uint8)       # [n, d, T]
    return bits.reshape(n, -1)                                           # [n, d*T]


def encode_tabular_thermometer(X_train: np.ndarray, X: np.ndarray,
                               T: int, method: str) -> np.ndarray:
    """Fit thresholds on X_train, encode X. See module docstring."""
    params = fit_thresholds(X_train, T, method)
    return apply_thresholds(params, X)
