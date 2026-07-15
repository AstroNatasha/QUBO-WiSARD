"""
Real-data redundancy estimation for the bit-to-RAM assignment QUBO.

Two pieces:
  1. a simple train-fit *uniform* thermometer encoder (per-feature min--max scaling on
     train, T interior thresholds), producing a binary matrix X_bin of shape
     [n_samples, n_features * T];
  2. a bit redundancy matrix C[i,k] = |Pearson correlation| between encoded bits i and k,
     with zero diagonal and safe handling of constant (zero-variance) bits.

No WiSARD is trained and src/qubo_wizard/ is not used. Gaussian/quantile thermometers are
intentionally not implemented here (uniform only, per the Step-2 scope).
"""

from __future__ import annotations

import numpy as np

__all__ = ["fit_uniform_thermometer", "apply_thermometer", "encode_uniform_thermometer",
           "bit_redundancy_matrix"]


def fit_uniform_thermometer(X_train: np.ndarray, T: int) -> dict:
    """Fit per-feature min/max on the TRAINING data only.

    Thresholds are the interior points tau_i = (i+1)/(T+1), i=0..T-1, applied in the
    min--max-scaled space. Returns the scaler parameters; the thresholds are the same for
    every feature (in scaled space).
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    mins = X_train.min(axis=0)
    span = X_train.max(axis=0) - mins
    span[span == 0] = 1.0                      # guard constant features
    taus = (np.arange(T) + 1.0) / (T + 1.0)    # interior thresholds in [0,1]
    return {"mins": mins, "span": span, "taus": taus, "T": T}


def apply_thermometer(params: dict, X: np.ndarray) -> np.ndarray:
    """Encode X with fitted thermometer params -> uint8 [n, n_features*T]."""
    X = np.asarray(X, dtype=np.float64)
    Xn = np.clip((X - params["mins"]) / params["span"], 0.0, 1.0)   # [n, d]
    bits = (Xn[..., None] > params["taus"]).astype(np.uint8)         # [n, d, T]
    return bits.reshape(X.shape[0], -1)                              # [n, d*T]


def encode_uniform_thermometer(X_train: np.ndarray, X: np.ndarray, T: int) -> np.ndarray:
    """Convenience: fit on X_train, transform X."""
    return apply_thermometer(fit_uniform_thermometer(X_train, T), X)


def bit_redundancy_matrix(X_bin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric bit redundancy C[i,k] = |Pearson corr| between encoded bits i and k.

    Rules applied:
      * diagonal set to zero;
      * constant (zero-variance) bits: all correlations involving them are set to zero
        (NaNs from the zero-variance division are replaced by 0) -- option (a);
      * |corr| is already in [0,1], so no further normalization is needed.

    Returns
    -------
    C : ndarray [d_eff, d_eff]  symmetric, non-negative, zero diagonal
    is_constant : bool ndarray [d_eff]  True where the bit has zero variance
    """
    X_bin = np.asarray(X_bin, dtype=np.float64)
    d_eff = X_bin.shape[1]
    is_constant = X_bin.std(axis=0) == 0.0

    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(X_bin.T)                 # [d_eff, d_eff]
    C = np.abs(np.nan_to_num(C, nan=0.0))        # |corr|; zero-variance -> NaN -> 0
    # explicitly zero any row/col of a constant bit (belt and suspenders)
    if is_constant.any():
        C[is_constant, :] = 0.0
        C[:, is_constant] = 0.0
    np.fill_diagonal(C, 0.0)
    C = np.clip(C, 0.0, 1.0)
    return C.astype(np.float64), is_constant
