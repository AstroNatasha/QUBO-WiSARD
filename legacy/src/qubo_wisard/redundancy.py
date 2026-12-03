"""
Inter-RAM redundancy matrix.

Redundancy rho[r, s] measures how similarly RAMs r and s respond across
the validation set. High redundancy between two active RAMs adds cost
without adding discriminative information.

Implementation uses Pearson correlation on RAM activation profiles
aggregated across classes: A_agg[n, r] = mean_c A[n, c, r].

This matches the original notebook formulation. Averaging across classes
captures overall firing similarity regardless of which class is correct.
"""

from __future__ import annotations

import numpy as np

__all__ = ["compute_redundancy_matrix"]


def compute_redundancy_matrix(
    A: np.ndarray,
    absolute: bool = True,
) -> np.ndarray:
    """
    Compute pairwise RAM redundancy via Pearson correlation.

    Steps:
    1. Aggregate activation across classes: A_agg = A.mean(axis=1) → [n_samples, n_rams]
    2. Compute full Pearson correlation matrix: np.corrcoef(A_agg.T) → [n_rams, n_rams]
    3. Replace NaN with 0 (arises when a RAM has zero variance across samples)
    4. Optionally take absolute value (anti-correlation also indicates redundancy)
    5. Zero the diagonal (a RAM is not redundant with itself in the QUBO sense)

    Parameters
    ----------
    A : ndarray [n_samples, n_classes, n_rams], float32
        Activation tensor from build_activation_tensor.
    absolute : bool
        If True, take |corr| so that anti-correlated RAMs are also penalized.
        Matches the notebook formulation.

    Returns
    -------
    R : ndarray [n_rams, n_rams], float32
        Symmetric redundancy matrix with zero diagonal.
        Values in [0, 1] when absolute=True.
    """
    A_agg = A.mean(axis=1)  # [n_samples, n_rams] — aggregate over classes

    # Compute full correlation matrix in one vectorized call.
    # np.errstate suppresses RuntimeWarning for zero-variance columns (std=0).
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(A_agg.T).astype(np.float32)

    # NaN arises when a RAM has identical activation for all samples (std=0).
    # Treat as zero correlation — the RAM carries no relational information.
    R = np.nan_to_num(R, nan=0.0)

    if absolute:
        R = np.abs(R)

    # Diagonal = 0: exclude self-penalty from the QUBO quadratic term.
    np.fill_diagonal(R, 0.0)

    return R
