"""
Discriminative utility metrics for RAM selection.

Utility U[c, r] quantifies how informative RAM r is for distinguishing
class c from all other classes, computed from a held-out validation set.

Current metric: margin utility.
    U[c, r] = mean activation of RAM r for class c on positive samples
             − mean activation of RAM r for class c on negative samples

A RAM with high utility for class c fires strongly when the true class is c
and weakly (or not at all) for other classes.

The activation tensor A[s, c, r] comes from activation.build_activation_tensor.
"""

from __future__ import annotations

import numpy as np

__all__ = ["compute_margin_utility"]


def compute_margin_utility(
    A: np.ndarray,
    y: np.ndarray,
    classes: np.ndarray | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute per-class, per-RAM discriminative utility via activation margin.

    For class c and RAM r:
        U[c, r] = mean_s{A[s, c, r] | y[s] == c}
                − mean_s{A[s, c, r] | y[s] != c}

    Positive values indicate a RAM that fires more for the correct class
    than for other classes.

    Normalization is applied independently per class to [0, 1]:
        U_norm[c, r] = (U[c, r] - min_r U[c, r]) / (max_r U[c, r] - min_r U[c, r])
    If all values for a class are equal, normalization leaves them unchanged.

    Parameters
    ----------
    A : ndarray [n_samples, n_classes, n_rams], float32
        Activation tensor from build_activation_tensor.
    y : ndarray [n_samples,], int
        True class labels for the samples in A (typically the validation set).
    classes : ndarray | None
        Ordered class labels corresponding to axis 1 of A.
        If None, inferred from np.unique(y) — matches WiSARD.classes_ ordering.
    normalize : bool
        If True, normalize each class row independently to [0, 1].

    Returns
    -------
    U : ndarray [n_classes, n_rams], float32
        Utility matrix. If normalize=True, values are in [0, 1].
    """
    _, n_classes, n_rams = A.shape

    if classes is None:
        classes = np.unique(y)

    U = np.zeros((n_classes, n_rams), dtype=np.float32)

    for c_idx, c in enumerate(classes):
        pos_mask = y == c
        neg_mask = ~pos_mask

        pos_mean = A[pos_mask, c_idx, :].mean(axis=0)
        neg_mean = A[neg_mask, c_idx, :].mean(axis=0)

        U[c_idx] = pos_mean - neg_mean

    if not normalize:
        return U

    U_norm = U.copy()
    for c_idx in range(n_classes):
        min_v = U[c_idx].min()
        max_v = U[c_idx].max()
        if max_v > min_v:
            U_norm[c_idx] = (U[c_idx] - min_v) / (max_v - min_v)

    return U_norm
