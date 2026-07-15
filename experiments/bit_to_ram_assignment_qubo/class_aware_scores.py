"""
Class-aware pairwise bit scores for the bit-to-RAM assignment objective (Step 4).

Motivation: Step 3 showed that minimizing within-RAM *redundancy* (unsupervised
|correlation|) did not translate into higher WiSARD accuracy. These scores are
*supervised*: they rate how class-discriminative a pair of encoded bits is, so the
assignment can group discriminative pairs together.

Two candidate pairwise scores (both symmetric, zero diagonal, normalized to [0,1]):

  Candidate A — same-class co-activation discriminability:
      S_A[i,k] = mean_c | P(x_i=1, x_k=1 | y=c) - P(x_i=1, x_k=1 | y != c) |
    High when the joint activation of bits i,k is class-specific.

  Candidate B — label-separation via mutual information of the 2-bit pattern:
      p_{ik}(n) = 2*x_i(n) + x_k(n)  in {0,1,2,3}
      S_B[i,k] = MI( p_{ik} ; y )
    High when the pair's 4-way activation pattern is informative about the label.
    (Uses a bincount-based MI equal to sklearn.metrics.mutual_info_score, in nats.)

These are pair *rewards* (higher = better to group together); the driver converts them to
a minimization pair-cost via  C_pair = redundancy - gamma * class_score.
No WiSARD is trained here and src/qubo_wizard/ is not used.
"""

from __future__ import annotations

import numpy as np

__all__ = ["same_class_coactivation_score", "label_separation_pair_score",
           "normalize01"]


def normalize01(S: np.ndarray) -> np.ndarray:
    """Scale a non-negative symmetric matrix to [0,1] by its max; zero diagonal."""
    S = np.array(S, dtype=np.float64)
    np.fill_diagonal(S, 0.0)
    m = S.max()
    if m > 0:
        S = S / m
    return np.clip(S, 0.0, 1.0)


def same_class_coactivation_score(X_bin: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Candidate A: mean over classes of |P(co-activation | c) - P(co-activation | not c)|.

    P(x_i=1, x_k=1 | y=c) is the mean of (x_i AND x_k) over class-c samples, which for
    binary bits equals (X_c^T X_c)[i,k] / n_c.
    """
    X = np.asarray(X_bin, dtype=np.float64)
    n, d = X.shape
    classes = np.unique(y)
    total = X.T @ X                       # unnormalized co-activation counts [d,d]
    S = np.zeros((d, d), dtype=np.float64)
    for c in classes:
        mask = (y == c)
        nc = int(mask.sum())
        if nc == 0 or nc == n:
            continue
        Xc = X[mask]
        coact_c = (Xc.T @ Xc) / nc                       # P(.,. | y=c)
        coact_notc = (total - Xc.T @ Xc) / (n - nc)      # P(.,. | y!=c)
        S += np.abs(coact_c - coact_notc)
    S /= len(classes)
    return normalize01(S)


def label_separation_pair_score(X_bin: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Candidate B: mutual information MI(p_{ik}; y) for the 2-bit pattern p = 2*x_i + x_k.

    MI computed in nats from the 4 x n_classes joint contingency table (equivalent to
    sklearn.metrics.mutual_info_score).
    """
    X = np.asarray(X_bin, dtype=np.int64)
    n, d = X.shape
    yc = np.asarray(y)
    classes, y_idx = np.unique(yc, return_inverse=True)
    n_classes = len(classes)
    N = float(n)

    S = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        xi2 = 2 * X[:, i]
        for k in range(i + 1, d):
            p = xi2 + X[:, k]                              # in {0,1,2,3}
            code = p * n_classes + y_idx                   # joint index
            cnt = np.bincount(code, minlength=4 * n_classes).reshape(4, n_classes).astype(np.float64)
            row = cnt.sum(axis=1)                          # N_p
            col = cnt.sum(axis=0)                          # N_c
            nz = cnt > 0
            # MI = sum N_pc/N * log( N_pc * N / (N_p * N_c) )
            mi = np.sum((cnt[nz] / N) * np.log((cnt[nz] * N) / (row[:, None] * col[None, :])[nz]))
            S[i, k] = S[k, i] = mi
    return normalize01(S)
