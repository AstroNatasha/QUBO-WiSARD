"""
QUBO matrix assembly for RAM selection.

Objective to MINIMISE for class c:

    E_c(w) = -α Σ_r   U_{c,r} w_r          (discriminative utility)
             +β Σ_{r<s} R_{r,s} w_r w_s     (redundancy penalty)
             +λ (Σ_r w_r − k)²              (cardinality constraint)

Cardinality expansion (using w_r² = w_r for binary variables):

    λ(Σ w_r − k)² = λ(1−2k) Σ_r w_r  +  2λ Σ_{r<s} w_r w_s  +  λk²

The constant λk² does not affect the argmin and is dropped.

QUBO dict format (compatible with dimod / dwave-neal):
  {(r, r): diagonal_coeff, (r, s): off_diagonal_coeff}   r < s for off-diagonal

Diagonal coefficient for RAM r:
    Q[r,r] = −α U_{c,r}  +  γ  +  λ(1−2k)

Off-diagonal coefficient for RAM pair (r, s):
    Q[r,s] = β R_{r,s}  +  2λ
"""

from __future__ import annotations

import numpy as np

__all__ = ["build_qubo_matrix", "build_qubo_for_all_classes"]


def build_qubo_matrix(
    U: np.ndarray,
    R: np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    k: int,
    gamma: float = 0.0,
) -> dict:
    """
    Build a QUBO dict for a single class.

    Parameters
    ----------
    U : ndarray [n_rams]
        Discriminative utility vector for one class (normalised to [0,1]).
    R : ndarray [n_rams, n_rams]
        Redundancy matrix (symmetric, zero diagonal).
    alpha : float
        Weight of the utility term. Higher → stronger preference for high-utility RAMs.
    beta : float
        Weight of the redundancy penalty. Higher → stronger penalisation of correlated RAMs.
    lam : float
        Penalty weight for the cardinality constraint.
    k : int
        Target number of active RAMs (hard cardinality target via soft penalty).
    gamma : float
        Uniform activation cost added to every diagonal term (default 0.0).
        Positive values discourage activating any RAM; useful when k is not used.

    Returns
    -------
    Q : dict {(int, int): float}
        QUBO coefficient dictionary. Diagonal entries (r, r) for all r.
        Off-diagonal entries (r, s) for r < s only.
    """
    n = len(U)
    if R.shape != (n, n):
        raise ValueError(f"R must be ({n}, {n}), got {R.shape}")
    if k < 1 or k > n:
        raise ValueError(f"k must be in [1, {n}], got {k}")

    Q: dict[tuple[int, int], float] = {}

    # --- Diagonal terms ---
    # utility: -α U_r  (we minimise, so high-utility RAMs get a more negative diagonal)
    # cardinality: +λ(1−2k)  (from expansion of λ(Σw−k)²)
    # optional cost: +γ
    for r in range(n):
        Q[(r, r)] = -alpha * float(U[r]) + gamma + lam * (1 - 2 * k)

    # --- Off-diagonal terms ---
    # redundancy: +β R_{r,s}  (penalise correlated pairs)
    # cardinality: +2λ         (from expansion of λ(Σw−k)²)
    for r in range(n):
        for s in range(r + 1, n):
            Q[(r, s)] = beta * float(R[r, s]) + 2.0 * lam

    return Q


def build_qubo_for_all_classes(
    U: np.ndarray,
    R: np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    k_ratio: float,
    gamma: float = 0.0,
) -> dict[int, dict]:
    """
    Build one QUBO per class.

    Parameters
    ----------
    U : ndarray [n_classes, n_rams]
        Utility matrix from compute_margin_utility.
    R : ndarray [n_rams, n_rams]
        Redundancy matrix from compute_redundancy_matrix.
    alpha, beta, lam, gamma : float
        QUBO hyperparameters (see build_qubo_matrix).
    k_ratio : float in (0, 1]
        Target compression ratio. k = max(1, floor(k_ratio × n_rams)).

    Returns
    -------
    qubo_by_class : dict {c_idx: Q_dict}
        One QUBO dict per class index.
    """
    n_classes, n_rams = U.shape
    k = max(1, int(k_ratio * n_rams))

    return {
        c_idx: build_qubo_matrix(U[c_idx], R, alpha, beta, lam, k, gamma)
        for c_idx in range(n_classes)
    }
