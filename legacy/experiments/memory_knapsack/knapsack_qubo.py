"""Memory-aware (knapsack) cardinality constraint for QUBO-WiSARD RAM selection.

The published formulation constrains the NUMBER of active RAM nodes:

    lambda * ( sum_r w_r - k )^2

but the resource the method actually saves is MEMORY, and RAM nodes are not equal
in size. Under the sparse backend a RAM stores one entry per distinct address it
observed during training, and measurements on the tabular protocol show a 15x spread
across RAMs (21 to 321 entries on PenDigits). Removing 25% of RAM nodes by count
therefore frees anywhere between 19.5% and 31.1% of memory depending on which ones
are removed.

This module replaces the cardinality penalty with a knapsack penalty on memory:

    lambda * ( sum_r m_r w_r - M )^2

where m_r is the stored size of RAM r and M is a memory budget. Expanding with
w^2 = w gives

    diagonal(r)      : lambda * (m_r^2 - 2 M m_r)
    off-diagonal(r,s): 2 * lambda * m_r * m_s

Setting m_r = 1 and M = k recovers the published cardinality penalty exactly, so
this is a strict generalisation rather than a different model.

NOTE on scaling: raw m_r values are in the hundreds, so m_r^2 would dwarf the utility
term and silently change the meaning of alpha, beta and lambda. Sizes are therefore
normalised to mean 1 before entering the penalty, which keeps lambda on the same
scale as in the cardinality formulation and makes the two directly comparable.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ram_memory_sizes", "build_knapsack_qubo", "memory_used", "normalize_sizes"]


def ram_memory_sizes(model, n_classes, n_rams):
    """Stored entries per (class, RAM) for a trained sparse-backend WiSARD.

    Returns an int array [n_classes, n_rams]. This is the real memory footprint:
    the sparse backend keeps one (address, count) pair per distinct observed address.
    """
    sizes = np.zeros((n_classes, n_rams), dtype=np.int64)
    for c in range(n_classes):
        for r in range(n_rams):
            keys = model.memory._keys[c][r]
            sizes[c, r] = 0 if keys is None else int(keys.size)
    return sizes


def normalize_sizes(m):
    """Scale sizes to mean 1 so that lambda keeps its cardinality-formulation meaning."""
    m = np.asarray(m, dtype=float)
    mean = m.mean()
    return m / mean if mean > 0 else np.ones_like(m)


def build_knapsack_qubo(U, R, alpha, beta, lam, sizes, budget, gamma=0.0):
    """QUBO dict for one class, with a memory budget instead of a RAM count.

    Parameters
    ----------
    U : [n_rams] utility, R : [n_rams, n_rams] redundancy  (as in qubo_wizard.qubo)
    sizes : [n_rams] normalised RAM sizes (mean 1); pass ones to recover cardinality
    budget : memory budget on the same normalised scale (k recovers cardinality)
    """
    U = np.asarray(U, dtype=float)
    R = np.asarray(R, dtype=float)
    m = np.asarray(sizes, dtype=float)
    n = U.shape[0]
    Q = {}

    for r in range(n):
        Q[(r, r)] = (-alpha * U[r] + gamma
                     + lam * (m[r] ** 2 - 2.0 * budget * m[r]))
    for r in range(n):
        for s in range(r + 1, n):
            Q[(r, s)] = beta * R[r, s] + 2.0 * lam * m[r] * m[s]
    return Q


def memory_used(weights, sizes):
    """Total stored entries retained by a selection.

    weights : [n_classes, n_rams] binary, sizes : [n_classes, n_rams] raw counts
    """
    return int((np.asarray(weights) * np.asarray(sizes)).sum())
