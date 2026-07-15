"""
QUBO construction for WiSARD input-bit-to-RAM *assignment* (new formulation).

This is DIFFERENT from the post-training RAM-selection QUBO in src/qubo_wizard/qubo.py.
Here the binary variables are assignments of encoded input bits to RAM nodes, decided
*before* training:

    x_{i,r} = 1  iff input bit i is assigned to RAM r,     i in [0, d_eff), r in [0, R).

A valid assignment is a partition of the d_eff bits into R groups of exactly `a` bits
(the address size), so that each RAM reads a distinct a-tuple. We encode that as a QUBO
to minimize:

    E(x) =  sum_r  sum_{i<k}  C[i,k] x_{i,r} x_{k,r}          (within-RAM redundancy)
          + lambda_bit * sum_i ( sum_r x_{i,r} - 1 )^2         (each bit used exactly once)
          + lambda_ram * sum_r ( sum_i x_{i,r} - a )^2         (each RAM gets exactly a bits)

Rationale:
  * Redundancy term: C[i,k] >= 0 is the (symmetric) redundancy/correlation between bits
    i and k. Placing two highly redundant bits in the SAME RAM (both x_{i,r}=x_{k,r}=1)
    incurs cost C[i,k]. Minimizing this pushes each RAM toward an a-tuple of mutually
    diverse bits, so the RAM's address spans more of the input space.
  * No relevance (linear reward) term is included: under the "each bit used exactly once"
    constraint, sum_{i,r} u_i x_{i,r} = sum_i u_i is constant and cannot affect the argmin.
    Relevance only matters in a subset-selection variant (some bits dropped), which is
    future work.
  * Constraint penalties are the standard quadratic expansions of the equality
    constraints; lambda_bit / lambda_ram must be large enough to make any constraint
    violation cost more than it could save on the redundancy term.

This module does not touch src/qubo_wizard/ and does not train a WiSARD.
"""

from __future__ import annotations

import numpy as np

__all__ = ["variable_index", "build_assignment_qubo"]


def variable_index(i: int, r: int, R: int) -> int:
    """Map assignment variable x_{i,r} to a flat QUBO variable index.

    Bit i (0..d_eff-1) assigned to RAM r (0..R-1) -> index i*R + r.
    Inverse: i = idx // R, r = idx % R.
    """
    return i * R + r


def build_assignment_qubo(
    C: np.ndarray,
    d_eff: int,
    R: int,
    a: int,
    lambda_bit: float = 10.0,
    lambda_ram: float = 10.0,
) -> dict[tuple[int, int], float]:
    """
    Build the bit-to-RAM assignment QUBO as an upper-triangular coefficient dict.

    Parameters
    ----------
    C : ndarray [d_eff, d_eff]
        Symmetric, non-negative redundancy matrix between input bits (zero diagonal
        assumed / ignored).
    d_eff : int
        Number of encoded input bits.
    R : int
        Number of RAM nodes.
    a : int
        Address size (bits per RAM). A consistent full partition needs d_eff == R * a.
    lambda_bit, lambda_ram : float
        Penalty weights for the one-hot-per-bit and per-RAM-capacity constraints.

    Returns
    -------
    Q : dict {(p, q): coeff} with p <= q
        QUBO coefficients over n = d_eff * R binary variables (compatible with
        dimod / dwave-neal). Diagonal entries are (p, p).

    Objective encoded (to MINIMIZE), using x^2 = x for binary variables:

      Redundancy (off-diagonal, same RAM r, i<k):
          + C[i,k] on (x_{i,r}, x_{k,r})

      One-hot per bit i:  lambda_bit * (sum_r x_{i,r} - 1)^2
          = lambda_bit * [ sum_r x_{i,r}^2 + 2 sum_{r<s} x_{i,r} x_{i,s} - 2 sum_r x_{i,r} + 1 ]
          -> diagonal: lambda_bit * (1 - 2) = -lambda_bit   on each x_{i,r}
          -> off-diag: +2*lambda_bit                         on (x_{i,r}, x_{i,s}), r<s
          (constant +lambda_bit dropped; does not affect argmin)

      Capacity per RAM r: lambda_ram * (sum_i x_{i,r} - a)^2
          -> diagonal: lambda_ram * (1 - 2a)                 on each x_{i,r}
          -> off-diag: +2*lambda_ram                         on (x_{i,r}, x_{k,r}), i<k
          (constant +lambda_ram*a^2 dropped)
    """
    C = np.asarray(C, dtype=float)
    if C.shape != (d_eff, d_eff):
        raise ValueError(f"C must be ({d_eff},{d_eff}), got {C.shape}")

    n = d_eff * R
    Q: dict[tuple[int, int], float] = {}

    def add(p: int, q: int, v: float) -> None:
        if p > q:
            p, q = q, p
        Q[(p, q)] = Q.get((p, q), 0.0) + v

    # --- Diagonal linear terms from both constraint expansions ---
    # one-hot per bit contributes -lambda_bit; capacity per RAM contributes lambda_ram*(1-2a)
    for i in range(d_eff):
        for r in range(R):
            idx = variable_index(i, r, R)
            add(idx, idx, -lambda_bit + lambda_ram * (1.0 - 2.0 * a))

    # --- Redundancy term: correlated bits in the SAME RAM are penalized ---
    for r in range(R):
        for i in range(d_eff):
            pi = variable_index(i, r, R)
            for k in range(i + 1, d_eff):
                cik = C[i, k]
                if cik != 0.0:
                    add(pi, variable_index(k, r, R), cik)

    # --- One-hot-per-bit off-diagonal: penalize a bit going to two RAMs r<s ---
    for i in range(d_eff):
        for r in range(R):
            pr = variable_index(i, r, R)
            for s in range(r + 1, R):
                add(pr, variable_index(i, s, R), 2.0 * lambda_bit)

    # --- Capacity-per-RAM off-diagonal: pairs of bits sharing a RAM, i<k ---
    for r in range(R):
        for i in range(d_eff):
            pi = variable_index(i, r, R)
            for k in range(i + 1, d_eff):
                add(pi, variable_index(k, r, R), 2.0 * lambda_ram)

    return Q
