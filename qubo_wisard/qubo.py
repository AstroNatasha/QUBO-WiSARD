"""QUBO-WiSARD: post-training RAM-node selection as a QUBO, built with Ket.

E_c(w) = -alpha * sum_r U~_{c,r} w_r + beta * sum_{r<s} rho_{c,rs} w_r w_s
         + lam * (sum_r w_r - k)^2,          k = max(1, floor(kappa * R)).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from ket.qulib import exact_solver, parallel_tempering
from ket.qulib.qubo import QUBO


# --------------------------------------------------------------------------- #
# statistics extracted from the trained network
# --------------------------------------------------------------------------- #
def utility(resp: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Discriminative utility U[c, r] = TPR - FPR of RAM r inside discriminator c,
    min-max normalised to [0, 1] per discriminator."""
    C = resp.shape[1]
    U = np.zeros(resp.shape[1:])
    for c in range(C):
        pos, neg = resp[y == c, c], resp[y != c, c]
        U[c] = pos.mean(0) - neg.mean(0)
    lo, hi = U.min(1, keepdims=True), U.max(1, keepdims=True)
    return (U - lo) / np.maximum(hi - lo, 1e-12)


def _corr(Z: np.ndarray) -> np.ndarray:
    Z = Z.astype(np.float64)
    Z = Z - Z.mean(0)
    sd = np.sqrt((Z**2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num((Z.T @ Z) / np.outer(sd, sd))
    np.fill_diagonal(corr, 0.0)
    return np.clip(corr, 0.0, 1.0)


def redundancy(resp: np.ndarray, y: np.ndarray | None = None, mode: str = "cond") -> np.ndarray:
    """Pairwise redundancy rho[c, r, s] in [0, 1] between RAMs of discriminator c.

    mode="pearson": positive Pearson correlation of the responses over all samples.
    mode="cond":    class-conditional correlation, i.e. the average of the
                    correlations computed inside the positive (y == c) and the
                    negative (y != c) strata. It removes the correlation induced
                    by the label itself and measures *redundant errors*.
    """
    C, R = resp.shape[1:]
    rho = np.zeros((C, R, R))
    for c in range(C):
        if mode == "pearson" or y is None:
            rho[c] = _corr(resp[:, c])
        else:
            rho[c] = 0.5 * (_corr(resp[y == c, c]) + _corr(resp[y != c, c]))
    return rho


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
@dataclass
class RamSelectionQUBO:
    U: np.ndarray  # (R,)
    rho: np.ndarray  # (R, R) symmetric, zero diagonal
    k: int
    alpha: float = 1.0
    beta: float = 1.0
    lam: float = 0.5

    @property
    def R(self) -> int:
        return len(self.U)

    # ---- dense upper-triangular form:  E(w) = w^T Q w + const ------------- #
    def matrix(self) -> tuple[np.ndarray, float]:
        R, k = self.R, self.k
        Q = np.triu(self.beta * self.rho, 1) + np.triu(2 * self.lam * np.ones((R, R)), 1)
        Q[np.diag_indices(R)] = -self.alpha * self.U + self.lam * (1 - 2 * k)
        return Q, self.lam * k * k

    def energy(self, W: np.ndarray) -> np.ndarray:
        """Energy for a batch of bit vectors W (..., R)."""
        Q, c0 = self.matrix()
        W = np.asarray(W, dtype=np.float64)
        return np.einsum("...i,ij,...j->...", W, Q, W) + c0

    # ---- Ket model --------------------------------------------------------- #
    def ket_qubo(self) -> QUBO:
        q = QUBO()
        w = q.binary_vars(self.R)
        q += -self.alpha * sum(float(u) * wi for u, wi in zip(self.U, w))
        pairs = [
            float(self.beta * self.rho[r, s]) * w[r] * w[s]
            for r, s in itertools.combinations(range(self.R), 2)
            if self.rho[r, s] > 0
        ]
        if pairs:
            q += sum(pairs)
        q += self.lam * (sum(w) - self.k) ** 2
        return q

    # ---- Ising form  E = c + sum h_i z_i + sum J_ij z_i z_j,  w=(1-z)/2 ---- #
    def ising(self) -> tuple[np.ndarray, np.ndarray, float]:
        Q, c0 = self.matrix()
        R = self.R
        d = np.diag(Q).copy()
        Jfull = np.triu(Q, 1)
        J = Jfull / 4.0
        h = -d / 2.0 - (Jfull.sum(1) + Jfull.sum(0)) / 4.0
        const = c0 + d.sum() / 2.0 + Jfull.sum() / 4.0
        return h, J, const


def to_bits(state: int, n: int) -> np.ndarray:
    """Ket integer state (qubit 0 = MSB) -> bit vector."""
    return np.array([(state >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


def all_bitstrings(n: int) -> np.ndarray:
    """All 2^n bit vectors in Ket ordering (row index == Ket integer state)."""
    idx = np.arange(1 << n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.uint8)


def local_search(model: RamSelectionQUBO, w: np.ndarray) -> np.ndarray:
    """Best-improvement descent over single flips and add/remove swaps.

    Swaps keep the cardinality fixed, which single-flip Metropolis moves cannot
    do without crossing the (2*lambda-sized) penalty barrier.
    """
    Q, _ = model.matrix()
    d = np.diag(Q).copy()
    S = Q + Q.T
    np.fill_diagonal(S, 0.0)
    w = w.astype(np.float64).copy()
    while True:
        flip = (1 - 2 * w) * (d + S @ w)
        best_f = flip.min()
        on, off = np.flatnonzero(w == 1), np.flatnonzero(w == 0)
        best_s = np.inf
        if len(on) and len(off):
            sw = flip[on][:, None] + flip[off][None, :] - S[np.ix_(on, off)]
            i, j = np.unravel_index(np.argmin(sw), sw.shape)
            best_s = sw[i, j]
        if min(best_f, best_s) > -1e-12:
            return w.astype(np.uint8)
        if best_f <= best_s:
            w[np.argmin(flip)] = 1 - w[np.argmin(flip)]
        else:
            w[on[i]], w[off[j]] = 0, 1


def solve(model: RamSelectionQUBO, method: str = "auto", seed: int = 0, exact_max: int = 26):
    """Solve with the Ket classical solvers. Returns (bits, energy, method_used)."""
    q = model.ket_qubo()
    n = q.num_qubits
    if method == "auto":
        method = "exact" if n <= exact_max else "pt"
    if method == "exact":
        state, e = exact_solver(q, n)
    elif method == "pt":
        state, e = parallel_tempering(
            q, n, num_replicas=32, num_sweeps=4000, seed=seed, num_restarts=4
        )
    elif method == "pt_raw":  # parallel tempering without the polish (for the solver study)
        state, e = parallel_tempering(q, n, num_replicas=32, num_sweeps=4000, seed=seed, num_restarts=4)
        return to_bits(state, n), float(e), method
    else:
        raise ValueError(method)
    bits = to_bits(state, n)
    if method == "pt":
        bits = local_search(model, bits)
        e = float(model.energy(bits))
    return bits, float(e), method


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #
def topk_utility(U: np.ndarray, k: int) -> np.ndarray:
    m = np.zeros(len(U), dtype=np.uint8)
    m[np.argsort(-U, kind="stable")[:k]] = 1
    return m


def greedy_qubo(model: RamSelectionQUBO, k: int) -> np.ndarray:
    """Greedy mRMR-style forward selection of exactly k RAMs under the QUBO
    utility/redundancy terms (no cardinality penalty)."""
    sel: list[int] = []
    rest = list(range(model.R))
    for _ in range(k):
        gain = [
            model.alpha * model.U[j] - model.beta * sum(model.rho[j, s] for s in sel)
            for j in rest
        ]
        j = rest[int(np.argmax(gain))]
        sel.append(j)
        rest.remove(j)
    m = np.zeros(model.R, dtype=np.uint8)
    m[sel] = 1
    return m


def random_mask(R: int, k: int, rng: np.random.Generator) -> np.ndarray:
    m = np.zeros(R, dtype=np.uint8)
    m[rng.choice(R, k, replace=False)] = 1
    return m
