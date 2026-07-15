"""
Solving / evaluating the bit-to-RAM assignment QUBO.

Provides:
  - random_feasible_assignment : a uniformly random valid partition (R groups of size a)
  - decode_solution            : QUBO sample -> x matrix and per-bit assigned RAM(s)
  - check_constraints          : verify one-hot-per-bit and per-RAM-capacity
  - assignment_energy          : full QUBO energy of a sample (incl. penalties)
  - within_ram_redundancy      : the objective's redundancy value (no penalties)
  - solve_sa                   : simulated annealing via dwave-neal (if available)
  - solve_local_search         : feasible-space local search fallback (always available)

Representations
---------------
  * assign : int array [d_eff], assign[i] = r  (which RAM bit i belongs to).
             A feasible assign has each r in {0..R-1} appearing exactly `a` times.
  * x      : uint8 matrix [d_eff, R], x[i, r] = 1 iff bit i assigned to RAM r.
  * sample : dict {flat_var_index: 0/1} using variable_index(i, r, R) = i*R + r.
"""

from __future__ import annotations

import numpy as np

from assignment_qubo import variable_index

__all__ = [
    "random_feasible_assignment", "assign_to_x", "x_to_sample", "decode_solution",
    "check_constraints", "assignment_energy", "within_ram_redundancy",
    "solve_sa", "solve_local_search", "HAS_NEAL",
]

try:
    import neal  # dwave-neal
    HAS_NEAL = True
except Exception:
    HAS_NEAL = False


# ---------------------------------------------------------------------------
# Representations / conversions
# ---------------------------------------------------------------------------
def random_feasible_assignment(d_eff: int, R: int, a: int, rng: np.random.Generator) -> np.ndarray:
    """Return a uniformly random feasible assignment (each RAM gets exactly `a` bits).

    Requires d_eff == R * a. Builds the multiset [0]*a + [1]*a + ... and shuffles it.
    """
    if d_eff != R * a:
        raise ValueError(f"need d_eff == R*a for a full partition ({d_eff} != {R*a})")
    labels = np.repeat(np.arange(R), a)
    rng.shuffle(labels)
    return labels.astype(int)


def assign_to_x(assign: np.ndarray, R: int) -> np.ndarray:
    d_eff = len(assign)
    x = np.zeros((d_eff, R), dtype=np.uint8)
    x[np.arange(d_eff), assign] = 1
    return x


def x_to_sample(x: np.ndarray) -> dict[int, int]:
    d_eff, R = x.shape
    return {variable_index(i, r, R): int(x[i, r]) for i in range(d_eff) for r in range(R)}


def decode_solution(sample: dict[int, int], d_eff: int, R: int):
    """QUBO sample -> (x matrix [d_eff,R], list of assigned RAMs per bit).

    A bit may map to zero or several RAMs if the sample is infeasible; the assigned-RAM
    list captures that for diagnostics.
    """
    x = np.zeros((d_eff, R), dtype=np.uint8)
    for i in range(d_eff):
        for r in range(R):
            x[i, r] = int(sample.get(variable_index(i, r, R), 0))
    assigned = [list(np.where(x[i] == 1)[0]) for i in range(d_eff)]
    return x, assigned


# ---------------------------------------------------------------------------
# Feasibility, energy, objective
# ---------------------------------------------------------------------------
def check_constraints(x: np.ndarray, a: int) -> dict:
    """Verify one-hot-per-bit (row sums == 1) and per-RAM capacity (col sums == a)."""
    d_eff, R = x.shape
    row = x.sum(axis=1)     # bits per bit-row -> should all be 1
    col = x.sum(axis=0)     # bits per RAM     -> should all be a
    bit_ok = bool(np.all(row == 1))
    ram_ok = bool(np.all(col == a))
    violations = int(np.sum(row != 1) + np.sum(col != a))
    return {
        "feasible": bit_ok and ram_ok,
        "bit_onehot_ok": bit_ok,
        "ram_capacity_ok": ram_ok,
        "violations": violations,
        "row_sums": row.tolist(),
        "col_sums": col.tolist(),
    }


def assignment_energy(Q: dict[tuple[int, int], float], sample: dict[int, int]) -> float:
    """Full QUBO energy x^T Q x for an upper-triangular coefficient dict."""
    e = 0.0
    for (p, q), v in Q.items():
        xp = sample.get(p, 0)
        if xp == 0:
            continue
        xq = sample.get(q, 0)
        if xq == 0:
            continue
        e += v
    return float(e)


def within_ram_redundancy(assign: np.ndarray, C: np.ndarray, R: int) -> float:
    """Objective value (no penalties): sum over RAMs of within-RAM redundancy.

    For each RAM, sum C[i,k] over pairs of bits i<k assigned to that RAM.
    Only defined for feasible (one-hot) assignments given as `assign`.
    """
    total = 0.0
    for r in range(R):
        bits = np.where(assign == r)[0]
        for a_idx in range(len(bits)):
            for b_idx in range(a_idx + 1, len(bits)):
                total += C[bits[a_idx], bits[b_idx]]
    return float(total)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
def solve_sa(Q: dict[tuple[int, int], float], num_vars: int,
             num_reads: int = 200, num_sweeps: int = 1000, seed: int = 42):
    """Simulated annealing via dwave-neal. Returns (best_sample, best_energy)."""
    if not HAS_NEAL:
        raise RuntimeError("dwave-neal not available; use solve_local_search")
    sampler = neal.SimulatedAnnealingSampler()
    ss = sampler.sample_qubo(Q, num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
    best = ss.first
    sample = {int(k): int(v) for k, v in best.sample.items()}
    # ensure all vars present
    for v in range(num_vars):
        sample.setdefault(v, 0)
    return sample, float(best.energy)


def solve_local_search(C: np.ndarray, d_eff: int, R: int, a: int,
                       rng: np.random.Generator, restarts: int = 20,
                       iters: int = 2000):
    """Feasible-space local search fallback (always available, no neal needed).

    Starts from random feasible partitions and repeatedly swaps two bits between
    different RAMs, keeping swaps that reduce within-RAM redundancy. Returns the best
    feasible `assign` found and its redundancy. Stays in the feasible space, so no
    penalty tuning is involved.
    """
    best_assign = None
    best_val = np.inf
    for _ in range(restarts):
        assign = random_feasible_assignment(d_eff, R, a, rng)
        val = within_ram_redundancy(assign, C, R)
        for _ in range(iters):
            i, j = rng.integers(0, d_eff, size=2)
            if assign[i] == assign[j]:
                continue
            assign[i], assign[j] = assign[j], assign[i]
            new_val = within_ram_redundancy(assign, C, R)
            if new_val <= val:
                val = new_val
            else:
                assign[i], assign[j] = assign[j], assign[i]  # revert
        if val < best_val:
            best_val, best_assign = val, assign.copy()
    return best_assign, float(best_val)
