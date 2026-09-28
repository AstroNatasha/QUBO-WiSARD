"""SimulatedAnnealingSolver against brute-force enumeration on a tiny QUBO.

Requires dwave-neal (core dependency). Skipped if it is not installed.
"""

from itertools import product

import numpy as np
import pytest

from qubo_wisard.qubo import build_qubo_matrix
from qubo_wisard.solver import SimulatedAnnealingSolver, SolverResult

neal = pytest.importorskip("neal")


def _energy(Q, bits):
    e = 0.0
    for (r, s), coeff in Q.items():
        if r == s:
            e += coeff * bits[r]
        else:
            e += coeff * bits[r] * bits[s]
    return e


def _brute_force_min(Q, n):
    best_bits, best_energy = None, float("inf")
    for bits in product((0, 1), repeat=n):
        e = _energy(Q, bits)
        if e < best_energy:
            best_energy, best_bits = e, bits
    return np.array(best_bits, dtype=np.uint8), best_energy


def test_simulated_annealing_matches_brute_force_on_tiny_qubo():
    U = np.array([0.1, 0.9, 0.3, 0.7])
    R = np.array(
        [
            [0.0, 0.5, 0.1, 0.2],
            [0.5, 0.0, 0.3, 0.4],
            [0.1, 0.3, 0.0, 0.6],
            [0.2, 0.4, 0.6, 0.0],
        ]
    )
    Q = build_qubo_matrix(U, R, alpha=3.0, beta=0.2, lam=1.5, k=2)

    _, brute_energy = _brute_force_min(Q, n=4)

    solver = SimulatedAnnealingSolver(num_reads=200, num_sweeps=500, seed=7)
    result = solver.solve(Q, num_vars=4)

    assert isinstance(result, SolverResult)
    assert result.weights.shape == (4,)
    assert result.weights.dtype == np.uint8
    assert result.time_s >= 0.0
    # SA should land on a global optimum for a 4-variable problem at this
    # budget. Compare energies (there may be more than one minimizer) and
    # cross-check the reported energy against the QUBO evaluated directly.
    assert np.isclose(result.energy, brute_energy, atol=1e-9)
    assert np.isclose(_energy(Q, result.weights), brute_energy, atol=1e-9)


def test_solver_handles_variables_absent_from_q():
    # num_vars larger than any index referenced in Q: absent vars must read 0.
    Q = {(0, 0): -1.0, (1, 1): -1.0, (0, 1): 0.1}
    solver = SimulatedAnnealingSolver(num_reads=50, num_sweeps=100, seed=1)
    result = solver.solve(Q, num_vars=5)
    assert result.weights.shape == (5,)
    assert result.weights[2:].sum() == 0
