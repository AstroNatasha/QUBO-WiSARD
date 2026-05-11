"""
Solver abstractions for QUBO optimisation.

Interface
---------
All solvers implement QUBOSolver.solve(Q, num_vars, **kwargs) → SolverResult.

Adding a new solver:
    class MyNewSolver(QUBOSolver):
        def solve(self, Q, num_vars, **kwargs) -> SolverResult:
            ...

Available solvers
-----------------
SimulatedAnnealingSolver   — dwave-neal (classical, available now)
OpenJijSolver              — placeholder, not yet implemented
QiskitSamplerSolver        — placeholder, not yet implemented
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

__all__ = [
    "SolverResult",
    "QUBOSolver",
    "SimulatedAnnealingSolver",
]


# ------------------------------------------------------------------
# Result container
# ------------------------------------------------------------------

@dataclass
class SolverResult:
    """
    Standardised output from any QUBO solver.

    Attributes
    ----------
    weights : ndarray [n_vars], uint8
        Binary solution vector. weights[r] = 1 means RAM r is selected.
    energy : float
        QUBO objective value for this solution (lower is better).
    time_s : float
        Wall-clock time spent solving, in seconds.
    """
    weights: np.ndarray
    energy: float
    time_s: float


# ------------------------------------------------------------------
# Abstract base
# ------------------------------------------------------------------

class QUBOSolver(ABC):
    """
    Abstract interface for QUBO solvers.

    All concrete solvers must implement solve(). The **kwargs mechanism
    allows per-call overrides of any solver-specific parameter (num_reads,
    num_sweeps, seed, etc.) without changing the constructor defaults.
    """

    @abstractmethod
    def solve(self, Q: dict, num_vars: int, **kwargs) -> SolverResult:
        """
        Solve a QUBO problem.

        Parameters
        ----------
        Q : dict {(int, int): float}
            QUBO coefficient dict. Diagonal (r, r) and upper-triangular (r, s)
            with r < s. Compatible with the dimod/dwave-neal format.
        num_vars : int
            Total number of binary variables (0 … num_vars−1).
            Required to reconstruct the full weights vector even when some
            variables have zero coefficient and do not appear in Q.
        **kwargs
            Solver-specific parameters that override instance defaults.

        Returns
        -------
        SolverResult
        """


# ------------------------------------------------------------------
# Simulated annealing (dwave-neal)
# ------------------------------------------------------------------

class SimulatedAnnealingSolver(QUBOSolver):
    """
    Classical simulated annealing via dwave-neal.

    Default hyperparameters match the final notebook experiment (cells 34/37).
    Any parameter can be overridden per call via **kwargs.

    Parameters
    ----------
    num_reads : int
        Number of independent annealing runs. Best solution is returned.
    num_sweeps : int
        Number of sweep steps per run.
    seed : int
        Base random seed. When solving multiple QUBOs in a loop, pass
        seed=base_seed + c_idx to keep each class reproducible.
    """

    def __init__(
        self,
        num_reads: int = 500,
        num_sweeps: int = 2000,
        seed: int = 42,
    ) -> None:
        self.num_reads = num_reads
        self.num_sweeps = num_sweeps
        self.seed = seed
        self._sampler = None  # lazy initialisation — avoids import at module load

    def _get_sampler(self):
        if self._sampler is None:
            import neal  # deferred import: only required when this solver is used
            self._sampler = neal.SimulatedAnnealingSampler()
        return self._sampler

    def solve(self, Q: dict, num_vars: int, **kwargs) -> SolverResult:
        """
        Run simulated annealing and return the best binary solution found.

        kwargs override instance defaults:
            num_reads, num_sweeps, seed
        """
        num_reads  = kwargs.get("num_reads",  self.num_reads)
        num_sweeps = kwargs.get("num_sweeps", self.num_sweeps)
        seed       = kwargs.get("seed",       self.seed)

        sampler = self._get_sampler()

        t0 = time.perf_counter()
        sampleset = sampler.sample_qubo(
            Q,
            num_reads=num_reads,
            num_sweeps=num_sweeps,
            seed=seed,
        )
        elapsed = time.perf_counter() - t0

        sample = sampleset.first.sample
        # sample.get(r, 0): gracefully handles vars absent from Q (value = 0)
        weights = np.array(
            [sample.get(r, 0) for r in range(num_vars)],
            dtype=np.uint8,
        )

        return SolverResult(
            weights=weights,
            energy=float(sampleset.first.energy),
            time_s=elapsed,
        )


# ------------------------------------------------------------------
# Future solvers — stubs only
# ------------------------------------------------------------------

class OpenJijSolver(QUBOSolver):
    """OpenJij simulated / quantum annealing solver — not yet implemented."""

    def solve(self, Q: dict, num_vars: int, **kwargs) -> SolverResult:
        raise NotImplementedError(
            "OpenJijSolver is not yet implemented. "
            "Use SimulatedAnnealingSolver for now."
        )


class QiskitSamplerSolver(QUBOSolver):
    """Qiskit-based QUBO sampler — not yet implemented."""

    def solve(self, Q: dict, num_vars: int, **kwargs) -> SolverResult:
        raise NotImplementedError(
            "QiskitSamplerSolver is not yet implemented. "
            "Use SimulatedAnnealingSolver for now."
        )
