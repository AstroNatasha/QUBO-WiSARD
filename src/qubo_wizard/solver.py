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
SimulatedAnnealingSolver   — dwave-neal classical SA (default backend)
OpenJijSASolver            — OpenJij SASampler (SA via C++ backend)
OpenJijSQASolver           — OpenJij SQASampler (Simulated Quantum Annealing;
                             path-integral MC of the transverse-field Ising model
                             via Suzuki-Trotter expansion)
QiskitSamplerSolver        — placeholder, not yet implemented

All three annealing solvers share the same solve() interface and return a
SolverResult with identical fields, making them drop-in replacements.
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
    "OpenJijSASolver",
    "OpenJijSQASolver",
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
# OpenJij SA  (classical simulated annealing, C++ backend)
# ------------------------------------------------------------------

class OpenJijSASolver(QUBOSolver):
    """
    Classical simulated annealing via OpenJij (oj.SASampler).

    Implements the same Metropolis-Hastings SA algorithm as dwave-neal but
    uses OpenJij's C++ backend, which is typically faster per sweep.
    The two solvers should converge to comparable energy levels given the
    same (num_reads, num_sweeps) budget, making their comparison a
    reproducibility/robustness check rather than a performance race.

    Parameters
    ----------
    num_reads : int
        Number of independent annealing runs. Best solution is returned.
    num_sweeps : int
        Number of sweep steps per run.
    seed : int
        Base random seed for reproducibility.
    """

    def __init__(
        self,
        num_reads: int = 500,
        num_sweeps: int = 2000,
        seed: int = 42,
    ) -> None:
        self.num_reads  = num_reads
        self.num_sweeps = num_sweeps
        self.seed       = seed
        self._sampler   = None

    def _get_sampler(self):
        if self._sampler is None:
            import openjij as oj
            self._sampler = oj.SASampler()
        return self._sampler

    def solve(self, Q: dict, num_vars: int, **kwargs) -> SolverResult:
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
# OpenJij SQA  (Simulated Quantum Annealing)
# ------------------------------------------------------------------

class OpenJijSQASolver(QUBOSolver):
    """
    Simulated Quantum Annealing via OpenJij (oj.SQASampler).

    Uses path-integral Monte Carlo to simulate the transverse-field Ising
    model (Suzuki-Trotter expansion). A decreasing transverse field Γ(t)
    acts as a quantum tunneling mechanism, allowing the sampler to escape
    local minima that trap classical SA.

    Relevant to CBCTQ: this solver simulates the quantum annealing process
    described by the Hamiltonian H = -Γ Σ_i σ^x_i + H_Ising, where H_Ising
    encodes our QUBO objective. The Trotter dimension replaces the quantum
    spin chain with a classical system in one extra dimension.

    Parameters
    ----------
    num_reads : int
        Number of independent SQA runs. Best solution is returned.
    num_sweeps : int
        Number of Monte Carlo sweeps per run.
    trotter : int or None
        Number of Trotter slices for the path-integral expansion.
        None uses OpenJij's internal default (typically 4).
        Larger values give a more accurate quantum simulation but are slower.
    seed : int
        Base random seed for reproducibility.
    """

    def __init__(
        self,
        num_reads: int = 500,
        num_sweeps: int = 2000,
        trotter: int | None = None,
        seed: int = 42,
    ) -> None:
        self.num_reads  = num_reads
        self.num_sweeps = num_sweeps
        self.trotter    = trotter
        self.seed       = seed
        self._sampler   = None

    def _get_sampler(self):
        if self._sampler is None:
            import openjij as oj
            self._sampler = oj.SQASampler()
        return self._sampler

    def solve(self, Q: dict, num_vars: int, **kwargs) -> SolverResult:
        num_reads  = kwargs.get("num_reads",  self.num_reads)
        num_sweeps = kwargs.get("num_sweeps", self.num_sweeps)
        trotter    = kwargs.get("trotter",    self.trotter)
        seed       = kwargs.get("seed",       self.seed)

        sampler = self._get_sampler()

        sqa_kwargs: dict = dict(num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
        if trotter is not None:
            sqa_kwargs["trotter"] = trotter

        t0 = time.perf_counter()
        sampleset = sampler.sample_qubo(Q, **sqa_kwargs)
        elapsed = time.perf_counter() - t0

        sample = sampleset.first.sample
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
# Future solvers — stub
# ------------------------------------------------------------------

class QiskitSamplerSolver(QUBOSolver):
    """Qiskit-based QUBO sampler — not yet implemented."""

    def solve(self, Q: dict, num_vars: int, **kwargs) -> SolverResult:
        raise NotImplementedError(
            "QiskitSamplerSolver is not yet implemented. "
            "Use SimulatedAnnealingSolver or OpenJijSQASolver."
        )
