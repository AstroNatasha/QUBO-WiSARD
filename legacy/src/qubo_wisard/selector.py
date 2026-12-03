"""High-level orchestration of the QUBO RAM-selection pipeline.

QUBOSelector composes the existing pipeline functions in
activation / utility / redundancy / qubo / solver / inference; it introduces no
new scientific behavior. Every intermediate quantity it computes (utility,
redundancy, QUBO matrices, per-class solver energies) is kept on the instance so
the pipeline stays inspectable rather than becoming a black box:

    build_activation_tensor
        -> compute_margin_utility
        -> compute_redundancy_matrix
        -> build_qubo_for_all_classes
        -> QUBOSolver.solve (one call per class)
        -> predict_sparse

Researchers who need finer control (e.g. a custom utility metric, or solving the
QUBOs on a different backend per class) should call the lower-level functions in
this package directly rather than going through QUBOSelector.
"""

from __future__ import annotations

import time

import numpy as np

from .activation import build_activation_tensor
from .inference import predict_sparse
from .qubo import build_qubo_for_all_classes
from .redundancy import compute_redundancy_matrix
from .solver import (
    OpenJijSASolver,
    OpenJijSQASolver,
    QiskitSamplerSolver,
    QUBOSolver,
    SimulatedAnnealingSolver,
)
from .utility import compute_margin_utility

__all__ = ["QUBOSelector"]

_SOLVERS = {
    "neal": SimulatedAnnealingSolver,
    "openjij_sa": OpenJijSASolver,
    "openjij_sqa": OpenJijSQASolver,
    "qiskit": QiskitSamplerSolver,
}


def _make_solver(solver, solver_kwargs: dict) -> QUBOSolver:
    if isinstance(solver, QUBOSolver):
        return solver
    if isinstance(solver, str):
        try:
            cls = _SOLVERS[solver]
        except KeyError as e:
            raise ValueError(
                f"unknown solver {solver!r}; expected one of {list(_SOLVERS)} "
                "or a QUBOSolver instance"
            ) from e
        return cls(**solver_kwargs)
    raise TypeError(f"solver must be a str or QUBOSolver instance, got {type(solver)!r}")


class QUBOSelector:
    """QUBO-based RAM-node selection for a fitted WiSARD model.

    Minimizes, per class c, the same objective as `build_qubo_matrix`:

        E_c(w) = -alpha * sum_r U[c,r] * w_r
               + beta  * sum_{r<s} R[r,s] * w_r * w_s
               + lam   * (sum_r w_r - k)^2

    with k = max(1, floor(k_ratio * n_rams)).

    Parameters
    ----------
    alpha, beta, lam : float
        QUBO coefficients. See `qubo_wisard.qubo.build_qubo_matrix`.
    k_ratio : float in (0, 1]
        Target compression ratio.
    gamma : float
        Uniform activation cost added to every diagonal term (default 0.0).
    solver : str | QUBOSolver
        One of "neal" (SimulatedAnnealingSolver, default), "openjij_sa"
        (OpenJijSASolver), "openjij_sqa" (OpenJijSQASolver), "qiskit"
        (QiskitSamplerSolver, currently a stub that raises NotImplementedError),
        or a QUBOSolver instance.
    solver_kwargs : dict | None
        Passed to the solver's constructor when `solver` is a string
        (e.g. num_reads, num_sweeps).
    random_state : int
        Base seed. Class c is solved with seed=random_state + c_idx, so each
        class's solve is independently reproducible.

    Attributes (set by `fit`)
    --------------------------
    utility_ : ndarray [n_classes, n_rams]
    redundancy_ : ndarray [n_rams, n_rams]
    qubo_matrices_ : dict[int, dict[(int, int), float]]
        One QUBO dict per class index, as returned by build_qubo_for_all_classes.
    weights_ : ndarray [n_classes, n_rams], uint8
        Binary RAM selection. weights_[c, r] = 1 means RAM r is kept for class c.
    energies_ : ndarray [n_classes], float
        QUBO objective value of the selected solution, per class.
    k_ : int
        Resolved cardinality target (same for every class: n_rams is shared).
    solve_time_s_ : float
        Total wall-clock time spent in the solver, summed over classes.
    """

    def __init__(
        self,
        alpha: float = 3.0,
        beta: float = 0.2,
        lam: float = 1.5,
        k_ratio: float = 0.6,
        gamma: float = 0.0,
        solver: str | QUBOSolver = "neal",
        solver_kwargs: dict | None = None,
        random_state: int = 42,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.lam = lam
        self.k_ratio = k_ratio
        self.gamma = gamma
        self.solver = solver
        self.solver_kwargs = dict(solver_kwargs) if solver_kwargs else {}
        self.random_state = random_state

    def fit(
        self,
        model,
        X_val: np.ndarray,
        y_val: np.ndarray,
        batch_size: int | None = None,
        verbose: bool = False,
    ) -> "QUBOSelector":
        """Fit the RAM selection on a held-out validation set.

        Parameters
        ----------
        model : WiSARD
            A fitted WiSARD instance.
        X_val, y_val : ndarray
            Held-out validation samples and labels, used to estimate utility
            and redundancy and to select RAMs. Must not be the training set.
        batch_size : int | None
            Passed to build_activation_tensor.
        verbose : bool
            Show progress bars for activation-tensor construction.

        Returns
        -------
        self
        """
        n_classes = len(model.classes_)
        n_rams = model.n_rams

        A = build_activation_tensor(model, X_val, batch_size=batch_size, verbose=verbose)
        self.utility_ = compute_margin_utility(A, y_val, classes=model.classes_)
        self.redundancy_ = compute_redundancy_matrix(A)

        self.qubo_matrices_ = build_qubo_for_all_classes(
            self.utility_, self.redundancy_,
            self.alpha, self.beta, self.lam, self.k_ratio, self.gamma,
        )
        self.k_ = max(1, int(self.k_ratio * n_rams))

        weights = np.zeros((n_classes, n_rams), dtype=np.uint8)
        energies = np.zeros(n_classes, dtype=np.float64)
        total_time = 0.0
        solver = _make_solver(self.solver, self.solver_kwargs)

        for c_idx, Q in self.qubo_matrices_.items():
            kwargs = dict(self.solver_kwargs)
            kwargs.setdefault("seed", self.random_state + c_idx)
            t0 = time.perf_counter()
            result = solver.solve(Q, n_rams, **kwargs)
            total_time += time.perf_counter() - t0
            weights[c_idx] = result.weights
            energies[c_idx] = result.energy

        self.weights_ = weights
        self.energies_ = energies
        self.solve_time_s_ = total_time

        return self

    def predict(
        self,
        model,
        X: np.ndarray,
        batch_size: int = 512,
        verbose: bool = True,
    ) -> np.ndarray:
        """Predict labels using only the RAMs selected by `fit`."""
        if not hasattr(self, "weights_"):
            raise RuntimeError("QUBOSelector.fit must be called before predict")
        return predict_sparse(model, X, self.weights_, batch_size=batch_size, verbose=verbose)
