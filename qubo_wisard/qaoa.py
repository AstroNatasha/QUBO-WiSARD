"""QAOA for the QUBO-WiSARD RAM-selection problem, written in Ket.

Two ansatze are supported:

* ``"x"``  - standard QAOA: |+>^n initial state, transverse-field mixer
            U_M(b) = prod_i exp(-i b X_i) and the full (soft-penalty) cost.
* ``"xyw"`` - XY mixer warm-started from the top-k-utility basis state
            (no state-preparation entanglers).
* ``"xy"`` - QAOA with the XY (ring, parity-ordered) mixer:
            Dicke initial state |D^n_k>, U_M(b) = prod_{(i,j)} exp(-i b (XX+YY)/2).
            The mixer preserves the Hamming weight, so the cardinality
            constraint becomes *hard* and its penalty is dropped from the
            phase separator (it is constant inside the weight-k subspace).
"""

from __future__ import annotations

from functools import partial

import numpy as np
from scipy.optimize import minimize

from ket import RX, RXX, RYY, RZ, RZZ, H, X, Process, Z, dump, exp_value, obs
from ket.qulib import prepare

from .qubo import RamSelectionQUBO, all_bitstrings


class QAOAProblem:
    def __init__(self, model: RamSelectionQUBO, mixer: str = "x", tol: float = 1e-9):
        self.model, self.mixer, self.n, self.k = model, mixer, model.R, model.k
        cost = model if mixer == "x" else RamSelectionQUBO(model.U, model.rho, model.k, model.alpha, model.beta, 0.0)
        h, J, _ = cost.ising()
        self.scale = max(np.abs(h).max(), np.abs(J).max())
        self.h, self.J = h / self.scale, J / self.scale
        self.pairs = [(i, j, self.J[i, j]) for i in range(self.n) for j in range(i + 1, self.n) if abs(self.J[i, j]) > tol]
        # exact energy landscape of the *full* model, Ket ordering
        self.W = all_bitstrings(self.n)
        self.E = model.energy(self.W)
        self.weight = self.W.sum(1)
        self.warm = np.zeros(self.n, dtype=np.uint8)  # top-k utility mask
        self.warm[np.argsort(-model.U, kind="stable")[: self.k]] = 1
        h0, J0, c0 = model.ising()  # observable: the full (soft-penalty) energy
        self._obs = ([float(v) for v in h0], J0.astype(float), float(c0))
        self.feasible = self.weight == self.k
        n = self.n
        self.ring_edges = [(i, i + 1) for i in range(0, n - 1, 2)] + [(i, (i + 1) % n) for i in range(1, n, 2)]

    # ------------------------------------------------------------------ #
    def circuit(self, gammas, betas, q):
        if self.mixer == "x":
            H(q)
        elif self.mixer == "xy":
            prepare.dicke(self.k, q)
        else:  # "xyw": warm start from a classical feasible basis state
            for i in np.flatnonzero(self.warm):
                X(q[int(i)])
        for g, b in zip(gammas, betas):
            for i in range(self.n):
                if self.h[i] != 0.0:
                    RZ(2 * g * self.h[i], q[i])
            for i, j, Jij in self.pairs:
                RZZ(2 * g * Jij, q[i], q[j])
            if self.mixer == "x":
                RX(2 * b, q)
            else:
                for i, j in self.ring_edges:  # exp(-i b (XX + YY) / 2)
                    RXX(b, q[i], q[j])
                    RYY(b, q[i], q[j])

    def gate(self, params):
        p = len(params) // 2
        return partial(self.circuit, params[:p], params[p:])

    def probabilities(self, params) -> np.ndarray:
        proc = Process(simulator="dense", num_qubits=self.n, precision="double")
        q = proc.alloc(self.n)
        self.gate(params)(q)
        probs = np.zeros(1 << self.n)
        for s, pr in dump(q).probability.items():
            probs[s] = pr
        return probs

    def expectation(self, params) -> float:
        """<E> of the full QUBO via Ket's exact expectation value (no state dump)."""
        proc = Process(simulator="dense", num_qubits=self.n, precision="double")
        q = proc.alloc(self.n)
        self.gate(params)(q)
        h, J, c0 = self._obs
        with obs():
            ham = c0 + sum(h[i] * Z(q[i]) for i in range(self.n)) + sum(
                J[i, j] * Z(q[i]) * Z(q[j]) for i in range(self.n) for j in range(i + 1, self.n) if J[i, j] != 0.0)
        return float(exp_value(ham).get())

    # ------------------------------------------------------------------ #
    def optimize(self, p: int, restarts: int, seed: int = 0, maxiter: int = 400):
        rng = np.random.default_rng(seed)
        inits = []
        # linear-ramp (TQA-like) initialisation + random restarts
        dt = 0.75
        ramp = np.arange(1, p + 1) / (p + 1)
        inits.append(np.concatenate([ramp * dt, (1 - ramp) * dt]))
        for _ in range(restarts - 1):
            inits.append(np.concatenate([rng.uniform(0, np.pi / 2, p), rng.uniform(0, np.pi / 2, p)]))
        runs = []
        for x0 in inits:
            nfev = [0]

            def f(x):
                nfev[0] += 1
                return self.expectation(x)

            res = minimize(f, x0, method="COBYLA", options=dict(maxiter=maxiter, rhobeg=0.2))
            runs.append(dict(params=res.x.tolist(), energy=float(res.fun), nfev=nfev[0], init="ramp" if not runs else "random"))
        return runs

    # ------------------------------------------------------------------ #
    def metrics(self, probs: np.ndarray) -> dict:
        E = self.E
        order = np.argsort(E, kind="stable")
        e_min, e_max = E[order[0]], E.max()
        n_low = max(1, int(np.ceil(0.01 * len(E))))
        Ef = E[self.feasible]
        ef_min = Ef.min()
        opt_feas = np.flatnonzero(self.feasible & (np.abs(E - ef_min) < 1e-9))
        exp_e = float(probs @ E)
        pf = probs[self.feasible].sum()
        return dict(
            exp_energy=exp_e,
            approx_ratio=float((e_max - exp_e) / (e_max - e_min)),
            p_opt=float(probs[order[0]]),
            p_top10=float(probs[order[:10]].sum()),
            p_low1=float(probs[order[:n_low]].sum()),
            enrich_opt=float(probs[order[0]] * len(E)),
            enrich_low1=float(probs[order[:n_low]].sum() / (n_low / len(E))),
            p_feasible=float(pf),
            p_opt_feasible=float(probs[opt_feas].sum()),
            approx_ratio_feasible=float((Ef.max() - (probs[self.feasible] @ Ef) / max(pf, 1e-12)) / (Ef.max() - ef_min)),
            mean_weight=float(probs @ self.weight),
        )
