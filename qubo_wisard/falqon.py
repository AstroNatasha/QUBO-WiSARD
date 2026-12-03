"""FALQON (feedback-based quantum optimisation) in Ket, first and second order.

First order (Magann et al., PRL 129, 250502, 2022):
    |psi_k> = U_d(beta_k) U_p |psi_{k-1}>,  U_p = exp(-i H_p dt),  U_d(b) = exp(-i b H_d dt)
    beta_{k+1} = -A_k,  A_k = <psi_k| i[H_d, H_p] |psi_k>,  beta_1 = 0.
Second order (Arai et al., Phys. Rev. Research 7, 013035, 2025), hybrid rule:
    beta_{k+1} = -(A_k + dt C_k) / (2 dt B_k)  if |.| < |A_k|, else -A_k,
    B_k = <(1/2)[[H_d, H_p], H_d]>,  C_k = <[[H_d, H_p], H_p]>.

The loop runs in a single *live* Ket process: after each layer the expectation values are
evaluated immediately and the next layer is appended to the same process, i.e. the classical
feedback acts on the running (noiseless, state-vector) simulation without re-preparing it.
All commutators are built with Ket's Pauli algebra.

Drivers: "x" (|+>^n, H_d = sum_i X_i, H_p with the cardinality penalty) and "xy" (Dicke
|D^n_k>, H_d = 1/2 sum_ring (X_i X_j + Y_i Y_j), H_p without the penalty). The XY driver is
applied as the same parity-ordered ring product used by the QAOA ansatz.
"""

from __future__ import annotations

import numpy as np

from ket import RX, RXX, RYY, RZ, RZZ, H, Process, X, Y, Z, dump, exp_value, obs
from ket.qulib import prepare

from .qaoa import QAOAProblem


class Falqon:
    def __init__(self, problem: QAOAProblem):
        assert problem.mixer in ("x", "xy")
        self.P = problem

    def _hamiltonians(self, q):
        P = self.P
        with obs():
            hp = sum(float(P.h[i]) * Z(q[i]) for i in range(P.n) if P.h[i] != 0.0) + sum(
                float(J) * Z(q[i]) * Z(q[j]) for i, j, J in P.pairs)
            if P.mixer == "x":
                hd = sum(X(q[i]) for i in range(P.n))
            else:
                hd = sum(0.5 * (X(q[i]) * X(q[j]) + Y(q[i]) * Y(q[j])) for i, j in P.ring_edges)
            a_op = 1j * (hd @ hp - hp @ hd)                 # i[H_d, H_p]
            b_op = -0.5j * (a_op @ hd - hd @ a_op)          # (1/2)[[H_d, H_p], H_d]
            c_op = -1j * (a_op @ hp - hp @ a_op)            # [[H_d, H_p], H_p]
        return hp, a_op, b_op, c_op

    def _layer(self, q, beta, dt):
        P = self.P
        for i in range(P.n):
            if P.h[i] != 0.0:
                RZ(2 * dt * P.h[i], q[i])
        for i, j, J in P.pairs:
            RZZ(2 * dt * J, q[i], q[j])
        if P.mixer == "x":
            RX(2 * beta * dt, q)
        else:
            for i, j in P.ring_edges:
                RXX(beta * dt, q[i], q[j])
                RYY(beta * dt, q[i], q[j])

    def run(self, dt: float, layers: int, order: int = 1, checkpoints=(1, 2, 5, 10, 20, 50, 100, 200)):
        P = self.P
        proc = Process(simulator="dense", num_qubits=P.n, execution="live", precision="double")
        q = proc.alloc(P.n)
        if P.mixer == "x":
            H(q)
        else:
            prepare.dicke(P.k, q)
        hp, a_op, b_op, c_op = self._hamiltonians(q)
        betas, energies, rule, snaps = [], [], [], {}
        beta = 0.0
        for k in range(1, layers + 1):
            self._layer(q, beta, dt)
            betas.append(beta)
            A = float(exp_value(a_op).get())
            energies.append(float(exp_value(hp).get()))
            nxt, used = -A, "fo"
            if order == 2:
                Bv = float(exp_value(b_op).get()); Cv = float(exp_value(c_op).get())
                if abs(Bv) > 1e-12:
                    so = -(A + dt * Cv) / (2 * dt * Bv)
                    if Bv < 0:
                        so = -so
                    if abs(so) < abs(A):
                        nxt, used = so, "so"
            rule.append(used)
            beta = nxt
            if k in checkpoints or k == layers:
                probs = np.zeros(1 << P.n)
                for s, pr in dump(q).probability.items():
                    probs[s] = pr
                snaps[k] = P.metrics(probs)
        return dict(betas=betas, energies=energies, rule=rule, snapshots=snaps,
                    n_terms=dict(A=_nterms(a_op), B=_nterms(b_op), C=_nterms(c_op)))


def _nterms(h) -> int:
    return str(h).count("*")
