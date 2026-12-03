"""Decoded Quantum Interferometry (DQI) for the QUBO-WiSARD Ising instances, written in Ket.

The (penalised) Ising energy E(w) = c0 + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j with z = (-1)^w is
a weighted max-2-XORSAT objective f(x) = c0 - E = sum_t c_t (-1)^{v_t + b_t . x} with m = n + n(n-1)/2
parity constraints (b_t = e_i or e_i + e_j, c_t = |coefficient|, v_t = [coefficient > 0]).

DQI (Jordan et al., arXiv:2408.08292) prepares sum_x P(f(x)) |x> by (i) preparing the weighted error
superposition sum_{|S|<=l} w_|S| (prod_{t in S} c_t)(-1)^{v.S} / sqrt(e_|S|(c^2)) |S>, (ii) computing
the syndrome B^T S, (iii) decoding S from the syndrome and uncomputing it, (iv) Hadamard on the
syndrome register.  As in the optimised construction of Khattar et al. (arXiv:2510.10967), the
error is stored *sparsely* as l index registers of ceil(log2(m+1)) qubits (index 0 = no error)
instead of an m-qubit one-hot register, so l = 2 needs 2*8 + 16 = 32 qubits instead of 152.

The dual code {d : B^T d = 0} of a dense 2-local instance contains weight-3 words (triangles
e_ij + e_jk + e_ik and e_i + e_j + e_ij), so its distance is 3: decoding is unique only for l <= 1.
For l = 2 we decode by table look-up to the maximum-amplitude error with the observed syndrome and
post-select on the index registers returning to |0> (failure = ambiguous syndrome).
"""

from __future__ import annotations

import itertools
from contextlib import contextmanager
from math import ceil, log2

import numpy as np
from scipy.linalg import eigh

from ket import RY, Process, X, Z, control, dump, H as Hgate


# --------------------------------------------------------------------------- problem
class XorsatInstance:
    def __init__(self, model):
        h, J, c0 = model.ising()
        n = len(h)
        cons = [((i,), float(h[i])) for i in range(n) if abs(h[i]) > 1e-12]
        cons += [((i, j), float(J[i, j])) for i in range(n) for j in range(i + 1, n) if abs(J[i, j]) > 1e-12]
        self.n, self.m, self.c0 = n, len(cons), float(c0)
        self.vars = [v for v, _ in cons]
        self.c = np.array([abs(a) for _, a in cons])
        self.v = np.array([1 if a > 0 else 0 for _, a in cons], dtype=np.uint8)
        # syndrome of each constraint as an n-bit integer in Ket order (variable i <-> bit n-1-i)
        self.syn = np.array([sum(1 << (n - 1 - i) for i in vs) for vs in self.vars], dtype=np.int64)

    def f_table(self):
        """f(x) for every x in Ket order (= c0 - E)."""
        n = self.n
        x = np.arange(1 << n)
        out = np.zeros(1 << n)
        for t in range(self.m):
            par = np.bitwise_count(x & self.syn[t]) & 1 if hasattr(np, "bitwise_count") else \
                np.array([bin(v).count("1") & 1 for v in (x & self.syn[t])])
            par = (np.asarray(par, dtype=np.int64) + int(self.v[t])) & 1
            out += self.c[t] * (1 - 2 * par)
        return out


def _esym(c2, k):
    """elementary symmetric polynomial e_k of the values c2."""
    e = np.zeros(k + 1); e[0] = 1.0
    for x in c2:
        e[1:] = e[1:] + x * e[:-1]
    return e[k]


# --------------------------------------------------------------------------- analytic model
class DQI:
    def __init__(self, inst: XorsatInstance, ell: int):
        self.I, self.ell = inst, ell
        m = inst.m
        self.errors = [S for k in range(ell + 1) for S in itertools.combinations(range(m), k)]
        c2 = inst.c ** 2
        self.norm = [np.sqrt(_esym(c2, k)) for k in range(ell + 1)]
        self.amp = np.array([np.prod(inst.c[list(S)]) * (-1) ** int(inst.v[list(S)].sum()) / self.norm[len(S)]
                             for S in self.errors])          # per-component normalised amplitudes
        self.k_of = np.array([len(S) for S in self.errors])
        self.synd = np.array([np.bitwise_xor.reduce(inst.syn[list(S)]) if S else 0 for S in self.errors])
        # minimum-weight decoder (ties: largest |amplitude|): syndrome -> error index
        self.decoder = {}
        for idx in sorted(range(len(self.errors)), key=lambda i: (self.k_of[i], -abs(self.amp[i]))):
            self.decoder.setdefault(int(self.synd[idx]), idx)
        self.decoded = np.array([self.decoder[int(s)] == i for i, s in enumerate(self.synd)])
        self.unique = len(self.decoder) == len(self.errors)

    def components(self):
        """Phi[:, k]: post-selected output amplitudes (Ket order) of the weight-k component."""
        n = self.I.n
        Phi = np.zeros((1 << n, self.ell + 1))
        for k in range(self.ell + 1):
            vec = np.zeros(1 << n)
            sel = self.decoded & (self.k_of == k)
            np.add.at(vec, self.synd[sel], self.amp[sel])
            Phi[:, k] = fwht(vec) / np.sqrt(1 << n)
        return Phi

    def optimal_w(self):
        """w maximising <f> of the post-selected state (generalised eigenproblem)."""
        Phi = self.components()
        f = self.I.f_table()
        M = Phi.T @ (f[:, None] * Phi); G = Phi.T @ Phi
        vals, vecs = eigh(M, G + 1e-14 * np.eye(len(G)))
        w = vecs[:, -1]; w = w / np.linalg.norm(w)
        return w * np.sign(w[0] if abs(w[0]) > 1e-12 else 1.0)

    def output(self, w):
        Phi = self.components()
        psi = Phi @ w
        p_succ = float(psi @ psi / (w @ w))
        return psi ** 2 / (psi @ psi), p_succ


def fwht(a):
    a = a.copy(); h = 1
    while h < len(a):
        a = a.reshape(-1, 2 * h)
        a[:, :h], a[:, h:] = a[:, :h] + a[:, h:], a[:, :h] - a[:, h:]
        a = a.reshape(-1); h *= 2
    return a


# --------------------------------------------------------------------------- Ket circuit
@contextmanager
def on_value(reg, value):
    """Control on a register holding `value` (Ket order: reg[0] is the MSB)."""
    n = len(reg)
    zeros = [reg[i] for i in range(n) if not (value >> (n - 1 - i)) & 1]
    for qb in zeros:
        X(qb)
    with control(reg):
        yield
    for qb in zeros:
        X(qb)


def _xor_value(reg, value):
    n = len(reg)
    for i in range(n):
        if (value >> (n - 1 - i)) & 1:
            X(reg[i])


def _real_amplitudes(reg, amp):
    """Prepare sum_v amp[v] |v> (real, signed amplitudes, len(amp) = 2^len(reg)) with a tree of
    (controlled) RY rotations; used only for the tiny (l+1)-valued weight register."""
    amp = np.asarray(amp, dtype=float)
    def rec(level, prefix, vec):
        if level == len(reg):
            return
        half = len(vec) // 2
        lo, hi = vec[:half], vec[half:]
        if level == len(reg) - 1:                       # last qubit: signed angle
            theta = 2 * np.arctan2(hi[0], lo[0])
        else:
            theta = 2 * np.arctan2(np.linalg.norm(hi), np.linalg.norm(lo))
        ctx = reg[:level]
        if level == 0:
            RY(theta, reg[0])
        else:
            with on_value(ctx, prefix):
                RY(theta, reg[level])
        if level < len(reg) - 1:
            rec(level + 1, prefix << 1, lo / (np.linalg.norm(lo) or 1))
            rec(level + 1, (prefix << 1) | 1, hi / (np.linalg.norm(hi) or 1))
    rec(0, 0, amp / np.linalg.norm(amp))


class DQICircuit:
    """Sparse-index DQI circuit in Ket, split into stages (for verification and cost accounting).

    Qubit layout: [weight/remaining counter (nk)] [flag (1)] [l index registers (b each)] [syndrome (n)].
    Index registers hold the chosen constraints in *descending* order, empty slots (value 0) last.
    """

    def __init__(self, dqi: DQI, w):
        self.D, self.w = dqi, np.asarray(w, dtype=float)
        I, ell = dqi.I, dqi.ell
        self.b = ceil(log2(I.m + 1))
        self.nk = max(1, ceil(log2(ell + 1)))
        self.n_qubits = self.nk + 1 + ell * self.b + I.n
        # suffix elementary symmetric sums E[j][t] = e_j(c_t^2, ..., c_{m-1}^2)
        c2 = I.c ** 2
        E = np.zeros((ell + 1, I.m + 1)); E[0, :] = 1.0
        for t in range(I.m - 1, -1, -1):
            for j in range(1, ell + 1):
                E[j, t] = E[j, t + 1] + c2[t] * E[j - 1, t + 1]
        self.E = E

    def split(self, q):
        ell, b, nk = self.D.ell, self.b, self.nk
        cnt, flag = q[:nk], q[nk]
        regs = [q[nk + 1 + r * b: nk + 1 + (r + 1) * b] for r in range(ell)]
        syn = q[nk + 1 + ell * b:]
        return cnt, flag, regs, syn

    # stage 1: weighted sparse Dicke state  sum_k w_k sum_{|S|=k} prod c (-1)^{v.S} / sqrt(e_k) |S>
    def prepare(self, q):
        I, ell = self.D.I, self.D.ell
        cnt, flag, regs, _ = self.split(q)
        amp = np.zeros(1 << self.nk); amp[:ell + 1] = self.w
        _real_amplitudes(cnt, amp)                        # counter = number of errors still to place
        c2, E = I.c ** 2, self.E
        for t in range(I.m):
            for j in range(1, ell + 1):                   # ascending j: each branch is treated once
                if E[j, t] <= 0:
                    continue
                p = c2[t] * E[j - 1, t + 1] / E[j, t]
                if p <= 0:
                    continue
                with on_value(cnt, j):
                    RY(2 * np.arcsin(np.sqrt(min(1.0, p))), flag)
                if I.v[t]:
                    Z(flag)                               # sign (-1)^{v_t} on the "include" branch
                with control(flag):
                    _xor_value(regs[j - 1], t + 1)        # write index into slot j-1
                    _xor_value(cnt, j ^ (j - 1))          # counter j -> j-1
                with on_value(cnt, j - 1):                # uncompute the flag
                    with on_value(regs[j - 1], t + 1):
                        X(flag)

    # stage 2: syndrome B^T S
    def syndrome(self, q):
        I = self.D.I
        _, _, regs, syn = self.split(q)
        for r in regs:
            for t in range(I.m):
                with on_value(r, t + 1):
                    for i in I.vars[t]:
                        X(syn[i])

    # stage 3: look-up decoder, uncomputes the index registers when decoding is correct
    def decode(self, q):
        D = self.D
        _, _, regs, syn = self.split(q)
        for s, eidx in D.decoder.items():
            S = sorted(D.errors[eidx], reverse=True)
            if not S:
                continue
            with on_value(syn, s):
                for r, t in zip(regs, S):
                    _xor_value(r, t + 1)

    # stage 4
    def hadamard(self, q):
        _, _, _, syn = self.split(q)
        Hgate(syn)

    def stages(self):
        return [("prepare", self.prepare), ("syndrome", self.syndrome), ("decode", self.decode),
                ("hadamard", self.hadamard)]

    def run(self, final_hadamard=False):
        """Execute stages 1-3 in a live sparse Ket process; return the post-selected syndrome
        amplitudes (index registers, counter and flag all |0>), success probability, qubit count."""
        n, nq = self.D.I.n, self.n_qubits
        p = Process(simulator="sparse", num_qubits=nq, execution="live", precision="double")
        q = p.alloc(nq)
        self.prepare(q); self.syndrome(q); self.decode(q)
        if final_hadamard:
            self.hadamard(q)
        out = np.zeros(1 << n, dtype=complex)
        for state, a in dump(q).states.items():
            if state >> n == 0:
                out[state & ((1 << n) - 1)] = a
        return out, float(np.vdot(out, out).real), nq


def ket_circuit(dqi: DQI, w, simulator="sparse", final_hadamard=False):
    return DQICircuit(dqi, w).run(final_hadamard)
