"""Exact statevector emulation of QAOA for the WiSARD structural design problem.

This is a REAL quantum emulation: it evolves a full complex statevector of 2**n
amplitudes under the gates it claims to apply. It is not a metaphor and not a
classical heuristic wearing quantum vocabulary. It is also not quantum hardware and
not a claim of advantage: at the sizes used here the state fits in one megabyte and
brute force is faster than everything below.

What it exists to demonstrate, both from docs/formulation.tex:

  Decision D  a k-local cost term is implementable as a CNOT ladder + Rz + inverse
              ladder, with NO ancillas. `cost_layer_gates` applies exactly that
              circuit, gate by gate, and `verify_ladder_construction` checks it
              against the diagonal phases it is supposed to reproduce.

  Decision E  an XY mixer preserves the one-hot family exactly but does NOT preserve
              the cardinality family. `analyze_constraint_preservation` measures both,
              turning the documented design tension into numbers.

Conventions
-----------
Qubit v of `n_qubits` corresponds to bit (n_qubits - 1 - v) of the basis index, so
that reshaping the state to (2,) * n_qubits puts qubit v on axis v. Variable x_{i,r}
of the formulation maps to qubit `var_index(i, r, R) = i * R + r`, which makes the R
qubits of one bit's one-hot group contiguous.

Everything runs on numpy. Qiskit is optional and used only to cross-check the
simulator; see `cross_check_with_qiskit`.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


# ---------------------------------------------------------------------------
# basis helpers
# ---------------------------------------------------------------------------

def _qubit_mask(qubits, n_qubits):
    """Integer mask selecting `qubits` under this module's index convention."""
    mask = 0
    for q in qubits:
        mask |= 1 << (n_qubits - 1 - q)
    return mask


@lru_cache(maxsize=8)
def _indices(n_qubits):
    return np.arange(1 << n_qubits, dtype=np.int64)


def _popcount(values):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    # NOTE: fallback for numpy < 2.0.
    out = np.zeros_like(values)
    v = values.copy()
    while np.any(v):
        out += (v & 1).astype(out.dtype)
        v >>= 1
    return out


def parity_sign(qubits, n_qubits):
    """(+1/-1) array giving the eigenvalue of the Pauli-Z product over `qubits`."""
    mask = _qubit_mask(qubits, n_qubits)
    parity = _popcount(_indices(n_qubits) & mask) & 1
    return 1.0 - 2.0 * parity


def group_sums(groups, n_qubits):
    """For each basis state, the number of ones inside each group of qubits."""
    idx = _indices(n_qubits)
    return np.stack(
        [_popcount(idx & _qubit_mask(g, n_qubits)).astype(np.int16) for g in groups],
        axis=1,
    )


# ---------------------------------------------------------------------------
# HUBO -> Ising, and the diagonal cost
# ---------------------------------------------------------------------------

def hubo_to_ising(hubo):
    """Convert a HUBO in binary variables to Pauli-Z coefficients.

    Substituting x = (1 - Z)/2 into a monomial over a set S gives

        prod_{v in S} x_v = 2^{-|S|} sum_{T subset of S} (-1)^{|T|} prod_{v in T} Z_v

    so one k-local binary term becomes up to 2^k Pauli-Z terms of order 0..k. The
    empty tuple key holds the constant (identity) coefficient.
    """
    ising = {}
    for S, coeff in hubo.items():
        if coeff == 0.0:
            continue
        if not S:
            ising[()] = ising.get((), 0.0) + coeff
            continue
        scale = coeff / (2.0 ** len(S))
        for size in range(len(S) + 1):
            sign = -1.0 if size % 2 else 1.0
            for T in combinations(sorted(S), size):
                ising[T] = ising.get(T, 0.0) + sign * scale
    return {T: c for T, c in ising.items() if abs(c) > 1e-15}


def ising_diagonal(ising, n_qubits):
    """Diagonal of the cost Hamiltonian, built from its Pauli-Z decomposition."""
    diag = np.zeros(1 << n_qubits, dtype=float)
    for T, coeff in ising.items():
        if not T:
            diag += coeff
        else:
            diag += coeff * parity_sign(T, n_qubits)
    return diag


def hubo_diagonal(hubo, n_qubits):
    """Diagonal of the cost Hamiltonian, evaluated directly from the binary form.

    Independent of `ising_diagonal`, so the two agreeing is a real check on the
    x = (1 - Z)/2 substitution.
    """
    idx = _indices(n_qubits)
    diag = np.zeros(1 << n_qubits, dtype=float)
    for S, coeff in hubo.items():
        if not S:
            diag += coeff
            continue
        mask = _qubit_mask(S, n_qubits)
        diag[(idx & mask) == mask] += coeff
    return diag


# ---------------------------------------------------------------------------
# statevector gate application
# ---------------------------------------------------------------------------

def apply_gate(state, gate, qubits, n_qubits):
    """Apply a len(qubits)-qubit unitary to the statevector.

    Qubits that form a contiguous block take a fast path that reshapes instead of
    permuting axes, which matters because the one-hot groups are contiguous by
    construction and the mixer is the inner loop of the optimization.
    """
    qubits = tuple(qubits)
    k = len(qubits)
    if qubits == tuple(range(qubits[0], qubits[0] + k)):
        return apply_gate_contiguous(state, gate, qubits[0], k, n_qubits)

    perm = list(qubits) + [q for q in range(n_qubits) if q not in qubits]
    psi = np.transpose(state.reshape((2,) * n_qubits), perm).reshape(1 << k, -1)
    psi = gate @ psi
    psi = psi.reshape((2,) * n_qubits)
    return np.transpose(psi, np.argsort(perm)).reshape(-1)


def apply_gate_contiguous(state, gate, first_qubit, k, n_qubits):
    """Apply a k-qubit unitary acting on qubits first_qubit .. first_qubit+k-1."""
    left = 1 << first_qubit
    mid = 1 << k
    right = 1 << (n_qubits - first_qubit - k)
    # matmul broadcasts the (mid, mid) gate over the leading axis, giving
    # out[a, i, b] = sum_j gate[i, j] psi[a, j, b] with no temporary transpose.
    return np.matmul(gate, state.reshape(left, mid, right)).reshape(-1)


CNOT = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)


def rz_gate(theta):
    """Rz(theta) = diag(exp(-i theta/2), exp(+i theta/2))."""
    return np.array([[np.exp(-0.5j * theta), 0.0],
                     [0.0, np.exp(0.5j * theta)]], dtype=complex)


def rx_gate(theta):
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def apply_cnot(state, control, target, n_qubits):
    return apply_gate(state, CNOT, (control, target), n_qubits)


def apply_rz(state, qubit, theta, n_qubits):
    return apply_gate(state, rz_gate(theta), (qubit,), n_qubits)


# ---------------------------------------------------------------------------
# cost layer: the two equivalent routes
# ---------------------------------------------------------------------------

def cost_layer_diagonal(state, diag, gamma):
    """Fast route: the cost Hamiltonian is diagonal, so this is a phase multiply.

    Mathematically identical to `cost_layer_gates`, and used for the optimization
    loop because it costs one vector multiply instead of thousands of gates.
    """
    return state * np.exp(-1j * gamma * diag)


def cost_layer_gates(state, ising, gamma, n_qubits, progress=False):
    """Explicit route: one CNOT ladder + Rz + inverse ladder per Pauli-Z term.

    This is the circuit of Decision D, applied literally. For a term
    c * Z_{q1}...Z_{qk} it emits 2(k-1) CNOTs and one Rz(2 * gamma * c), and uses NO
    ancilla qubits. Slow on purpose: it is the demonstration, not the workhorse.
    """
    terms = [(T, c) for T, c in ising.items() if T]
    for n_done, (T, coeff) in enumerate(terms, 1):
        qs = list(T)
        for a in range(len(qs) - 1):
            state = apply_cnot(state, qs[a], qs[a + 1], n_qubits)
        state = apply_rz(state, qs[-1], 2.0 * gamma * coeff, n_qubits)
        for a in reversed(range(len(qs) - 1)):
            state = apply_cnot(state, qs[a], qs[a + 1], n_qubits)
        if progress and n_done % 50 == 0:
            print(f"    ... {n_done}/{len(terms)} Pauli terms applied")

    constant = ising.get((), 0.0)
    if constant:
        state = state * np.exp(-1j * gamma * constant)
    return state


def gate_count(ising):
    """CNOT and Rz counts for the explicit cost layer, plus the ancilla count."""
    cnots = sum(2 * (len(T) - 1) for T in ising if T)
    return {
        "pauli_terms": sum(1 for T in ising if T),
        "cnots": cnots,
        "rz": sum(1 for T in ising if T),
        "ancillas": 0,
        "max_locality": max((len(T) for T in ising if T), default=0),
    }


# ---------------------------------------------------------------------------
# mixers
# ---------------------------------------------------------------------------

def mixer_x(state, beta, n_qubits):
    """Standard transverse-field mixer: exp(-i beta sum_v X_v)."""
    gate = rx_gate(2.0 * beta)
    for q in range(n_qubits):
        state = apply_gate(state, gate, (q,), n_qubits)
    return state


@lru_cache(maxsize=8)
def _xy_generator_eigh(group_size):
    """Eigendecomposition of H_XY = sum_{a<b} (X_a X_b + Y_a Y_b)/2 on one group.

    (XX + YY)/2 moves a single excitation between two qubits and annihilates the
    all-zero and all-one states, so it preserves the Hamming weight of the group.
    The generator does not depend on beta, so it is diagonalized once and reused;
    exp(-i beta H) is then just a rephasing of the eigenvalues.
    """
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    dim = 1 << group_size
    H = np.zeros((dim, dim), dtype=complex)

    def embed(op, pos):
        out = np.array([[1.0 + 0j]])
        for q in range(group_size):
            out = np.kron(out, op if q == pos else np.eye(2))
        return out

    for a, b in combinations(range(group_size), 2):
        H += 0.5 * (embed(X, a) @ embed(X, b) + embed(Y, a) @ embed(Y, b))
    w, V = np.linalg.eigh(H)
    return w, V


def _xy_group_unitary(group_size, beta):
    """exp(-i beta H_XY) on one group of `group_size` qubits."""
    w, V = _xy_generator_eigh(group_size)
    return (V * np.exp(-1j * beta * w)) @ V.conj().T


def mixer_xy(state, beta, groups, n_qubits):
    """XY mixer applied inside each one-hot group.

    Preserves the Hamming weight of every group, hence the one-hot constraint, for
    any beta. It does NOT preserve the cardinality constraint: the groups are the
    ROWS of the x_{i,r} array while cardinality constrains the COLUMNS.
    """
    cache = {}
    for g in groups:
        k = len(g)
        if k not in cache:
            cache[k] = _xy_group_unitary(k, float(beta))
        state = apply_gate(state, cache[k], tuple(g), n_qubits)
    return state


# ---------------------------------------------------------------------------
# initial states
# ---------------------------------------------------------------------------

def initial_state_uniform(n_qubits):
    """|+>^n, the usual starting point for the X mixer."""
    dim = 1 << n_qubits
    return np.full(dim, 1.0 / np.sqrt(dim), dtype=complex)


def initial_state_onehot(groups, n_qubits):
    """Uniform superposition over all assignments with exactly one 1 per group.

    A product of W states, one per group. Combined with `mixer_xy`, the one-hot
    family is satisfied exactly throughout the whole circuit.
    """
    sums = group_sums(groups, n_qubits)
    mask = np.all(sums == 1, axis=1)
    state = np.zeros(1 << n_qubits, dtype=complex)
    state[mask] = 1.0 / np.sqrt(mask.sum())
    return state


# ---------------------------------------------------------------------------
# problem packaging
# ---------------------------------------------------------------------------

def build_problem(utilities, n_bits, n_rams, address_size, include_penalties=True,
                  penalty_onehot=None, penalty_cardinality=None):
    """Assemble everything the emulator needs for one instance.

    Uses the FAITHFUL k-local HUBO from src/qubo.py. Nothing is truncated here.
    """
    from qubo import build_hubo, var_index

    n_qubits = n_bits * n_rams
    hubo, hinfo = build_hubo(utilities, n_bits, n_rams, address_size,
                             include_penalties=include_penalties,
                             penalty_onehot=penalty_onehot,
                             penalty_cardinality=penalty_cardinality)
    ising = hubo_to_ising(hubo)
    diag = hubo_diagonal(hubo, n_qubits)

    onehot_groups = [
        tuple(var_index(i, r, n_rams) for r in range(n_rams)) for i in range(n_bits)
    ]
    ram_groups = [
        tuple(var_index(i, r, n_rams) for i in range(n_bits)) for r in range(n_rams)
    ]

    onehot_ok = np.all(group_sums(onehot_groups, n_qubits) == 1, axis=1)
    card_ok = np.all(group_sums(ram_groups, n_qubits) == address_size, axis=1)

    return {
        "n_bits": n_bits,
        "n_rams": n_rams,
        "address_size": address_size,
        "n_qubits": n_qubits,
        "hubo": hubo,
        "hubo_info": hinfo,
        "ising": ising,
        "diag": diag,
        "onehot_groups": onehot_groups,
        "ram_groups": ram_groups,
        "onehot_ok": onehot_ok,
        "cardinality_ok": card_ok,
        "feasible": onehot_ok & card_ok,
        "gates": gate_count(ising),
    }


# ---------------------------------------------------------------------------
# verification of Decision D
# ---------------------------------------------------------------------------

def verify_ladder_construction(problem, gamma=0.37, seed=0, atol=1e-9):
    """Check that the CNOT-ladder circuit reproduces the diagonal phases exactly.

    Applies both routes to the same random state and compares amplitudes. Agreement
    here is what licenses using the fast diagonal route during optimization, and it
    is a direct numerical confirmation of the mapping claimed in Decision D.
    """
    n_qubits = problem["n_qubits"]
    rng = np.random.default_rng(seed)
    state = rng.normal(size=1 << n_qubits) + 1j * rng.normal(size=1 << n_qubits)
    state /= np.linalg.norm(state)

    via_gates = cost_layer_gates(state.copy(), problem["ising"], gamma, n_qubits)
    via_diagonal = cost_layer_diagonal(state.copy(), problem["diag"], gamma)

    max_err = float(np.max(np.abs(via_gates - via_diagonal)))
    ising_vs_hubo = float(np.max(np.abs(
        ising_diagonal(problem["ising"], n_qubits) - problem["diag"]
    )))
    return {
        "max_amplitude_error": max_err,
        "diagonal_error_ising_vs_binary": ising_vs_hubo,
        "agree": max_err < atol and ising_vs_hubo < 1e-8,
        "gates": problem["gates"],
        "gamma": gamma,
    }


# ---------------------------------------------------------------------------
# verification of Decision E
# ---------------------------------------------------------------------------

def analyze_constraint_preservation(problem, betas=(0.0, 0.3, 0.7, 1.1, 1.6),
                                    gamma=0.25):
    """Measure which constraint families survive each mixer, and which do not.

    Both mixers start from the same one-hot superposition. A cost layer is applied
    FIRST, at angle `gamma`, before the mixer.

    NOTE: that cost layer is not decoration. The uniform one-hot superposition is an
    eigenstate of the XY generator (within each group it is the symmetric combination),
    so applying the XY mixer to it directly changes nothing but a global phase and
    would make the test look conclusive while testing nothing. The cost layer breaks
    that symmetry, so the state genuinely moves and the preservation claim is
    actually exercised.
    """
    n_qubits = problem["n_qubits"]
    groups = problem["onehot_groups"]

    def masses(state):
        probs = np.abs(state) ** 2
        return {
            "onehot_mass": float(probs[problem["onehot_ok"]].sum()),
            "cardinality_mass": float(probs[problem["cardinality_ok"]].sum()),
            "feasible_mass": float(probs[problem["feasible"]].sum()),
        }

    after_cost = cost_layer_diagonal(
        initial_state_onehot(groups, n_qubits), problem["diag"], gamma)
    probs_before = np.abs(after_cost) ** 2

    out = {}
    for name in ("xy", "x"):
        rows = []
        for beta in betas:
            if name == "xy":
                state = mixer_xy(after_cost.copy(), beta, groups, n_qubits)
            else:
                state = mixer_x(after_cost.copy(), beta, n_qubits)
            row = {"beta": float(beta)}
            row.update(masses(state))
            # How far the mixer actually moved the state, so a "preserved" reading
            # cannot be confused with "nothing happened".
            row["state_moved"] = float(
                np.abs(np.abs(state) ** 2 - probs_before).sum() / 2.0
            )
            rows.append(row)
        out[name] = rows
    out["gamma"] = gamma
    return out


# ---------------------------------------------------------------------------
# QAOA
# ---------------------------------------------------------------------------

def qaoa_state(params, problem, mixer="xy", p=1):
    """Prepare the QAOA state for the given angles.

    params = [gamma_1..gamma_p, beta_1..beta_p]. The cost layer uses the fast
    diagonal route, which `verify_ladder_construction` has shown to be identical to
    the explicit CNOT-ladder circuit.
    """
    n_qubits = problem["n_qubits"]
    gammas, betas = params[:p], params[p:]

    if mixer == "xy":
        state = initial_state_onehot(problem["onehot_groups"], n_qubits)
    elif mixer == "x":
        state = initial_state_uniform(n_qubits)
    else:
        raise ValueError(f"unknown mixer {mixer!r}")

    for layer in range(p):
        state = cost_layer_diagonal(state, problem["diag"], gammas[layer])
        if mixer == "xy":
            state = mixer_xy(state, betas[layer], problem["onehot_groups"], n_qubits)
        else:
            state = mixer_x(state, betas[layer], n_qubits)
    return state


def qaoa_energy(params, problem, mixer="xy", p=1):
    state = qaoa_state(params, problem, mixer=mixer, p=p)
    return float(np.abs(state) ** 2 @ problem["diag"])


def analyze_state(state, problem):
    """Report the quantities that matter for the presentation."""
    probs = np.abs(state) ** 2
    diag = problem["diag"]
    feasible = problem["feasible"]

    feasible_energies = np.where(feasible, diag, np.inf)
    best_energy = float(feasible_energies.min())
    optimum_mask = feasible & (diag <= best_energy + 1e-9)

    return {
        "expected_energy": float(probs @ diag),
        "feasible_mass": float(probs[feasible].sum()),
        "onehot_mass": float(probs[problem["onehot_ok"]].sum()),
        "cardinality_mass": float(probs[problem["cardinality_ok"]].sum()),
        "p_optimum": float(probs[optimum_mask].sum()),
        "best_feasible_energy": best_energy,
        "n_optima": int(optimum_mask.sum()),
        "n_feasible": int(feasible.sum()),
        # Baselines: what uniform sampling restricted to the feasible set would give.
        "p_optimum_uniform_feasible": float(optimum_mask.sum()) / float(feasible.sum()),
        "mean_energy_uniform_feasible": float(diag[feasible].mean()),
        # Conditional on landing in the feasible set, how much the objective actually
        # concentrated. Equal to the uniform baseline means the circuit sorted out the
        # constraints but did nothing for the objective.
        "p_optimum_given_feasible": float(
            probs[optimum_mask].sum() / max(probs[feasible].sum(), 1e-300)
        ),
    }


def run_qaoa(problem, p=1, mixer="xy", n_restarts=5, seed=0, maxiter=400):
    """Optimize the QAOA angles classically and report the resulting state.

    The outer optimizer is COBYLA from scipy. This is the standard hybrid setup: a
    classical optimizer driving a quantum circuit, here emulated exactly.
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_restarts):
        x0 = np.concatenate([
            rng.uniform(0.0, 2.0 * np.pi / max(abs(problem["diag"]).max(), 1.0), size=p),
            rng.uniform(0.0, np.pi, size=p),
        ])
        res = minimize(qaoa_energy, x0, args=(problem, mixer, p),
                       method="COBYLA", options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res

    state = qaoa_state(best.x, problem, mixer=mixer, p=p)
    out = analyze_state(state, problem)
    out.update({
        "p": p,
        "mixer": mixer,
        "params": best.x.tolist(),
        "n_function_evals": int(best.nfev),
        "optimizer": "COBYLA",
    })
    return out


# ---------------------------------------------------------------------------
# optional cross-check against qiskit
# ---------------------------------------------------------------------------

def qiskit_available():
    try:
        import qiskit  # noqa: F401
        return True
    except ImportError:
        return False


def cross_check_with_qiskit(problem, gamma=0.37, max_terms=40, seed=0):
    """Build the same cost-layer circuit in qiskit and compare statevectors.

    Returns None when qiskit is not installed. Only the first `max_terms` Pauli terms
    are used, to keep the qiskit circuit small; the same subset is applied by this
    module's simulator, so the comparison is like for like.

    Qiskit is little-endian (its qubit 0 is the least significant bit) while this
    module puts qubit 0 in the most significant position, so one side is reversed
    before comparing.
    """
    if not qiskit_available():
        return None
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    n_qubits = problem["n_qubits"]
    terms = [(T, c) for T, c in problem["ising"].items() if T][:max_terms]

    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))
    for T, coeff in terms:
        qs = [n_qubits - 1 - q for q in T]  # map to qiskit's ordering
        for a in range(len(qs) - 1):
            qc.cx(qs[a], qs[a + 1])
        qc.rz(2.0 * gamma * coeff, qs[-1])
        for a in reversed(range(len(qs) - 1)):
            qc.cx(qs[a], qs[a + 1])
    qiskit_vec = np.asarray(Statevector(qc).data)

    state = initial_state_uniform(n_qubits)
    state = cost_layer_gates(state, dict(terms), gamma, n_qubits)

    max_err = float(np.max(np.abs(qiskit_vec - state)))
    return {
        "max_amplitude_error": max_err,
        "agree": max_err < 1e-9,
        "n_terms_compared": len(terms),
        "n_qubits": n_qubits,
        "qiskit_version": __import__("qiskit").__version__,
    }


def run_qaoa_layerwise(problem, p_max=4, mixer="xy", seed=0, maxiter=300,
                       rhobeg=0.3, n_seed_restarts=6, n_perturbations=3, verbose=False):
    """Grow the circuit depth one layer at a time, warm-starting from the last depth.

    This is the standard INTERP-style schedule: the angles optimized at depth p are
    interpolated onto a p+1 grid and used as the starting point there. It is far more
    effective than independent random restarts at every depth, where the optimizer
    routinely lands in a poor local minimum and makes the depth trend non-monotonic.

    Returns one analysis dict per depth, in increasing order of p.
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    results = []
    previous = None

    for p in range(1, p_max + 1):
        if previous is None:
            starts = [
                np.concatenate([rng.uniform(0.0, 1.5, size=1),
                                rng.uniform(0.0, np.pi, size=1)])
                for _ in range(n_seed_restarts)
            ]
        else:
            grid_old = np.linspace(0.0, 1.0, p - 1)
            grid_new = np.linspace(0.0, 1.0, p)
            warm = np.concatenate([
                np.interp(grid_new, grid_old, previous[:p - 1]),
                np.interp(grid_new, grid_old, previous[p - 1:]),
            ])
            starts = [warm] + [warm + rng.normal(0.0, 0.1, size=2 * p)
                               for _ in range(n_perturbations)]

        best = None
        for x0 in starts:
            res = minimize(qaoa_energy, x0, args=(problem, mixer, p), method="COBYLA",
                           options={"maxiter": maxiter, "rhobeg": rhobeg})
            if best is None or res.fun < best.fun:
                best = res
        previous = best.x

        analysis = analyze_state(qaoa_state(best.x, problem, mixer=mixer, p=p), problem)
        analysis.update({
            "p": p,
            "mixer": mixer,
            "params": best.x.tolist(),
            "n_function_evals": int(best.nfev),
            "optimizer": "COBYLA (layerwise INTERP warm start)",
        })
        results.append(analysis)
        if verbose:
            print(f"  p={p}: E={analysis['expected_energy']:8.4f}  "
                  f"P(opt)={analysis['p_optimum']:.4f}  "
                  f"feasible={analysis['feasible_mass']:.4f}")
    return results


def sample_best_feasible(state, problem, n_shots=1024, seed=0):
    """Measure the QAOA state `n_shots` times and keep the best feasible outcome.

    This is how a variational algorithm is actually used on hardware: the circuit
    prepares a distribution, you sample it, and you keep the best sample you saw.
    Reporting the best of N shots (rather than the expected energy) is therefore the
    fair way to turn an emulated QAOA run into a concrete assignment.

    Returns None for the partition when no shot landed in the feasible set.
    """
    rng = np.random.default_rng(seed)
    probs = np.abs(state) ** 2
    probs = probs / probs.sum()
    shots = rng.choice(len(probs), size=n_shots, p=probs)

    feasible = problem["feasible"]
    hits = shots[feasible[shots]]
    out = {
        "n_shots": int(n_shots),
        "n_feasible_shots": int(hits.size),
        "feasible_rate": float(hits.size) / float(n_shots),
    }
    if hits.size == 0:
        out.update({"partition": None, "energy": None})
        return out

    diag = problem["diag"]
    best_index = int(hits[np.argmin(diag[hits])])
    n_bits = problem["n_bits"]
    n_rams = problem["n_rams"]
    bits = [(best_index >> (problem["n_qubits"] - 1 - v)) & 1
            for v in range(problem["n_qubits"])]

    from qubo import vector_to_partition
    out.update({
        "partition": vector_to_partition(np.array(bits), n_bits, n_rams),
        "energy": float(diag[best_index]),
        "basis_index": best_index,
    })
    return out


def circuit_spec(problem, p):
    """Gate counts for the whole QAOA circuit at depth p, for reporting.

    The mixer count assumes each one-hot group is applied as one R-qubit unitary;
    on real hardware that unitary would itself decompose further, which is noted
    rather than hidden.
    """
    g = problem["gates"]
    n_groups = len(problem["onehot_groups"])
    return {
        "n_qubits": problem["n_qubits"],
        "depth_p": p,
        "pauli_terms_per_cost_layer": g["pauli_terms"],
        "cnots_per_cost_layer": g["cnots"],
        "rz_per_cost_layer": g["rz"],
        "max_locality": g["max_locality"],
        "mixer_unitaries_per_layer": n_groups,
        "total_cnots": g["cnots"] * p,
        "total_rz": g["rz"] * p,
        "ancillas": 0,
    }
