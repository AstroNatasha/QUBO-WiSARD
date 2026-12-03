"""Binary optimization models for the WiSARD structural design problem.

This module builds the two objectives described in docs/formulation.tex:

    build_qubo_matrix : the 2-local QUBO, an explicit QUADRATIC TRUNCATION of the
                        true objective, returned as a numpy Q matrix.

    build_hubo        : the k-local HUBO, the FAITHFUL objective, returned as a
                        dict mapping tuples of variable indices to coefficients.
                        Its locality k equals the RAM address size n, because the
                        utility of a RAM node is a joint property of all n bits it
                        addresses.

Both use the same variable set: x_{i,r} = 1 if bit i is assigned to RAM r, flattened
to a single index by `var_index`. Both accept the one-hot and cardinality penalties.

Energies use the convention "lower is better": the objective enters negated, so a
higher structural utility gives a lower energy.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

# ---------------------------------------------------------------------------
# variable indexing
# ---------------------------------------------------------------------------

def var_index(i, r, n_rams):
    """Flat index of the variable x_{i,r}."""
    return i * n_rams + r


def var_pair(v, n_rams):
    """Inverse of `var_index`: flat index -> (bit, ram)."""
    return divmod(v, n_rams)


def num_variables(n_bits, n_rams):
    return n_bits * n_rams


def partition_to_vector(partition, n_bits, n_rams):
    """Encode a partition as a binary vector over the x_{i,r} variables."""
    x = np.zeros(num_variables(n_bits, n_rams), dtype=np.int8)
    for r, group in enumerate(partition):
        for i in group:
            x[var_index(i, r, n_rams)] = 1
    return x


def vector_to_partition(x, n_bits, n_rams):
    """Decode a binary vector into a partition.

    Only defined for feasible vectors. Use `feasibility_report` first if the vector
    comes from a solver that may violate the constraints.
    """
    x = np.asarray(x).reshape(n_bits, n_rams)
    if not np.all(x.sum(axis=1) == 1):
        raise ValueError("vector violates the one-hot constraint; cannot decode")
    labels = np.argmax(x, axis=1)
    return tuple(
        tuple(int(i) for i in np.flatnonzero(labels == r)) for r in range(n_rams)
    )


def feasibility_report(x, n_bits, n_rams, address_size):
    """Describe how far a binary vector is from the feasible set."""
    x = np.asarray(x).reshape(n_bits, n_rams)
    row_sums = x.sum(axis=1)
    col_sums = x.sum(axis=0)
    onehot_violations = int(np.sum(row_sums != 1))
    card_violations = int(np.sum(col_sums != address_size))
    return {
        "feasible": onehot_violations == 0 and card_violations == 0,
        "onehot_violations": onehot_violations,
        "cardinality_violations": card_violations,
        "row_sums": row_sums.tolist(),
        "col_sums": col_sums.tolist(),
    }


# ---------------------------------------------------------------------------
# utilities estimated from data
# ---------------------------------------------------------------------------

# Above this many joint-table cells, observed addresses are compacted before the
# histogram. Chosen so small subsets keep the direct path and large ones do not
# allocate hundreds of megabytes per evaluation.
_COMPACT_THRESHOLD = 1 << 18


def _addresses_for_subset(X_bits, subset):
    """Integer address formed by `subset` of bits, for every sample."""
    weights = (1 << np.arange(len(subset), dtype=np.int64))
    return np.asarray(X_bits, dtype=np.int64)[:, list(subset)] @ weights


def subset_utility(X_bits, y_idx, subset, n_classes):
    """Plug-in mutual information I(address(subset); class), in bits.

    NOTE: the plug-in estimator is biased upward, and the bias grows with the number
    of distinct addresses, hence with len(subset). This project only ever compares
    subsets of EQUAL size, where the bias is comparable across candidates, so the
    ranking is meaningful even though the absolute values are not unbiased. This is
    stated in the "Scope and limitations" section of docs/formulation.tex.
    """
    addr = _addresses_for_subset(X_bits, subset)
    n_addr = 1 << len(subset)
    n_samples = addr.shape[0]

    # Mutual information is invariant to relabelling addresses, so when the address
    # space is far larger than the sample count the observed addresses are compacted
    # to consecutive indices first. This is exact, not an approximation, and it is
    # what makes address_size = 20 tractable: the dense joint table would otherwise
    # need 2**20 * n_classes entries per evaluation.
    if n_addr * n_classes > _COMPACT_THRESHOLD:
        _, addr = np.unique(addr, return_inverse=True)
        n_addr = int(addr.max()) + 1 if addr.size else 1

    joint = np.bincount(addr * n_classes + y_idx, minlength=n_addr * n_classes)
    joint = joint.reshape(n_addr, n_classes).astype(float) / n_samples

    p_addr = joint.sum(axis=1, keepdims=True)
    p_class = joint.sum(axis=0, keepdims=True)
    denom = p_addr * p_class

    nz = joint > 0
    return float(np.sum(joint[nz] * np.log2(joint[nz] / denom[nz])))


def encode_labels(y):
    """Map arbitrary class labels to contiguous integer indices."""
    classes, y_idx = np.unique(np.asarray(y), return_inverse=True)
    return classes, y_idx.astype(np.int64)


def pairwise_weights(X_bits, y):
    """Symmetric matrix w_{i,i'} = U({i, i'}) of pairwise co-location utilities."""
    X_bits = np.asarray(X_bits, dtype=np.int64)
    classes, y_idx = encode_labels(y)
    n_bits = X_bits.shape[1]
    W = np.zeros((n_bits, n_bits), dtype=float)
    for i, j in combinations(range(n_bits), 2):
        value = subset_utility(X_bits, y_idx, (i, j), len(classes))
        W[i, j] = W[j, i] = value
    return W


def subset_utilities(X_bits, y, address_size):
    """Utility U(S) for every bit subset S of size `address_size`.

    Returns a dict {sorted tuple of bit indices: utility}. The number of subsets is
    C(n_bits, address_size), which is why this project keeps instances tiny.
    """
    X_bits = np.asarray(X_bits, dtype=np.int64)
    classes, y_idx = encode_labels(y)
    n_bits = X_bits.shape[1]
    return {
        S: subset_utility(X_bits, y_idx, S, len(classes))
        for S in combinations(range(n_bits), address_size)
    }


# ---------------------------------------------------------------------------
# 2-local QUBO (quadratic truncation)
# ---------------------------------------------------------------------------

def build_qubo_matrix(W, n_rams, address_size, penalty_onehot=None,
                      penalty_cardinality=None, include_penalties=True):
    """Build the penalized 2-local QUBO as an upper-triangular numpy matrix.

    The model is

        H(x) = - sum_{i<i'} w_{i,i'} sum_r x_{i,r} x_{i',r}
               + A sum_i ( sum_r x_{i,r} - 1 )^2
               + B sum_r ( sum_i x_{i,r} - n )^2

    expanded with x^2 = x so that linear terms sit on the diagonal.

    Returns
    -------
    Q : (n_bits*n_rams, n_bits*n_rams) upper-triangular array with H(x) = x^T Q x + offset
    offset : float, the constant produced by expanding the penalty squares
    info : dict with the penalty coefficients actually used

    This objective is a TRUNCATION. It scores a RAM node by the pairwise utilities of
    the bits inside it and is blind to every genuinely m-body effect with 3 <= m <= n.
    Use `build_hubo` for the faithful objective.
    """
    W = np.asarray(W, dtype=float)
    n_bits = W.shape[0]
    n_vars = num_variables(n_bits, n_rams)

    if penalty_onehot is None or penalty_cardinality is None:
        # A penalty must outweigh any objective gain from breaking a constraint. The
        # largest gain from co-locating one extra pair is max|w|, and a single bit
        # participates in at most n_bits-1 pairs, so this bound is conservative.
        scale = float(np.max(np.abs(W))) if W.size else 1.0
        default = max(1.0, scale * n_bits)
        penalty_onehot = default if penalty_onehot is None else penalty_onehot
        penalty_cardinality = default if penalty_cardinality is None else penalty_cardinality

    Q = np.zeros((n_vars, n_vars), dtype=float)
    offset = 0.0

    # Objective: -w_{i,i'} whenever bits i and i' share RAM r.
    for i, j in combinations(range(n_bits), 2):
        if W[i, j] == 0.0:
            continue
        for r in range(n_rams):
            a = var_index(i, r, n_rams)
            b = var_index(j, r, n_rams)
            lo, hi = (a, b) if a < b else (b, a)
            Q[lo, hi] += -W[i, j]

    if include_penalties:
        A = float(penalty_onehot)
        B = float(penalty_cardinality)

        # A * sum_i ( sum_r x_{i,r} - 1 )^2
        for i in range(n_bits):
            for r in range(n_rams):
                Q[var_index(i, r, n_rams), var_index(i, r, n_rams)] += A * (1.0 - 2.0)
            for r1, r2 in combinations(range(n_rams), 2):
                a = var_index(i, r1, n_rams)
                b = var_index(i, r2, n_rams)
                lo, hi = (a, b) if a < b else (b, a)
                Q[lo, hi] += 2.0 * A
        offset += A * n_bits

        # B * sum_r ( sum_i x_{i,r} - n )^2
        for r in range(n_rams):
            for i in range(n_bits):
                v = var_index(i, r, n_rams)
                Q[v, v] += B * (1.0 - 2.0 * address_size)
            for i, j in combinations(range(n_bits), 2):
                a = var_index(i, r, n_rams)
                b = var_index(j, r, n_rams)
                lo, hi = (a, b) if a < b else (b, a)
                Q[lo, hi] += 2.0 * B
        offset += B * n_rams * (address_size ** 2)

    info = {
        "penalty_onehot": float(penalty_onehot),
        "penalty_cardinality": float(penalty_cardinality),
        "n_variables": n_vars,
        "include_penalties": bool(include_penalties),
        "model": "2-local QUBO (quadratic truncation of the faithful objective)",
    }
    return Q, offset, info


def evaluate_qubo(Q, x, offset=0.0):
    """Energy x^T Q x + offset."""
    x = np.asarray(x, dtype=float)
    return float(x @ Q @ x + offset)


# ---------------------------------------------------------------------------
# k-local HUBO (faithful objective)
# ---------------------------------------------------------------------------

def build_hubo(utilities, n_bits, n_rams, address_size, penalty_onehot=None,
               penalty_cardinality=None, include_penalties=True):
    """Build the k-local HUBO, the faithful objective, as a coefficient dict.

    Parameters
    ----------
    utilities : dict {tuple of bit indices of size `address_size`: U(S)}
        As produced by `subset_utilities`.

    Returns
    -------
    hubo : dict {tuple of sorted variable indices: coefficient}
        Keys of length `address_size` are the objective terms; keys of length 1 and 2
        come from the penalties. The empty tuple, if present, holds the constant.
    info : dict

    The objective part is

        - sum_r sum_{|S|=n} U(S) prod_{i in S} x_{i,r}

    whose locality k equals the address size n. On the feasible set exactly one
    monomial per RAM evaluates to one, so the energy is minus the total structural
    utility. This is the true objective, not an approximation of it.
    """
    hubo = {}

    def add(key, value):
        key = tuple(sorted(key))
        hubo[key] = hubo.get(key, 0.0) + value

    if penalty_onehot is None or penalty_cardinality is None:
        scale = max((abs(u) for u in utilities.values()), default=1.0)
        default = max(1.0, scale * n_bits)
        penalty_onehot = default if penalty_onehot is None else penalty_onehot
        penalty_cardinality = default if penalty_cardinality is None else penalty_cardinality

    for S, u in utilities.items():
        if len(S) != address_size:
            raise ValueError(
                f"subset {S} has size {len(S)}, expected address size {address_size}"
            )
        if u == 0.0:
            continue
        for r in range(n_rams):
            add(tuple(var_index(i, r, n_rams) for i in S), -float(u))

    if include_penalties:
        A = float(penalty_onehot)
        B = float(penalty_cardinality)

        # The penalties are quadratic, so they only add terms of order 1 and 2 and
        # leave the order-n objective terms untouched.
        for i in range(n_bits):
            for r in range(n_rams):
                add((var_index(i, r, n_rams),), A * (1.0 - 2.0))
            for r1, r2 in combinations(range(n_rams), 2):
                add((var_index(i, r1, n_rams), var_index(i, r2, n_rams)), 2.0 * A)
        add((), A * n_bits)

        for r in range(n_rams):
            for i in range(n_bits):
                add((var_index(i, r, n_rams),), B * (1.0 - 2.0 * address_size))
            for i, j in combinations(range(n_bits), 2):
                add((var_index(i, r, n_rams), var_index(j, r, n_rams)), 2.0 * B)
        add((), B * n_rams * (address_size ** 2))

    orders = [len(k) for k in hubo if k]
    info = {
        "n_variables": num_variables(n_bits, n_rams),
        "n_terms": len(hubo),
        "max_locality": max(orders) if orders else 0,
        "n_objective_terms": sum(1 for k in hubo if len(k) == address_size),
        "penalty_onehot": float(penalty_onehot),
        "penalty_cardinality": float(penalty_cardinality),
        "model": "k-local HUBO (faithful objective, k = address size)",
    }
    return hubo, info


def evaluate_hubo(hubo, x):
    """Energy of a binary vector under a HUBO coefficient dict."""
    x = np.asarray(x)
    total = 0.0
    for key, coeff in hubo.items():
        if not key:
            total += coeff
        elif all(x[v] for v in key):
            total += coeff
    return float(total)


def partition_energy_hubo(partition, utilities):
    """Faithful energy of a feasible partition: -sum_r U(S_r).

    Equivalent to `evaluate_hubo` on the encoded vector without penalties, but it
    avoids scanning every monomial and is what the feasible-space solvers use.
    """
    return -float(sum(utilities[tuple(sorted(group))] for group in partition))


def partition_energy_qubo(partition, W):
    """Truncated (2-local) energy of a feasible partition: -sum_r sum_{i<i' in S_r} w."""
    W = np.asarray(W, dtype=float)
    total = 0.0
    for group in partition:
        for i, j in combinations(sorted(group), 2):
            total += W[i, j]
    return -float(total)


def hubo_term_report(hubo, address_size, n_rams, limit=5):
    """Human readable description of a few k-local objective terms, for display."""
    rows = []
    for key, coeff in hubo.items():
        if len(key) != address_size:
            continue
        bits = [var_pair(v, n_rams) for v in key]
        rams = {r for _, r in bits}
        if len(rams) != 1:
            continue
        rows.append({
            "variables": key,
            "bits": tuple(i for i, _ in bits),
            "ram": bits[0][1],
            "locality": len(key),
            "coefficient": coeff,
        })
    rows.sort(key=lambda d: d["coefficient"])
    return rows[:limit]


# ---------------------------------------------------------------------------
# lazy utility evaluation, for scales where the HUBO cannot be written down
# ---------------------------------------------------------------------------

class UtilityOracle:
    """Evaluates U(S) on demand, with memoization.

    `subset_utilities` enumerates every subset of size n, which costs C(N, n)
    entries: fine for N=8, n=4 (70 subsets), impossible for the tabular protocol
    with N=320, n=20 (about 5e29 subsets).

    The distinction that makes the faithful objective usable anyway: writing the
    HUBO down as an explicit dict needs every subset, but *evaluating* it on a
    given assignment needs only the R subsets that assignment actually uses. A
    local search visiting a few thousand candidates therefore needs a few thousand
    utility evaluations, not C(N, n) of them.

    So the k-local objective is EVALUABLE at full scale even where it is not
    WRITABLE at full scale. Only the quantum encoding, which must materialize every
    term as a circuit gate, is restricted to tiny instances.
    """

    def __init__(self, X_bits, y, address_size):
        self.X_bits = np.asarray(X_bits, dtype=np.int64)
        classes, self.y_idx = encode_labels(y)
        self.n_classes = len(classes)
        self.address_size = int(address_size)
        self.n_bits = self.X_bits.shape[1]
        self._cache = {}
        self.n_evaluations = 0

    def utility(self, subset):
        """U(S), computed once per distinct subset and cached thereafter."""
        key = tuple(sorted(int(i) for i in subset))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        value = subset_utility(self.X_bits, self.y_idx, key, self.n_classes)
        self._cache[key] = value
        self.n_evaluations += 1
        return value

    __call__ = utility

    def partition_energy(self, partition):
        """Faithful energy -sum_r U(S_r), same convention as partition_energy_hubo."""
        return -float(sum(self.utility(group) for group in partition))

    @property
    def cache_size(self):
        return len(self._cache)
