"""Classical solvers for the WiSARD structural design problem.

Three routes, all classical:

    brute_force        exhaustive enumeration of the feasible set. Exact ground
                       truth, viable only for the tiny instances used here.
    local_search       first-improvement search restricted to the feasible set,
                       using swap moves that preserve both constraint families.
    simulated_annealing  simulated annealing on the PENALIZED 2-local QUBO, via
                       dwave-neal when installed and a numpy fallback otherwise.

Note the asymmetry, which is the point of the comparison rather than an oversight:
brute force and local search work in the feasible space and can score a candidate
with either objective, while the annealer works on the penalized 2-local QUBO and so
optimizes the TRUNCATION. `compare_solvers` reports every solution under the faithful
objective, which makes the cost of the truncation visible.

No quantum solver is used anywhere in this module.
"""

from __future__ import annotations

import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

# Allow `import qubo` whether this module is run as a script, imported from the repo
# root, or imported from a notebook.
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from qubo import (  # noqa: E402
    build_qubo_matrix,
    evaluate_qubo,
    feasibility_report,
    partition_energy_hubo,
    partition_energy_qubo,
    vector_to_partition,
)

try:  # optional, classical annealing sampler
    import neal  # type: ignore
    HAS_NEAL = True
except ImportError:  # pragma: no cover - depends on environment
    neal = None
    HAS_NEAL = False


# ---------------------------------------------------------------------------
# feasible set
# ---------------------------------------------------------------------------

def enumerate_partitions(n_bits, n_rams, address_size):
    """Yield every balanced partition of the bits, each exactly once.

    RAM nodes are labeled, but the objective is invariant under permuting them, so
    only unordered partitions are generated: the block containing the smallest
    remaining bit is fixed first. The count is n! / ((n_addr!)^R * R!).
    """
    if n_bits != n_rams * address_size:
        raise ValueError("n_bits must equal n_rams * address_size")

    def recurse(remaining):
        if not remaining:
            yield ()
            return
        head, rest = remaining[0], remaining[1:]
        for companions in combinations(rest, address_size - 1):
            block = (head,) + companions
            leftover = tuple(b for b in rest if b not in set(companions))
            for tail in recurse(leftover):
                yield (block,) + tail

    yield from recurse(tuple(range(n_bits)))


def count_partitions(n_bits, n_rams, address_size):
    """Size of the feasible set as enumerated by `enumerate_partitions`."""
    return math.factorial(n_bits) // (
        math.factorial(address_size) ** n_rams * math.factorial(n_rams)
    )


# ---------------------------------------------------------------------------
# (a) brute force: exact ground truth
# ---------------------------------------------------------------------------

def brute_force(utilities, n_bits, n_rams, address_size, W=None, objective="hubo",
                max_partitions=2_000_000):
    """Exhaustively minimize over the feasible set.

    objective : "hubo" for the faithful order-n objective, "qubo" for the 2-local
                truncation. Both are evaluated on the same feasible space, so the
                two ground truths can be compared directly.
    """
    total = count_partitions(n_bits, n_rams, address_size)
    if total > max_partitions:
        raise ValueError(
            f"{total} feasible partitions exceeds max_partitions={max_partitions}; "
            "brute force is intended for tiny instances only"
        )
    if objective == "qubo" and W is None:
        raise ValueError("objective='qubo' requires the pairwise weight matrix W")

    best_partition, best_energy = None, math.inf
    for partition in enumerate_partitions(n_bits, n_rams, address_size):
        energy = (
            partition_energy_hubo(partition, utilities)
            if objective == "hubo"
            else partition_energy_qubo(partition, W)
        )
        if energy < best_energy:
            best_partition, best_energy = partition, energy

    return {
        "method": f"brute_force[{objective}]",
        "partition": best_partition,
        "energy": best_energy,
        "feasible": True,
        "n_evaluated": total,
    }


# ---------------------------------------------------------------------------
# (b) feasible-space local search
# ---------------------------------------------------------------------------

def local_search(utilities, n_bits, n_rams, address_size, W=None, objective="hubo",
                 n_restarts=10, max_iter=500, seed=0):
    """First-improvement local search over balanced partitions.

    The move is a swap of one bit between two different RAM nodes. A swap keeps every
    RAM at exactly `address_size` bits and keeps every bit in exactly one RAM, so the
    search never leaves the feasible set and no penalty term is needed.
    """
    rng = np.random.default_rng(seed)

    def energy(partition):
        return (
            partition_energy_hubo(partition, utilities)
            if objective == "hubo"
            else partition_energy_qubo(partition, W)
        )

    def as_lists(partition):
        return [list(group) for group in partition]

    def as_tuple(groups):
        return tuple(tuple(sorted(int(i) for i in g)) for g in groups)

    best_partition, best_energy = None, math.inf
    total_evaluated = 0

    for _ in range(n_restarts):
        order = rng.permutation(n_bits)
        groups = [
            list(order[r * address_size:(r + 1) * address_size]) for r in range(n_rams)
        ]
        current = as_tuple(groups)
        current_energy = energy(current)
        total_evaluated += 1

        for _ in range(max_iter):
            improved = False
            for r1, r2 in combinations(range(n_rams), 2):
                for a in range(address_size):
                    for b in range(address_size):
                        trial = as_lists(current)
                        trial[r1][a], trial[r2][b] = trial[r2][b], trial[r1][a]
                        candidate = as_tuple(trial)
                        candidate_energy = energy(candidate)
                        total_evaluated += 1
                        if candidate_energy < current_energy - 1e-12:
                            current, current_energy = candidate, candidate_energy
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                break

        if current_energy < best_energy:
            best_partition, best_energy = current, current_energy

    return {
        "method": f"local_search[{objective}]",
        "partition": best_partition,
        "energy": best_energy,
        "feasible": True,
        "n_evaluated": total_evaluated,
    }


# ---------------------------------------------------------------------------
# (c) simulated annealing on the penalized QUBO
# ---------------------------------------------------------------------------

def _numpy_simulated_annealing(Q, offset, n_reads, num_sweeps, seed):
    """Metropolis single-flip SA on x^T Q x, used when dwave-neal is unavailable."""
    rng = np.random.default_rng(seed)
    n_vars = Q.shape[0]

    # Symmetric coupling matrix with a zero diagonal, so that the energy change of
    # flipping variable v is  sign * (Q[v,v] + Q_off[v] @ x).
    Q_off = Q + Q.T
    np.fill_diagonal(Q_off, 0.0)
    diag = np.diag(Q).copy()

    scale = float(np.max(np.abs(Q))) or 1.0
    t_hot, t_cold = scale, scale * 1e-3

    best_x, best_energy = None, math.inf
    for _ in range(n_reads):
        x = rng.integers(0, 2, size=n_vars).astype(np.int8)
        for sweep in range(num_sweeps):
            temperature = t_hot * (t_cold / t_hot) ** (sweep / max(num_sweeps - 1, 1))
            for v in rng.permutation(n_vars):
                sign = 1.0 - 2.0 * float(x[v])
                delta = sign * (diag[v] + float(Q_off[v] @ x))
                if delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
                    x[v] = 1 - x[v]
        energy = evaluate_qubo(Q, x, offset)
        if energy < best_energy:
            best_x, best_energy = x.copy(), energy
    return best_x, best_energy


def simulated_annealing(W, n_bits, n_rams, address_size, utilities=None,
                        penalty_onehot=None, penalty_cardinality=None,
                        n_reads=50, num_sweeps=200, seed=0, use_neal=True):
    """Anneal the penalized 2-local QUBO and decode the result.

    The returned solution is decoded to a partition only if it is feasible. When it
    is not, `partition` is None and the feasibility report says which family was
    violated; a repair is offered separately by `repair_to_feasible`.
    """
    Q, offset, qinfo = build_qubo_matrix(
        W, n_rams, address_size,
        penalty_onehot=penalty_onehot,
        penalty_cardinality=penalty_cardinality,
        include_penalties=True,
    )

    if use_neal and HAS_NEAL:
        qubo_dict = {}
        n_vars = Q.shape[0]
        for a in range(n_vars):
            for b in range(a, n_vars):
                if Q[a, b] != 0.0:
                    qubo_dict[(a, b)] = float(Q[a, b])
        sampler = neal.SimulatedAnnealingSampler()
        sampleset = sampler.sample_qubo(
            qubo_dict, num_reads=n_reads, num_sweeps=num_sweeps, seed=int(seed)
        )
        best = sampleset.first
        x = np.array([best.sample[v] for v in range(n_vars)], dtype=np.int8)
        energy = float(best.energy) + offset
        backend = "dwave-neal"
    else:
        x, energy = _numpy_simulated_annealing(Q, offset, n_reads, num_sweeps, seed)
        backend = "numpy-fallback"

    report = feasibility_report(x, n_bits, n_rams, address_size)
    partition = vector_to_partition(x, n_bits, n_rams) if report["feasible"] else None

    result = {
        "method": "simulated_annealing[qubo]",
        "backend": backend,
        "partition": partition,
        "vector": x,
        "qubo_energy": energy,
        "feasible": report["feasible"],
        "feasibility": report,
        "penalties": {
            "onehot": qinfo["penalty_onehot"],
            "cardinality": qinfo["penalty_cardinality"],
        },
    }
    if partition is not None and utilities is not None:
        result["energy"] = partition_energy_hubo(partition, utilities)
    return result


def repair_to_feasible(x, n_bits, n_rams, address_size, rng):
    """Project an infeasible vector onto a balanced partition.

    Each bit takes the RAM with the largest value in its row, ties broken at random;
    RAMs that end up over capacity give up their least confidently held bits to the
    under-filled ones. Deterministic given `rng`.

    NOTE: this is a repair heuristic, not part of the formulation. It exists so that
    an infeasible annealer output can still be scored, and it is reported separately
    from the raw feasibility rate.
    """
    x = np.asarray(x).reshape(n_bits, n_rams).astype(float)
    x = x + rng.random(x.shape) * 1e-6
    labels = np.argmax(x, axis=1)

    confidence = x[np.arange(n_bits), labels]
    for _ in range(n_bits * n_rams):
        counts = np.bincount(labels, minlength=n_rams)
        over = np.flatnonzero(counts > address_size)
        under = np.flatnonzero(counts < address_size)
        if over.size == 0:
            break
        src = over[0]
        dst = under[0]
        members = np.flatnonzero(labels == src)
        victim = members[np.argmin(confidence[members])]
        labels[victim] = dst
        confidence[victim] = x[victim, dst]

    return tuple(
        tuple(int(i) for i in np.flatnonzero(labels == r)) for r in range(n_rams)
    )


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def compare_solvers(W, utilities, n_bits, n_rams, address_size, seed=0,
                    n_restarts=10, n_reads=50, num_sweeps=200, include_brute_force=True):
    """Run all three solvers and report feasibility and the objective gap.

    Every solution is scored under the FAITHFUL objective so that the rows are
    comparable, and the gap is measured against exhaustive ground truth when it is
    available. A positive gap means the method is worse than optimal.
    """
    rng = np.random.default_rng(seed)
    rows = []

    ground_truth = None
    if include_brute_force:
        ground_truth = brute_force(utilities, n_bits, n_rams, address_size, W=W,
                                   objective="hubo")
        rows.append({
            "method": "brute force (faithful HUBO)",
            "feasible": True,
            "energy": ground_truth["energy"],
            "notes": f"exact over {ground_truth['n_evaluated']} partitions",
            "partition": ground_truth["partition"],
        })

    ls = local_search(utilities, n_bits, n_rams, address_size, W=W, objective="hubo",
                      n_restarts=n_restarts, seed=seed)
    rows.append({
        "method": "local search (faithful HUBO)",
        "feasible": True,
        "energy": ls["energy"],
        "notes": f"{n_restarts} restarts, swap moves, feasible by construction",
        "partition": ls["partition"],
    })

    sa = simulated_annealing(W, n_bits, n_rams, address_size, utilities=utilities,
                             n_reads=n_reads, num_sweeps=num_sweeps, seed=seed)
    if sa["feasible"]:
        sa_partition = sa["partition"]
        note = f"{sa['backend']}, penalized QUBO, feasible as sampled"
    else:
        sa_partition = repair_to_feasible(sa["vector"], n_bits, n_rams, address_size, rng)
        note = (
            f"{sa['backend']}, penalized QUBO, INFEASIBLE as sampled "
            f"({sa['feasibility']['onehot_violations']} one-hot, "
            f"{sa['feasibility']['cardinality_violations']} cardinality), repaired"
        )
    rows.append({
        "method": "simulated annealing (2-local QUBO)",
        "feasible": sa["feasible"],
        "energy": partition_energy_hubo(sa_partition, utilities),
        "notes": note,
        "partition": sa_partition,
    })

    # The optimum of the truncated objective, scored on the faithful one. This is the
    # cost of the 2-body truncation itself, isolated from any solver error.
    if include_brute_force:
        bf_qubo = brute_force(utilities, n_bits, n_rams, address_size, W=W,
                              objective="qubo")
        rows.append({
            "method": "brute force (2-local truncation)",
            "feasible": True,
            "energy": partition_energy_hubo(bf_qubo["partition"], utilities),
            "notes": "optimum of the truncated objective, scored on the faithful one",
            "partition": bf_qubo["partition"],
        })

    if ground_truth is not None:
        for row in rows:
            row["gap"] = row["energy"] - ground_truth["energy"]

    return rows


def format_comparison(rows, precision=4):
    """Render `compare_solvers` output as a plain text table."""
    headers = ["method", "feasible", "energy (faithful)", "gap", "notes"]
    body = []
    for row in rows:
        body.append([
            row["method"],
            "yes" if row["feasible"] else "no",
            f"{row['energy']:.{precision}f}",
            f"{row['gap']:.{precision}f}" if "gap" in row else "n/a",
            row["notes"],
        ])
    widths = [
        max(len(headers[c]), max((len(r[c]) for r in body), default=0))
        for c in range(len(headers))
    ]
    line = "  ".join(h.ljust(widths[c]) for c, h in enumerate(headers))
    out = [line, "-" * len(line)]
    for r in body:
        out.append("  ".join(r[c].ljust(widths[c]) for c in range(len(headers))))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# scalable local search, for the full tabular protocol
# ---------------------------------------------------------------------------

def local_search_scaled(oracle, n_bits, n_rams, address_size, n_restarts=3,
                        max_evals=3000, seed=0, verbose=False):
    """Feasible-space local search driven by a lazy UtilityOracle.

    Differs from `local_search` in two ways that matter at the tabular protocol
    scale (N=320 bits, R=16 RAMs, n=20):

    1. utilities are evaluated on demand instead of read from a precomputed table,
       because the table would have C(320, 20) entries;
    2. the swap neighbourhood is SAMPLED rather than scanned. A full scan is
       C(R,2) * n * n = 48000 candidate moves per improvement step here, so moves
       are drawn at random and accepted on first improvement, under a fixed budget
       of `max_evals` evaluated moves per restart.

    A swap still preserves both constraint families exactly, so no penalty is
    involved and every candidate is feasible by construction.
    """
    rng = np.random.default_rng(seed)
    best_groups, best_energy = None, math.inf

    for restart in range(n_restarts):
        order = rng.permutation(n_bits)
        groups = [sorted(int(i) for i in order[r * address_size:(r + 1) * address_size])
                  for r in range(n_rams)]
        # Per-RAM utilities, so a swap only needs the two RAMs it touched.
        utils = [oracle.utility(g) for g in groups]
        evals = 0
        accepted = 0

        while evals < max_evals:
            r1, r2 = rng.choice(n_rams, size=2, replace=False)
            a = int(rng.integers(address_size))
            b = int(rng.integers(address_size))

            g1 = sorted(groups[r1][:a] + groups[r1][a + 1:] + [groups[r2][b]])
            g2 = sorted(groups[r2][:b] + groups[r2][b + 1:] + [groups[r1][a]])
            u1, u2 = oracle.utility(g1), oracle.utility(g2)
            evals += 1

            if u1 + u2 > utils[r1] + utils[r2] + 1e-12:
                groups[r1], groups[r2] = g1, g2
                utils[r1], utils[r2] = u1, u2
                accepted += 1

        energy = -float(sum(utils))
        if energy < best_energy:
            best_groups, best_energy = [list(g) for g in groups], energy
        if verbose:
            print(f"    restart {restart + 1}/{n_restarts}: energy {energy:.4f} "
                  f"({accepted} swaps accepted of {evals} tried)")

    return {
        "method": "local_search_scaled[hubo]",
        "partition": tuple(tuple(g) for g in best_groups),
        "energy": best_energy,
        "feasible": True,
        "n_utility_evaluations": oracle.n_evaluations,
    }
