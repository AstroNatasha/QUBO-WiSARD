"""Best classical WiSARD vs the best GENUINELY QUANTUM QUBO-WiSARD we can build.

The comparison this script makes is deliberately unflattering to the quantum side,
because that is the honest one. Both models are trained and evaluated on the same
data, with the same encoder, the same split and the same response function. The only
difference is how many input bits the structural optimizer is allowed to touch, and
that difference is forced by the emulation.

    classical  320 bits, address_size 20, 16 RAMs, assignment optimized by local
               search on the faithful k-local objective. No quantum anything.

    quantum    the best 10 of those same 320 bits, address_size 5, 2 RAMs, so
               10 x 2 = 20 qubits. The assignment is chosen by a QAOA circuit,
               emulated exactly on a full 2**20 statevector, then measured.

Why 20 qubits and not more: the statevector doubles per qubit. 16 qubits costs
1 MB and 17 ms per optimizer evaluation, 20 qubits costs 17 MB and 0.3 s, and
24 qubits costs 268 MB and 7.7 s, which puts a full angle optimization at over an
hour. The full protocol would need 320 x 16 = 5120 qubits, i.e. 2**5120 amplitudes,
which is not a budget problem but a physical impossibility.

So the honest headline is not "quantum loses to classical". It is that the quantum
route is confined to about 3 percent of the input the classical route uses, and the
accuracy difference that follows is a statement about emulation limits, not about the
formulation.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _sub in ("src", "experiments"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import qaoa  # noqa: E402
from encoding import load_tabular_splits  # noqa: E402
from qubo import UtilityOracle, encode_labels, subset_utilities, subset_utility  # noqa: E402
from solve_classical import brute_force, local_search_scaled  # noqa: E402
from wisard import accuracy_of_mapping, random_partition  # noqa: E402

# Shared data protocol (identical for both models).
ENCODING = "gaussian"
T = 20
RESPONSE = "binary"
BLEACH = 1

# Classical side: the full protocol.
CLASSICAL_ADDRESS_SIZE = 20

# Quantum side: the largest instance a full angle optimization can afford.
QUANTUM_N_BITS = 10
QUANTUM_N_RAMS = 2
QUANTUM_ADDRESS_SIZE = 5
QAOA_P_MAX = 2
QAOA_SHOTS = 4096

SEEDS = [1, 2, 3, 4, 5]


def select_top_bits(B_train, y_train, n_bits, T=T, mode="diverse"):
    """Choose which n_bits of the encoded input the tiny quantum instance sees.

    mode="marginal"
        The n_bits with the highest marginal mutual information. This is a trap with
        a thermometer encoder: consecutive bits of one feature are nearly perfectly
        correlated, so the top bits pile into two or three features and the resulting
        instance cannot separate the classes at all. Kept so the failure is visible.

    mode="diverse"
        One bit per feature: for each feature take its single most informative
        thermometer level, then keep the n_bits best features. Coverage across
        features matters far more here than the marginal score of any single bit,
        because the RAM address is a joint object.

    NOTE: both are 1-body criteria and neither can see a bit that only matters
    jointly. Choosing the bit subset properly is itself a k-local problem and is out
    of scope; this only avoids the grossest failure mode.
    """
    classes, y_idx = encode_labels(y_train)
    n_total = B_train.shape[1]
    marginal = np.array([subset_utility(B_train, y_idx, (j,), len(classes))
                         for j in range(n_total)])

    if mode == "marginal":
        return np.sort(np.argsort(-marginal, kind="stable")[:n_bits])

    if mode != "diverse":
        raise ValueError(f"unknown mode {mode!r}")

    n_features = n_total // T
    best_bit, best_score = [], []
    for f in range(n_features):
        block = marginal[f * T:(f + 1) * T]
        j = int(np.argmax(block))
        best_bit.append(f * T + j)
        best_score.append(block[j])
    order = np.argsort(-np.asarray(best_score), kind="stable")[:n_bits]
    return np.sort(np.asarray(best_bit)[order])


def run_classical(data, seeds=SEEDS, verbose=True):
    """Full-protocol WiSARD with a locally optimized bit-to-RAM assignment."""
    B_tr, y_tr = data["B_train"], data["y_train"]
    B_te, y_te = data["B_test"], data["y_test"]
    n_bits = B_tr.shape[1]
    n_rams = n_bits // CLASSICAL_ADDRESS_SIZE
    oracle = UtilityOracle(B_tr, y_tr, CLASSICAL_ADDRESS_SIZE)

    rand, opt = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        p_rand = random_partition(n_bits, n_rams, CLASSICAL_ADDRESS_SIZE, rng)
        rand.append(accuracy_of_mapping(p_rand, CLASSICAL_ADDRESS_SIZE, B_tr, y_tr,
                                        B_te, y_te, mode=RESPONSE, bleaching=BLEACH,
                                        backend="sparse"))
        ls = local_search_scaled(oracle, n_bits, n_rams, CLASSICAL_ADDRESS_SIZE,
                                 n_restarts=2, max_evals=1500, seed=seed)
        opt.append(accuracy_of_mapping(ls["partition"], CLASSICAL_ADDRESS_SIZE, B_tr,
                                       y_tr, B_te, y_te, mode=RESPONSE,
                                       bleaching=BLEACH, backend="sparse"))
        if verbose:
            print(f"    seed {seed}: random={rand[-1]:.4f}  optimized={opt[-1]:.4f}")

    return {
        "model": "classical WiSARD, full protocol",
        "n_bits": n_bits, "n_rams": n_rams, "address_size": CLASSICAL_ADDRESS_SIZE,
        "n_variables": n_bits * n_rams, "n_qubits": None,
        "random_mean": float(np.mean(rand)), "random_std": float(np.std(rand, ddof=1)),
        "optimized_mean": float(np.mean(opt)), "optimized_std": float(np.std(opt, ddof=1)),
    }


def run_quantum(data, seeds=SEEDS, p_max=QAOA_P_MAX, selection="diverse", verbose=True):
    """QAOA-chosen bit-to-RAM assignment on the largest emulable instance."""
    B_tr_full, y_tr = data["B_train"], data["y_train"]
    B_te_full, y_te = data["B_test"], data["y_test"]

    chosen = select_top_bits(B_tr_full, y_tr, QUANTUM_N_BITS, T=T, mode=selection)
    B_tr, B_te = B_tr_full[:, chosen], B_te_full[:, chosen]

    utilities = subset_utilities(B_tr, y_tr, QUANTUM_ADDRESS_SIZE)
    problem = qaoa.build_problem(utilities, QUANTUM_N_BITS, QUANTUM_N_RAMS,
                                 QUANTUM_ADDRESS_SIZE,
                                 penalty_onehot=0.0, penalty_cardinality=4.0)
    spec = qaoa.circuit_spec(problem, p_max)
    if verbose:
        feats = sorted({int(b) // T for b in chosen})
        print(f"    selection={selection}: bits {[int(b) for b in chosen]}")
        print(f"    covering {len(feats)} distinct features: {feats}")
        print(f"    qubits {spec['n_qubits']}, statevector {1 << spec['n_qubits']}, "
              f"{spec['pauli_terms_per_cost_layer']} Pauli terms, "
              f"locality {spec['max_locality']}")
        print(f"    circuit at p={p_max}: {spec['total_cnots']} CNOTs, "
              f"{spec['total_rz']} Rz, {spec['ancillas']} ancillas")

    t0 = time.time()
    rows = qaoa.run_qaoa_layerwise(problem, p_max=p_max, mixer="xy", seed=1,
                                   maxiter=60, n_seed_restarts=3, n_perturbations=1)
    qaoa_time = time.time() - t0
    final = rows[-1]
    state = qaoa.qaoa_state(np.array(final["params"]), problem, mixer="xy", p=p_max)

    accs, energies, feas = [], [], []
    for seed in seeds:
        shot = qaoa.sample_best_feasible(state, problem, n_shots=QAOA_SHOTS, seed=seed)
        feas.append(shot["feasible_rate"])
        if shot["partition"] is None:
            continue
        accs.append(accuracy_of_mapping(shot["partition"], QUANTUM_ADDRESS_SIZE,
                                        B_tr, y_tr, B_te, y_te,
                                        mode=RESPONSE, bleaching=BLEACH))
        energies.append(shot["energy"])
        if verbose:
            print(f"    seed {seed}: best-of-{QAOA_SHOTS} shots -> acc={accs[-1]:.4f}")

    # Exact ground truth on the same tiny instance, so we can tell whether QAOA is
    # limited by the circuit or by the instance being small.
    bf = brute_force(utilities, QUANTUM_N_BITS, QUANTUM_N_RAMS, QUANTUM_ADDRESS_SIZE)
    bf_acc = accuracy_of_mapping(bf["partition"], QUANTUM_ADDRESS_SIZE, B_tr, y_tr,
                                 B_te, y_te, mode=RESPONSE, bleaching=BLEACH)

    rng = np.random.default_rng(0)
    rand_acc = float(np.mean([
        accuracy_of_mapping(random_partition(QUANTUM_N_BITS, QUANTUM_N_RAMS,
                                             QUANTUM_ADDRESS_SIZE, rng),
                            QUANTUM_ADDRESS_SIZE, B_tr, y_tr, B_te, y_te,
                            mode=RESPONSE, bleaching=BLEACH)
        for _ in range(10)]))

    return {
        "model": "QAOA QUBO-WiSARD, emulated",
        "n_bits": QUANTUM_N_BITS, "n_rams": QUANTUM_N_RAMS,
        "address_size": QUANTUM_ADDRESS_SIZE,
        "n_variables": QUANTUM_N_BITS * QUANTUM_N_RAMS,
        "n_qubits": spec["n_qubits"], "circuit": spec,
        "selected_bits": chosen.tolist(),
        "qaoa_rows": rows, "qaoa_time_s": qaoa_time,
        "random_mean": rand_acc,
        "optimized_mean": float(np.mean(accs)) if accs else float("nan"),
        "optimized_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "brute_force_acc": bf_acc,
        "feasible_shot_rate": float(np.mean(feas)),
        "n_feasible_states": int(problem["feasible"].sum()),
    }


def compare(dataset="LetterRecognition", verbose=True):
    data = load_tabular_splits(dataset, T=T, method=ENCODING)
    print("=" * 78)
    print(f"{dataset}: best classical WiSARD vs best emulable quantum QUBO-WiSARD")
    print(f"shared protocol: {ENCODING} thermometer T={T}, response={RESPONSE}, "
          f"bleach={BLEACH}")
    print(f"{data['n_features']} features -> {data['B_train'].shape[1]} bits, "
          f"{data['n_classes']} classes, train {len(data['y_train'])} / "
          f"test {len(data['y_test'])}")
    print("=" * 78)

    print("\n[classical] full protocol")
    cls = run_classical(data, verbose=verbose)
    print("\n[quantum] QAOA on the largest emulable instance")
    qtm = run_quantum(data, verbose=verbose)

    print("\n" + "-" * 78)
    print(f"{'model':<34}{'bits':>6}{'n':>4}{'R':>4}{'qubits':>8}{'accuracy':>12}")
    print("-" * 78)
    print(f"{'classical, random assignment':<34}{cls['n_bits']:>6}"
          f"{cls['address_size']:>4}{cls['n_rams']:>4}{'-':>8}"
          f"{cls['random_mean']:>12.4f}")
    print(f"{'classical, optimized assignment':<34}{cls['n_bits']:>6}"
          f"{cls['address_size']:>4}{cls['n_rams']:>4}{'-':>8}"
          f"{cls['optimized_mean']:>12.4f}")
    print(f"{'quantum, random assignment':<34}{qtm['n_bits']:>6}"
          f"{qtm['address_size']:>4}{qtm['n_rams']:>4}{qtm['n_qubits']:>8}"
          f"{qtm['random_mean']:>12.4f}")
    print(f"{'quantum, QAOA assignment':<34}{qtm['n_bits']:>6}"
          f"{qtm['address_size']:>4}{qtm['n_rams']:>4}{qtm['n_qubits']:>8}"
          f"{qtm['optimized_mean']:>12.4f}")
    print(f"{'quantum, brute force (same inst.)':<34}{qtm['n_bits']:>6}"
          f"{qtm['address_size']:>4}{qtm['n_rams']:>4}{'-':>8}"
          f"{qtm['brute_force_acc']:>12.4f}")
    print("-" * 78)
    gap = cls["optimized_mean"] - qtm["optimized_mean"]
    print(f"\ngap, best classical minus best quantum: {gap:+.4f}")
    print(f"input bits available to each: {cls['n_bits']} vs {qtm['n_bits']} "
          f"({qtm['n_bits'] / cls['n_bits']:.1%})")
    print(f"qubits needed for the classical geometry: "
          f"{cls['n_variables']} (statevector 2**{cls['n_variables']})")
    print(f"QAOA reached the same assignment as brute force on its instance: "
          f"{abs(qtm['optimized_mean'] - qtm['brute_force_acc']) < 1e-9}")
    return {"dataset": dataset, "classical": cls, "quantum": qtm}


if __name__ == "__main__":
    compare("LetterRecognition")


def objective_accuracy_correlation(dataset, geometries=((10, 2, 5), (12, 2, 6),
                                                        (12, 3, 4), (12, 4, 3))):
    """Does the structural objective actually predict accuracy at quantum-reachable sizes?

    Enumerates every feasible partition, measures the real WiSARD accuracy of each, and
    correlates it with the objective. This is the diagnostic that decides whether a
    perfect quantum optimizer would even be useful at these sizes.
    """
    from scipy.stats import spearmanr

    from solve_classical import enumerate_partitions
    from qubo import partition_energy_hubo

    data = load_tabular_splits(dataset, T=T, method=ENCODING)
    rows = []
    for n_bits, n_rams, addr in geometries:
        chosen = select_top_bits(data["B_train"], data["y_train"], n_bits, T=T)
        B_tr, B_te = data["B_train"][:, chosen], data["B_test"][:, chosen]
        utilities = subset_utilities(B_tr, data["y_train"], addr)

        parts = list(enumerate_partitions(n_bits, n_rams, addr))
        energies = np.array([partition_energy_hubo(p, utilities) for p in parts])
        accs = np.array([accuracy_of_mapping(p, addr, B_tr, data["y_train"], B_te,
                                             data["y_test"], mode=RESPONSE,
                                             bleaching=BLEACH) for p in parts])
        rows.append({
            "dataset": dataset, "n_bits": n_bits, "n_rams": n_rams,
            "address_size": addr, "n_qubits": n_bits * n_rams,
            "n_partitions": len(parts),
            "spearman": float(spearmanr(-energies, accs).statistic),
            "acc_at_objective_optimum": float(accs[np.argmin(energies)]),
            "best_achievable_acc": float(accs.max()),
            "mean_acc": float(accs.mean()),
        })
    return rows
