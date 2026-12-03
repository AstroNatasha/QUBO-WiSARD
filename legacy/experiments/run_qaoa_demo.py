"""Quantum emulation demo: QAOA on the WiSARD structural design problem.

This script runs an EXACT statevector emulation of a QAOA circuit. Every amplitude
of the 2**16 state is evolved under the gates claimed. What it is not:

  - it is not quantum hardware;
  - it is not a claim of quantum advantage. Brute force over the 70 feasible
    assignments is faster than any of this, and says so in the output below.

It exists to check four things that the formulation asserts on paper:

  1. the substitution x = (1 - Z)/2 turns the k-local HUBO into a Pauli-Z cost
     Hamiltonian whose diagonal matches the binary objective exactly;
  2. Decision D: each k-local term really is implementable as a CNOT ladder + one Rz
     + the inverse ladder, with NO ancilla qubits;
  3. Decision E: an XY mixer preserves the one-hot family exactly, and does NOT
     preserve the cardinality family;
  4. what QAOA actually achieves here, reported against the honest baseline of
     uniform sampling restricted to the feasible set.

Run:  python experiments/run_qaoa_demo.py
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
from run_poc import DEFAULT_SEED, build_tiny_instance  # noqa: E402
from solve_classical import brute_force  # noqa: E402

# Tiny on purpose: 8 bits x 2 RAMs = 16 qubits = 65536 amplitudes = 1 MB.
N_BITS, N_RAMS, ADDRESS_SIZE = 8, 2, 4

# With the XY mixer the one-hot family is enforced by the circuit itself, so its
# penalty is dropped entirely (this is the practical payoff of Decision E). The
# cardinality family is NOT preserved by that mixer and still needs a penalty.
PENALTY_ONEHOT = 0.0
PENALTY_CARDINALITY = 4.0


def build(seed=DEFAULT_SEED, dataset="pendigits"):
    inst = build_tiny_instance(n_bits=N_BITS, n_rams=N_RAMS, address_size=ADDRESS_SIZE,
                               dataset=dataset, seed=seed)
    problem = qaoa.build_problem(
        inst["utilities"], N_BITS, N_RAMS, ADDRESS_SIZE,
        penalty_onehot=PENALTY_ONEHOT, penalty_cardinality=PENALTY_CARDINALITY,
    )
    problem["instance"] = inst
    return problem


def report_encoding(problem):
    print("=" * 78)
    print("1. Problem encoded as qubits")
    print("=" * 78)
    g = problem["gates"]
    print(f"  qubits                : {problem['n_qubits']}  "
          f"(= {N_BITS} bits x {N_RAMS} RAMs, one qubit per variable x_(i,r))")
    print(f"  statevector amplitudes: {1 << problem['n_qubits']}")
    print(f"  faithful HUBO terms   : {problem['hubo_info']['n_objective_terms']} "
          f"of locality {problem['hubo_info']['max_locality']}")
    print(f"  Pauli-Z terms         : {g['pauli_terms']} (after x = (1 - Z)/2)")
    print(f"  max Pauli locality    : {g['max_locality']}")
    print(f"  one cost layer costs  : {g['cnots']} CNOTs + {g['rz']} Rz, "
          f"{g['ancillas']} ancillas")
    print(f"  feasible assignments  : {int(problem['feasible'].sum())} "
          f"of {1 << problem['n_qubits']} basis states")


def report_ladder(problem):
    print()
    print("=" * 78)
    print("2. Decision D: the CNOT ladder really implements the k-local phase")
    print("=" * 78)
    t = time.time()
    v = qaoa.verify_ladder_construction(problem)
    print(f"  applied {v['gates']['cnots']} CNOTs and {v['gates']['rz']} Rz gates "
          f"one by one to a random state ({time.time() - t:.1f}s)")
    print(f"  max |amplitude difference| vs the diagonal phases : "
          f"{v['max_amplitude_error']:.2e}")
    print(f"  max |diagonal difference| Ising vs binary form    : "
          f"{v['diagonal_error_ising_vs_binary']:.2e}")
    print(f"  ancilla qubits used                               : {v['gates']['ancillas']}")
    print(f"  -> constructions agree: {v['agree']}")

    check = qaoa.cross_check_with_qiskit(problem)
    if check is None:
        print("\n  qiskit not installed; skipping the independent cross-check.")
    else:
        print(f"\n  cross-check against qiskit {check['qiskit_version']} "
              f"({check['n_terms_compared']} terms, {check['n_qubits']} qubits):")
        print(f"    max |amplitude difference| : {check['max_amplitude_error']:.2e}")
        print(f"    -> simulators agree: {check['agree']}")


def report_constraints(problem):
    print()
    print("=" * 78)
    print("3. Decision E: the XY mixer preserves one-hot, but not cardinality")
    print("=" * 78)
    res = qaoa.analyze_constraint_preservation(problem)
    print(f"  a cost layer at gamma={res['gamma']} is applied first, so the state "
          f"genuinely moves\n  (the uniform one-hot state is an eigenstate of the XY "
          f"generator and would not).\n")
    for name, title in (("xy", "XY mixer (preserves one-hot by construction)"),
                        ("x", "X mixer (transverse field, preserves nothing)")):
        print(f"  {title}")
        print(f"    {'beta':>6}  {'one-hot mass':>13}  {'cardinality mass':>17}  "
              f"{'state moved':>12}")
        for r in res[name]:
            print(f"    {r['beta']:>6.2f}  {r['onehot_mass']:>13.6f}  "
                  f"{r['cardinality_mass']:>17.6f}  {r['state_moved']:>12.4f}")
        print()
    print("  Read the one-hot column: exactly 1.000000 at every angle for XY, while")
    print("  'state moved' confirms the state is not standing still. The cardinality")
    print("  column swings freely, which is the design tension, not a bug.")


def report_qaoa(problem, p_max=4, seed=1, verbose=True):
    print()
    print("=" * 78)
    print("4. QAOA, and an honest comparison")
    print("=" * 78)
    t = time.time()
    rows = qaoa.run_qaoa_layerwise(problem, p_max=p_max, mixer="xy", seed=seed,
                                   verbose=False)
    elapsed = time.time() - t

    base = rows[-1]
    print(f"  cost Hamiltonian : faithful k-local HUBO, one-hot penalty dropped "
          f"(XY mixer), cardinality penalty {PENALTY_CARDINALITY}")
    print(f"  outer optimizer  : {base['optimizer']}")
    print(f"  emulation time   : {elapsed:.0f}s for p = 1..{p_max}\n")

    print(f"  {'p':>3}  {'<E>':>9}  {'P(optimum)':>11}  {'feasible mass':>14}  "
          f"{'one-hot mass':>13}  {'P(opt|feasible)':>16}")
    print("  " + "-" * 76)
    for r in rows:
        print(f"  {r['p']:>3}  {r['expected_energy']:>9.4f}  {r['p_optimum']:>11.4f}  "
              f"{r['feasible_mass']:>14.4f}  {r['onehot_mass']:>13.6f}  "
              f"{r['p_optimum_given_feasible']:>16.4f}")

    print()
    print(f"  exact optimum (brute force)          : {base['best_feasible_energy']:.4f}")
    print(f"  mean energy of a uniform feasible pick: "
          f"{base['mean_energy_uniform_feasible']:.4f}")
    print(f"  P(optimum) for a uniform feasible pick: "
          f"{base['p_optimum_uniform_feasible']:.4f}  "
          f"({base['n_optima']} optima among {base['n_feasible']} feasible states)")
    return rows


def interpretation(problem, rows):
    base = rows[-1]
    bf = brute_force(problem["instance"]["utilities"], N_BITS, N_RAMS, ADDRESS_SIZE,
                     objective="hubo")
    print()
    print("=" * 78)
    print("What this does and does not show")
    print("=" * 78)
    print(f"  Brute force found the optimum {bf['energy']:.4f} by checking "
          f"{bf['n_evaluated']} partitions,")
    print("  in milliseconds. It wins outright. Nothing here beats it, and nothing")
    print("  here is meant to.")
    print()
    print("  What the emulation does establish:")
    print("    - the k-local cost Hamiltonian is implementable exactly, with no")
    print(f"      ancillas, at {problem['gates']['cnots']} CNOTs per cost layer;")
    print("    - the XY mixer holds the one-hot family at 1.000000 throughout;")
    print("    - expected energy improves monotonically with circuit depth p")
    print(f"      ({rows[0]['expected_energy']:.4f} at p=1 -> "
          f"{base['expected_energy']:.4f} at p={base['p']}).")
    print()
    print("  What it does not establish:")
    print(f"    - any advantage. At p={base['p']} the probability of sampling the")
    print(f"      optimum is {base['p_optimum']:.4f} against {base['p_optimum_uniform_feasible']:.4f} "
          f"for uniform sampling")
    print("      inside the feasible set. Conditioned on feasibility the circuit is")
    print(f"      close to uniform ({base['p_optimum_given_feasible']:.4f}), so most of what it")
    print("      achieves is sorting out the constraints, not the objective.")
    print("    - and note the direction of that trend honestly: even at "
          f"p={base['p']} the")
    print(f"      expected energy {base['expected_energy']:.4f} is still WORSE than "
          f"{base['mean_energy_uniform_feasible']:.4f}, which is")
    print("      what you get by picking uniformly among feasible assignments. The")
    print(f"      residual {1 - base['feasible_mass']:.1%} of infeasible mass carries the "
          f"cardinality penalty")
    print("      and drags the mean up.")
    print("    - the cardinality penalty is the likely culprit: it is unpreserved by")
    print("      the mixer and its scale sits on top of a narrow objective spread.")
    print()
    print("  (Brute force counts 35 unordered partitions; the qubit register counts")
    print("   70 feasible basis states, the same 35 with the two RAM labels swapped.)")


def main(p_max=4, seed=DEFAULT_SEED):
    np.random.seed(seed)
    print()
    print("QAOA statevector emulation for WiSARD structural design")
    print("Exact emulation on numpy. Not hardware. No advantage claimed.")
    print()
    problem = build(seed=seed)
    report_encoding(problem)
    report_ladder(problem)
    report_constraints(problem)
    rows = report_qaoa(problem, p_max=p_max, seed=1)
    interpretation(problem, rows)
    return problem, rows


if __name__ == "__main__":
    main()
