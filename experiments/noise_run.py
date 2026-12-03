"""Noisy execution of the optimised QAOA circuits through Ket's Qiskit interface.

The best noiseless parameters (experiments/qaoa_run.py) are transferred to a
Qiskit Aer simulator with a noise model, through ``ket.ibm.IBMDevice``.
Usage: python -m experiments.noise_run <instance> <mixer> <p1,p2,...> [model]
       model = "depol" (sweep of depolarizing rates) | "fez" (IBM Heron fake device)
"""

import json
import sys
import time

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from ket import Process, sample
from ket.ibm import IBMDevice

from experiments.qaoa_run import build
from qubo_wisard.qaoa import QAOAProblem

SHOTS = 4096
P2_LEVELS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


class RecordingIBMDevice(IBMDevice):
    """IBMDevice that also records the transpiled (ISA) circuit statistics."""

    def sample(self, gates, qubits_to_sample, shots):
        circuit = self._build_circuit(gates)
        circuit.measure_all(inplace=True)
        isa = self.pm.run(circuit)
        ops = isa.count_ops()
        self.stats = dict(ops={k: int(v) for k, v in ops.items()}, depth=int(isa.depth()),
                          depth_2q=int(isa.depth(lambda i: i.operation.num_qubits == 2)),
                          n_2q=int(sum(v for k, v in ops.items() if k in ("cx", "cz", "ecr", "rzz", "swap"))))
        return super().sample(gates, qubits_to_sample, shots)


def depol_backend(p2):
    basis = ["cx", "rz", "sx", "x"]
    nm = NoiseModel(basis_gates=basis)
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2 / 10, 1), ["sx", "x"])
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
        pr = min(10 * p2, 0.05)  # readout error scaled with the gate error
        nm.add_all_qubit_readout_error(ReadoutError([[1 - pr, pr], [pr, 1 - pr]]))
    return AerSimulator(noise_model=nm, basis_gates=basis, method="statevector", max_parallel_threads=1, seed_simulator=7)


def fez_backend():
    from qiskit_ibm_runtime.fake_provider import FakeFez
    return AerSimulator.from_backend(FakeFez(), method="statevector", max_parallel_threads=1, seed_simulator=7)


def run_one(P, params, backend):
    dev = RecordingIBMDevice(backend, num_qubits=P.n, optimization_level=2)
    proc = Process(dev)
    q = proc.alloc(P.n)
    P.gate(params)(q)
    counts = sample(q, SHOTS).get()
    probs = np.zeros(1 << P.n)
    for s, c in counts.items():
        probs[s] = c / SHOTS
    met = P.metrics(probs)
    # post-selection on the target Hamming weight (useful for the XY ansatz)
    pf = probs[P.feasible].sum()
    if pf > 0:
        ps = np.where(P.feasible, probs, 0.0) / pf
        mps = P.metrics(ps)
        met.update({f"ps_{k}": v for k, v in mps.items() if k in ("p_opt", "p_top10", "p_low1", "approx_ratio", "exp_energy")})
    met.update(dev.stats)
    return met


def main(inst, mixer, ps, model="depol"):
    _, _, qmodel = build(inst)
    P = QAOAProblem(qmodel, mixer)
    qa = json.load(open(f"results/qaoa_{inst}_{mixer}.json"))
    out = []
    levels = P2_LEVELS if model == "depol" else ["fez"]
    for p in ps:
        runs = qa["depths"][p - 1]["runs"]
        params = np.array(min(runs, key=lambda r: r["exp_energy"])["params"])
        exact = P.metrics(P.probabilities(params))
        for lvl in levels:
            t0 = time.time()
            be = depol_backend(lvl) if model == "depol" else fez_backend()
            met = run_one(P, params, be)
            met.update(instance=inst, mixer=mixer, p=p, noise=lvl, exact_p_low1=exact["p_low1"],
                       exact_approx_ratio=exact["approx_ratio"], exact_p_opt=exact["p_opt"], time=time.time() - t0)
            out.append(met)
            print(f"{inst} {mixer} p={p} noise={lvl} r={met['approx_ratio']:.4f} Plow1={met['p_low1']:.3f} "
                  f"feas={met['p_feasible']:.3f} 2q={met['n_2q']} d2q={met['depth_2q']} {met['time']:.0f}s", flush=True)
            json.dump(out, open(f"results/noise_{model}_{inst}_{mixer}.json", "w"))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], [int(x) for x in a[3].split(",")], a[4] if len(a) > 4 else "depol")
