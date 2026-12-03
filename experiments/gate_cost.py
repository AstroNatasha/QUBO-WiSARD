"""Circuit cost of the X and XY QAOA ansatze (Ket decomposition + Qiskit transpilation)."""

import json

import numpy as np
from ket import Process, sample
from ket.qulib import gate_count

from experiments.noise_run import RecordingIBMDevice, depol_backend, fez_backend
from experiments.qaoa_run import build
from qubo_wisard.qaoa import QAOAProblem

out = []
_, _, model = build("letterA")
for mixer in ["x", "xy", "xyw"]:
    P = QAOAProblem(model, mixer)
    for p in [1, 2, 3, 4]:
        params = np.full(2 * p, 0.3)
        counts, cnot_depth = gate_count(P.gate(params), P.n)
        row = dict(mixer=mixer, p=p, ket_counts={k: int(v) for k, v in counts.items()}, ket_cnot_depth=int(cnot_depth))
        for name, be in [("all2all", depol_backend(0.0)), ("fez", fez_backend())]:
            dev = RecordingIBMDevice(be, num_qubits=P.n, optimization_level=2)
            proc = Process(dev)
            q = proc.alloc(P.n)
            P.gate(params)(q)
            sample(q, 16).get()
            row[name] = dev.stats
        out.append(row)
        print(mixer, p, row["ket_counts"], row["ket_cnot_depth"], "| a2a", row["all2all"]["n_2q"], row["all2all"]["depth_2q"],
              "| fez", row["fez"]["n_2q"], row["fez"]["depth_2q"], flush=True)
json.dump(out, open("results/gate_cost.json", "w"), indent=1)
