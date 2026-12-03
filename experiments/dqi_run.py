"""DQI on the five 16-qubit instances.

l = 1, 2, 3: the sparse-index DQI circuit (structured weighted sparse-Dicke preparation, syndrome,
look-up decoder) is executed in Ket (sparse simulator, live) and checked against the analytic
post-selected state; per-stage CNOT counts (Ket decomposition) are recorded for Letter-A.
Output: results/dqi.json
"""

import json
import time
from math import ceil, log2

import numpy as np
from ket.qulib import gate_count

from experiments.qaoa_run import INSTANCES, build
from qubo_wisard.dqi import DQI, DQICircuit, XorsatInstance, fwht, ket_circuit
from qubo_wisard.qaoa import QAOAProblem


def ket_counts(D, w):
    """CNOT-level gate counts (Ket decomposition) of each stage of the DQI circuit."""
    C = DQICircuit(D, w)
    out = {}
    for name, fn in C.stages():
        counts, depth = gate_count(fn, C.n_qubits)
        out[name] = dict(counts={k: int(v) for k, v in counts.items()}, cnot_depth=int(depth))
    out["total_cnot"] = sum(v["counts"].get("cnot", 0) for v in out.values() if isinstance(v, dict))
    return out


def main():
    out = []
    for inst in INSTANCES:
        I, c, model = build(inst)
        X = XorsatInstance(model); P = QAOAProblem(model, "x")
        for ell in (1, 2, 3):
            t0 = time.time()
            D = DQI(X, ell); w = D.optimal_w(); probs, ps = D.output(w)
            row = dict(instance=inst, ell=ell, m=X.m, w=w.tolist(), p_success=ps, unique_decoding=bool(D.unique),
                       n_errors=len(D.errors), n_syndromes=len(D.decoder),
                       qubits=DQICircuit(D, w).n_qubits, **P.metrics(probs))
            if ell <= 3:
                amp, ps_ket, _ = ket_circuit(D, w)
                pr = np.abs(fwht(amp.real) / np.sqrt(1 << X.n)) ** 2
                row["ket_check_maxdiff"] = float(np.abs(pr / pr.sum() - probs).max())
                row["ket_p_success"] = ps_ket
            if inst == "letterA":
                row["ket_stage_counts"] = ket_counts(D, w)
            row["time"] = time.time() - t0
            out.append(row)
            print(inst, ell, f"psucc={ps:.3f} r={row['approx_ratio']:.4f} Plow1={row['p_low1']:.4f} "
                  f"Popt={row['p_opt']:.2e} feas={row['p_feasible']:.3f} check={row.get('ket_check_maxdiff')} "
                  f"cnot={row.get('ket_stage_counts', {}).get('total_cnot')}", flush=True)
            json.dump(out, open("results/dqi.json", "w"), indent=1)


if __name__ == "__main__":
    main()
