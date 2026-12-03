"""Noisy execution of FALQON circuits (fixed beta schedules recorded in the live noiseless run).

A FALQON circuit truncated at L layers is a QAOA circuit with gamma_k = dt and
beta^QAOA_k = beta_k * dt, so it is executed with the same Ket -> IBMDevice -> Qiskit Aer pipeline.
usage: python -m experiments.falqon_noise <instance> <mixer> <dt> <order> <L1,L2,...> <p2>|fez
Output: results/falqon_noise_<instance>_<mixer>_<order>_<model>.json
"""

import json
import sys
import time

import numpy as np

import experiments.noise_run as nr
from experiments.qaoa_run import build
from qubo_wisard.qaoa import QAOAProblem

nr.SHOTS = 1024


def main(inst, mixer, dt, order, Ls, noise):
    I, c, model = build(inst)
    P = QAOAProblem(model, mixer)
    runs = json.load(open(f"results/falqon_{inst}.json"))
    run = next(r for r in runs if r["mixer"] == mixer and abs(r["dt"] - dt) < 1e-12 and r["order"] == order)
    backend = nr.fez_backend() if noise == "fez" else nr.depol_backend(float(noise))
    out = []
    tag = "fez" if noise == "fez" else f"depol{noise}"
    for L in Ls:
        betas = run["betas"][:L]
        params = np.array([dt] * L + [b * dt for b in betas])
        t0 = time.time()
        met = nr.run_one(P, params, backend)
        met.update(instance=inst, mixer=mixer, dt=dt, order=order, layers=L, noise=noise, time=time.time() - t0,
                   noiseless=run["snapshots"].get(str(L)))
        out.append(met)
        print(inst, mixer, dt, order, L, noise, f"r={met['approx_ratio']:.4f} Plow1={met['p_low1']:.3f} "
              f"feas={met['p_feasible']:.3f} ps_Plow1={met.get('ps_p_low1', float('nan')):.3f} "
              f"2q={met['n_2q']} {met['time']:.0f}s", flush=True)
        json.dump(out, open(f"results/falqon_noise_{inst}_{mixer}_{order}_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]),
         [int(x) for x in sys.argv[5].split(",")], sys.argv[6])
