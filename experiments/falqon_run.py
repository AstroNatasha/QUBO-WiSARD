"""FALQON (first and second order) on the five 16-qubit QAOA instances, Ket live execution.

usage: python -m experiments.falqon_run <instance> [layers]
Output: results/falqon_<instance>.json
"""

import json
import sys
import time

from experiments.qaoa_run import build
from qubo_wisard.falqon import Falqon
from qubo_wisard.qaoa import QAOAProblem

DTS = {"x": [0.01, 0.02, 0.04, 0.08], "xy": [0.1, 0.2, 0.4, 0.8]}
CHECK = (1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200)


def main(inst, layers=200):
    I, c, model = build(inst)
    out = []
    for mixer, dts in DTS.items():
        P = QAOAProblem(model, mixer)
        for dt in dts:
            for order in (1, 2):
                t0 = time.time()
                r = Falqon(P).run(dt=dt, layers=layers, order=order, checkpoints=CHECK)
                r.update(instance=inst, mixer=mixer, dt=dt, order=order, time=time.time() - t0,
                         snapshots={str(k): v for k, v in r["snapshots"].items()})
                out.append(r)
                last = r["snapshots"][str(layers)]
                print(inst, mixer, dt, order, f"r={last['approx_ratio']:.4f} Plow1={last['p_low1']:.3f} "
                      f"Popt={last['p_opt']:.4f} feas={last['p_feasible']:.3f} so={r['rule'].count('so')} "
                      f"{r['time']:.0f}s", flush=True)
                json.dump(out, open(f"results/falqon_{inst}.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200)
