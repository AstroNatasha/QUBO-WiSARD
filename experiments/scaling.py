"""Scaling with the number of QUBO variables (RAM nodes per discriminator).

Changing the tuple size a changes R = ceil(D / a). Larger R is beyond
gate-model simulation, so the QUBO is solved with Ket's classical solvers:
exact enumeration (R <= EXACT_MAX) and parallel tempering (all R). PT is
validated against the exact optimum whenever enumeration is feasible.
Usage: python -m experiments.scaling <dataset> <a1,a2,...> [seeds]
"""

import json
import sys
import time

import numpy as np

from qubo_wisard.instance import get_instance
from qubo_wisard.qubo import RamSelectionQUBO, greedy_qubo, local_search, random_mask, solve, topk_utility

BETA, LAM = 1.0, 2.0
EXACT_MAX = 32
KAPPAS = [0.6, 0.4]


def main(name, tuple_sizes, seeds):
    out = []
    for a in tuple_sizes:
        for seed in range(200, 200 + seeds):
            I = get_instance(name, seed, tuple_size=a)
            for kappa in KAPPAS:
                k = max(1, int(np.floor(kappa * I.R)))
                Mpt, gaps, gaps_raw, t_pt, t_ex = [], [], [], 0.0, 0.0
                Mgr = []
                for c in range(I.C):
                    mod = RamSelectionQUBO(I.U[c], I.rho[c], k, beta=BETA, lam=LAM)
                    t0 = time.perf_counter()
                    braw, eraw, _ = solve(mod, "pt_raw", seed=seed)
                    bpt = local_search(mod, braw)
                    ept = float(mod.energy(bpt))
                    t_pt += time.perf_counter() - t0
                    if I.R <= EXACT_MAX and seed == 200:
                        t0 = time.perf_counter()
                        _, eex, _ = solve(mod, "exact")
                        t_ex += time.perf_counter() - t0
                        gaps.append(ept - eex)
                        gaps_raw.append(eraw - eex)
                    if bpt.sum() == 0:
                        bpt[np.argmax(I.U[c])] = 1
                    Mpt.append(bpt)
                    kk = int(bpt.sum())
                    g = greedy_qubo(mod, kk)
                    Mgr.append(g)
                M = np.array(Mpt)
                rng = np.random.default_rng(seed)
                kks = [int(M[c].sum()) for c in range(I.C)]
                rnd = [I.acc(np.array([random_mask(I.R, kks[c], rng) for c in range(I.C)])) for _ in range(20)]
                top = I.acc(np.array([topk_utility(I.U[c], kks[c]) for c in range(I.C)]))
                out.append(dict(ds=name, a=a, R=I.R, seed=seed, kappa=kappa, acc_full=I.acc(), acc_qubo=I.acc(M),
                                acc_rand=float(np.mean(rnd)), acc_topk=top, acc_greedy=I.acc(np.array(Mgr)),
                                retained=float(M.mean()), t_pt=t_pt / I.C, t_exact=(t_ex / I.C) if gaps else None,
                                pt_gap_max=float(max(gaps)) if gaps else None,
                                pt_opt_rate=float(np.mean(np.array(gaps) < 1e-9)) if gaps else None,
                                ptraw_opt_rate=float(np.mean(np.array(gaps_raw) < 1e-9)) if gaps else None,
                                ptraw_gap_max=float(max(gaps_raw)) if gaps else None))
                r = out[-1]
                print(f"{name} a={a} R={I.R} s{seed} k={kappa} full={r['acc_full']:.4f} qubo={r['acc_qubo']:.4f} "
                      f"rand={r['acc_rand']:.4f} top={top:.4f} t_pt={r['t_pt']:.2f}s t_ex={r['t_exact']} "
                      f"opt_rate={r['pt_opt_rate']}", flush=True)
                json.dump(out, open(f"results/scaling_{name}.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
