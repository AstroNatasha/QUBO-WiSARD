"""Classical evaluation of QUBO-WiSARD with Ket's classical solvers.

For each dataset, seed and target retention ratio kappa, solve one QUBO per
class discriminator and compare against cardinality-matched baselines.
Usage: python -m experiments.classical <dataset> [num_seeds]
"""

import json
import sys
import time

import numpy as np

from qubo_wisard.instance import get_instance
from qubo_wisard.qubo import RamSelectionQUBO, greedy_qubo, random_mask, solve, topk_utility

BETA, LAM = 1.0, 2.0  # selected on validation accuracy (experiments/tune.py)
SEED0 = 100  # disjoint from the tuning seeds 0-2
KAPPAS = [0.9, 0.8, 0.6, 0.4, 0.2]
N_RANDOM = 30


def matched(fn, M):
    return np.array([fn(c, max(int(M[c].sum()), 1)) for c in range(len(M))])


def run(name, seeds):
    out = []
    for seed in range(SEED0, SEED0 + seeds):
        I = get_instance(name, seed)
        full = np.ones((I.C, I.R), dtype=np.uint8)
        mem = I.model.memory_sizes()
        _, t_full = I.model.timed_inference(I.Bte, full, I.bleach)
        acc_full = I.acc()
        for kappa in KAPPAS:
            k = max(1, int(np.floor(kappa * I.R)))
            t0 = time.perf_counter()
            M, E, methods = [], [], set()
            for c in range(I.C):
                bits, e, meth = solve(RamSelectionQUBO(I.U[c], I.rho[c], k, beta=BETA, lam=LAM), seed=seed)
                if bits.sum() == 0:  # never return an empty discriminator
                    bits[np.argmax(I.U[c])] = 1
                M.append(bits); E.append(e); methods.add(meth)
            M = np.array(M)
            t_solve = time.perf_counter() - t0
            rng = np.random.default_rng(1000 + seed)
            rnd = [I.acc(matched(lambda c, kk: random_mask(I.R, kk, rng), M)) for _ in range(N_RANDOM)]
            topk = I.acc(matched(lambda c, kk: topk_utility(I.U[c], kk), M))
            greedy = I.acc(matched(lambda c, kk: greedy_qubo(RamSelectionQUBO(I.U[c], I.rho[c], kk, beta=BETA), kk), M))
            # ablations: plain-Pearson redundancy, utility-only (beta = 0)
            Mp = np.array([solve(RamSelectionQUBO(I.U[c], I.rho_p[c], k, beta=BETA, lam=LAM), seed=seed)[0] for c in range(I.C)])
            Mu = np.array([solve(RamSelectionQUBO(I.U[c], I.rho[c], k, beta=0.0, lam=LAM), seed=seed)[0] for c in range(I.C)])
            Mp[Mp.sum(1) == 0, 0] = 1; Mu[Mu.sum(1) == 0, 0] = 1
            _, t_mask = I.model.timed_inference(I.Bte, M, I.bleach)
            out.append(dict(
                ds=name, seed=seed, R=I.R, C=I.C, kappa=kappa, k=k, bleach=I.bleach,
                acc_full=acc_full, acc_pearson=I.acc(Mp), ret_pearson=float(Mp.mean()),
                acc_util=I.acc(Mu), ret_util=float(Mu.mean()), acc_qubo=I.acc(M), acc_topk=topk, acc_greedy=greedy,
                acc_rand_mean=float(np.mean(rnd)), acc_rand_std=float(np.std(rnd)), acc_rand=rnd,
                card=M.sum(1).tolist(), retained=float(M.mean()),
                mem_frac=float((mem * M).sum() / mem.sum()),
                speedup=t_full / t_mask, t_solve=t_solve, solver=sorted(methods), energies=E,
            ))
            r = out[-1]
            print(f"{name} s{seed} k={kappa} full={acc_full:.4f} qubo={r['acc_qubo']:.4f} "
                  f"rand={r['acc_rand_mean']:.4f} topk={topk:.4f} greedy={greedy:.4f} "
                  f"ret={r['retained']:.2f} mem={r['mem_frac']:.2f} x{r['speedup']:.2f} "
                  f"{t_solve:.1f}s {r['solver']}", flush=True)
        json.dump(out, open(f"results/classical_{name}.json", "w"))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10)
