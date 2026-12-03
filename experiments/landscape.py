"""Fitness-landscape analysis and runtime benchmarking of randomized search heuristics
on fully enumerable 16-variable QUBO-WiSARD instances (kappa = 0.6, k = 9).

Instances: every discriminator of Letter (26) and Pendigits (10), seed 1, a = 20 -> 36 QUBOs
(the 5 QAOA instances are among them).

Landscape: local minima under 1-flip (full space, penalised energy) and under swaps (feasible
set), fitness-distance correlation, basin of the global optimum under best-improvement descent.

Runtime: evaluations until the global optimum / a lowest-1% state is first sampled, for
  - uniform sampling of {0,1}^n and of the feasible set (analytic, geometric law),
  - (1+1) EA with standard bit mutation on the penalised QUBO,
  - (1+1) EA with swap mutation (feasibility preserving; starts feasible),
  - simulated annealing with single flips on the penalised QUBO and with swaps (restarts),
  - QAOA sampling with the optimised angles (shots = 1 / P, from results/qaoa_best.csv).
Runs are vectorised over 200 independent repetitions; budget 20 000 evaluations.
Output: results/landscape.json, results/runtime.json
"""

import json
import sys
from math import comb

import numpy as np
import pandas as pd

from experiments.qaoa_run import BETA, KAPPA, LAM
from qubo_wisard.instance import get_instance
from qubo_wisard.qubo import RamSelectionQUBO

N_RUNS, BUDGET = 200, 20_000


def instances():
    for ds, cls in [("letter", range(26)), ("pendigits", range(10))]:
        I = get_instance(ds, 1)
        k = max(1, int(np.floor(KAPPA * I.R)))
        for c in cls:
            yield f"{ds}{c}", RamSelectionQUBO(I.U[c], I.rho[c], k, beta=BETA, lam=LAM)


def table(model):
    n = len(model.U)
    idx = np.arange(2 ** n)
    W = (idx[:, None] >> np.arange(n)) & 1
    return W, model.energy(W)


def landscape(model, W, E):
    n = len(model.U); k = model.k
    idx = np.arange(2 ** n); pw = 1 << np.arange(n)
    wt = W.sum(1); feas = wt == k
    opt = int(E.argmin()); thr = np.sort(E)[655]
    # 1-flip neighbourhood on the full space
    nb = idx[:, None] ^ pw[None, :]
    flip_min = (E[:, None] < E[nb]).all(1)
    # swap neighbourhood on the feasible set
    F = idx[feas]
    ones = W[F].astype(bool)
    sw = [(F ^ pw[i] ^ pw[j]) for i in range(n) for j in range(n) if i != j]
    sw = np.stack(sw, 1)  # (|F|, n(n-1)) ; entries with i,j not (in, out) are infeasible
    valid = feas[sw]
    Esw = np.where(valid, E[sw], np.inf)
    swap_min = (E[F][:, None] < Esw).all(1)
    # best-improvement descent basins
    def descend(start, nbrs_fn):
        cur = start.copy()
        while True:
            nbrs = nbrs_fn(cur)
            En = E[nbrs]; j = En.argmin(1)
            better = En[np.arange(len(cur)), j] < E[cur]
            if not better.any(): return cur
            cur = np.where(better, nbrs[np.arange(len(cur)), j], cur)
    flip_end = descend(idx, lambda c: c[:, None] ^ pw[None, :])
    rowmap = np.full(2 ** n, -1); rowmap[F] = np.arange(len(F))
    def swap_nbrs(c):
        r = rowmap[c]; nb_ = sw[r]; return np.where(valid[r], nb_, c[:, None])
    swap_end = descend(F, swap_nbrs)
    ham = np.array([bin(int(v) ^ opt).count("1") for v in F])
    fdc = float(np.corrcoef(E[F], ham)[0, 1])
    return dict(n=n, k=k, feasible=int(feas.sum()), opt_card=int(wt[opt]),
                flip_local_minima=int(flip_min.sum()),
                flip_local_minima_feasible=int((flip_min & feas).sum()),
                swap_local_minima=int(swap_min.sum()),
                basin_flip=float((flip_end == opt).mean()), basin_swap=float((swap_end == opt).mean()),
                flip_end_feasible=float(feas[flip_end].mean()),
                fdc_feasible=fdc, gap_rel=float((np.sort(E)[1] - E[opt]) / (E.max() - E[opt]))), opt, thr


def run_heuristics(model, W, E, opt, thr, rng):
    n = len(model.U); k = model.k; pw = 1 << np.arange(n)
    Emin = E[opt]; hit_o = lambda x: E[x] <= Emin + 1e-12; hit_l = lambda x: E[x] <= thr + 1e-12
    out = {}

    def record(name, step_fn, init):
        x = init.copy(); fx = E[x]
        t_opt = np.full(N_RUNS, np.inf); t_low = np.full(N_RUNS, np.inf)
        t_opt[hit_o(x)] = 1; t_low[hit_l(x)] = 1
        for t in range(2, BUDGET + 1):
            x, fx = step_fn(x, fx, t)
            t_opt[np.isinf(t_opt) & hit_o(x)] = t
            t_low[np.isinf(t_low) & hit_l(x)] = t
            if np.isfinite(t_opt).all(): break
        out[name] = dict(t_opt=t_opt.tolist(), t_low=t_low.tolist())

    rand_any = rng.integers(0, 2 ** n, N_RUNS)
    # (1+1) EA, standard bit mutation (at least one bit flipped)
    def ea_flip(x, fx, t):
        m = (rng.random((N_RUNS, n)) < 1 / n)
        none = ~m.any(1); m[none, rng.integers(0, n, none.sum())] = True
        y = x ^ (m @ pw); fy = E[y]; acc = fy <= fx
        return np.where(acc, y, x), np.where(acc, fy, fx)
    record("ea_flip", ea_flip, rand_any)

    # (1+1) EA, swap mutation with s ~ 1 + Poisson(0.5) swaps (feasibility preserving)
    def rand_feasible():
        sel = np.argsort(rng.random((N_RUNS, n)), 1)[:, :k]
        return pw[sel].sum(1)
    def swap_once(y):
        bits = ((y[:, None] >> np.arange(n)) & 1).astype(bool)
        r1 = np.where(bits, rng.random((N_RUNS, n)), -1).argmax(1)
        r0 = np.where(~bits, rng.random((N_RUNS, n)), -1).argmax(1)
        return y ^ pw[r1] ^ pw[r0]
    def ea_swap(x, fx, t):
        s = 1 + rng.poisson(0.5, N_RUNS); y = x.copy()
        for j in range(s.max()):
            y = np.where(s > j, swap_once(y), y)
        fy = E[y]; acc = fy <= fx
        return np.where(acc, y, x), np.where(acc, fy, fx)
    record("ea_swap", ea_swap, rand_feasible())

    # simulated annealing with restarts; schedules picked from a small grid on letter0,
    # pendigits0 and letter12 (flip: L=5000, T 5 -> 0.2; swap: L=500, T 0.2 -> 0.005)
    def make_sa(move, init, L, T0, T1):
        def sa(x, fx, t):
            tt = (t - 2) % L
            if tt == 0 and t > 2:
                x = init(); fx = E[x]
            T = T0 * (T1 / T0) ** (tt / (L - 1))
            y = move(x); fy = E[y]
            acc = (fy <= fx) | (rng.random(N_RUNS) < np.exp(-(fy - fx) / T))
            return np.where(acc, y, x), np.where(acc, fy, fx)
        return sa
    flip1 = lambda x: x ^ pw[rng.integers(0, n, N_RUNS)]
    record("sa_flip", make_sa(flip1, lambda: rng.integers(0, 2 ** n, N_RUNS), 5000, 5.0, 0.2), rand_any)
    record("sa_swap", make_sa(swap_once, rand_feasible, 500, 0.2, 0.005), rand_feasible())
    return out


def ert(t):
    """Expected running time (Hansen et al.): total evaluations / successes, censored at BUDGET."""
    t = np.asarray(t); s = np.isfinite(t)
    return float(np.where(s, t, BUDGET).sum() / s.sum()) if s.any() else float("inf"), float(s.mean())


def main():
    rng = np.random.default_rng(2027)
    L, R = [], []
    Q = pd.read_csv("results/qaoa_best.csv")
    qmap = {"letter0": "letterA", "letter4": "letterE", "letter12": "letterM", "pendigits0": "pend0",
            "pendigits7": "pend7"}
    for name, model in instances():
        W, E = table(model)
        info, opt, thr = landscape(model, W, E)
        info["instance"] = name; L.append(info)
        n = len(model.U); feasN = comb(n, model.k)
        res = run_heuristics(model, W, E, opt, thr, rng)
        row = dict(instance=name,
                   random_opt=2.0 ** n, random_low=2.0 ** n / 656,
                   random_feas_opt=float(feasN), random_feas_low=feasN / 656.0)
        for alg, d in res.items():
            row[f"{alg}_opt"], row[f"{alg}_succ_opt"] = ert(d["t_opt"])
            row[f"{alg}_low"], row[f"{alg}_succ_low"] = ert(d["t_low"])
        if name in qmap:
            for m in ["x", "xy", "xyw"]:
                for p in [1, 2, 3, 4]:
                    q = Q[(Q.instance == qmap[name]) & (Q.mixer == m) & (Q.p == p)].iloc[0]
                    row[f"qaoa_{m}_p{p}_opt"] = 1 / q.p_opt if q.p_opt > 0 else float("inf")
                    row[f"qaoa_{m}_p{p}_low"] = 1 / q.p_low1 if q.p_low1 > 0 else float("inf")
                    row[f"qaoa_{m}_p{p}_nfev"] = int(q.nfev)
        R.append(row)
        print(name, {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in info.items() if k_ != "instance"},
              {k_: round(v, 1) for k_, v in row.items() if k_.endswith("_opt") and isinstance(v, float)}, flush=True)
    json.dump(L, open("results/landscape.json", "w"), indent=1)
    json.dump(R, open("results/runtime.json", "w"), indent=1)


if __name__ == "__main__":
    main()
