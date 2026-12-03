"""Noiseless QAOA (Ket dense state-vector) with X and XY mixers.

Usage: python -m experiments.qaoa_run <instance> <mixer> [pmax] [restarts]
"""

import json
import sys
import time
import zlib

import numpy as np

from qubo_wisard.instance import get_instance
from qubo_wisard.qaoa import QAOAProblem
from qubo_wisard.qubo import RamSelectionQUBO, all_bitstrings

BETA, LAM, KAPPA = 1.0, 2.0, 0.6
INSTANCES = {  # name: (dataset, seed, class)
    "letterA": ("letter", 1, 0),
    "letterE": ("letter", 1, 4),
    "letterM": ("letter", 1, 12),
    "pend0": ("pendigits", 1, 0),
    "pend7": ("pendigits", 1, 7),
}


def build(inst_name):
    ds, seed, c = INSTANCES[inst_name]
    I = get_instance(ds, seed)
    k = max(1, int(np.floor(KAPPA * I.R)))
    return I, c, RamSelectionQUBO(I.U[c], I.rho[c], k, beta=BETA, lam=LAM)


def mask_accuracy(I, c, n):
    """Test accuracy of the whole network when discriminator c uses each of the
    2^n masks (other discriminators full). Empty mask -> accuracy of a dead class."""
    W = all_bitstrings(n).astype(np.float32)
    rt = I.rt.astype(np.float32)
    others = np.delete(rt.mean(-1), c, axis=1)
    cls = np.delete(np.arange(I.C), c)
    best_o, arg_o = others.max(1), cls[others.argmax(1)]
    acc = np.zeros(len(W))
    for s in range(0, len(W), 4096):
        Wc = W[s : s + 4096]
        sc = (rt[:, c, :] @ Wc.T) / np.maximum(Wc.sum(1), 1)[None]  # (N, B)
        # argmax ties resolve to the lowest class index (as in numpy argmax)
        win_c = (sc > best_o[:, None]) | ((sc == best_o[:, None]) & (c < arg_o)[:, None])
        pred_ok = np.where(win_c, I.yt[:, None] == c, (I.yt == arg_o)[:, None])
        acc[s : s + 4096] = pred_ok.mean(0)
    return acc


def main(inst_name, mixer, pmax=4, restarts=6, maxiter=100):
    I, c, model = build(inst_name)
    P = QAOAProblem(model, mixer)
    acc = mask_accuracy(I, c, model.R)
    uniform = np.full(len(P.E), 1 / len(P.E))
    res = dict(instance=inst_name, mixer=mixer, k=model.k, R=model.R, scale=P.scale, n_pairs=len(P.pairs),
               e_min=float(P.E.min()), e_max=float(P.E.max()), card_opt=int(P.W[P.E.argmin()].sum()),
               acc_opt=float(acc[P.E.argmin()]), acc_uniform=float(uniform @ acc),
               acc_uniform_feasible=float(acc[P.feasible].mean()), acc_full=float(acc[-1]), depths=[])
    best_prev = None
    rng = np.random.default_rng(zlib.crc32(f"{inst_name}-{mixer}".encode()))
    for p in range(1, pmax + 1):
        t0 = time.time()
        inits = [("ramp", np.concatenate([np.arange(1, p + 1) / (p + 1) * 0.75, (1 - np.arange(1, p + 1) / (p + 1)) * 0.75]))]
        if best_prev is not None:  # INTERP (Zhou et al., PRX 2020)
            g, b = best_prev[: p - 1], best_prev[p - 1 :]
            def interp(v):
                v = np.concatenate([[0.0], v, [0.0]])
                return np.array([((i - 1) * v[i - 1] + (p - i) * v[i]) / (p - 1) for i in range(1, p + 1)])
            inits.append(("interp", np.concatenate([interp(g), interp(b)])))
        while len(inits) < restarts:
            inits.append(("random", np.concatenate([rng.uniform(0, np.pi / 2, p), rng.uniform(0, np.pi / 2, p)])))
        runs = []
        from scipy.optimize import minimize
        for kind, x0 in inits:
            hist = []
            r = minimize(lambda x: (hist.append(v := P.expectation(x)) or v), x0, method="COBYLA",
                         options=dict(maxiter=maxiter + 100 * p, rhobeg=0.2))
            probs = P.probabilities(r.x)
            met = P.metrics(probs)
            met.update(init=kind, params=r.x.tolist(), nfev=len(hist), exp_acc=float(probs @ acc),
                       acc_mode=float(acc[probs.argmax()]), mode_is_opt=bool(probs.argmax() == P.E.argmin()))
            runs.append(met)
        best = min(runs, key=lambda m: m["exp_energy"])
        best_prev = np.array(best["params"])
        np.save(f"results/qaoa_probs_{inst_name}_{mixer}_p{p}.npy", P.probabilities(best_prev).astype(np.float32))
        res["depths"].append(dict(p=p, runs=runs, time=time.time() - t0))
        print(f"{inst_name} {mixer} p={p} best r={best['approx_ratio']:.4f} Popt={best['p_opt']:.4f} "
              f"Plow1={best['p_low1']:.3f} feas={best['p_feasible']:.3f} {time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(f"results/qaoa_{inst_name}_{mixer}.json", "w"))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 5, int(a[4]) if len(a) > 4 else 8)
