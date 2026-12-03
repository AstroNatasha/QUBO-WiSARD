#!/usr/bin/env python3
"""
Five further tabular datasets under the published protocol.

The paper's claim is about an operating range, so the value of more datasets is
not a larger average but a wider spread of headroom against which the screening
rule h > 0.01 can be checked. These five were chosen to spread the two quantities
the analysis says matter, and not to be places where the method is likely to win:

    Optical Digits      R = 64, 10 classes   largest R tested; the pairwise term
                                             is predicted to pay most here
    Texture             R = 40, 11 classes   |  matched pair: same R and the same
    Waveform-5000       R = 40,  3 classes   |  QUBO cost, very different class
                                             |  counts, isolating that factor
    Image Segmentation  R = 19,  7 classes   small R
    Vehicle             R = 18,  4 classes   small R, small sample; a natural
                                             candidate for low headroom

With T = 20 and address_size = 20 the node count equals the feature count, so all
five clear the R >= 10 feasibility gate established in the design study.

run_cell and the protocol constants are imported from the published 30-seed
ablation rather than copied, so these datasets traverse the identical code path:
same splits, same seeds, same alpha/beta/lambda, same solver budget. Only the
Gaussian encoding is run, since the encoding question is settled and what is
being tested here is generality across tasks.

Outputs (experiments/tabular_expansion_seeds30/):
    expansion_detailed.csv, expansion_summary.csv, expansion.log, progress.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
_ABL = _ROOT / "experiments" / "tabular_encoding_ablation_T20_a20_seeds30"
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ABL))

import run_ablation as ABL   # protocol constants and run_cell, unmodified

ENCODING = "gaussian"
DATASETS = {
    "OpticalDigits":     ("optdigits", 1),
    "Texture":           ("texture", 1),
    "Waveform":          ("waveform-5000", 1),
    "ImageSegmentation": ("segment", 1),
    "Vehicle":           ("vehicle", 1),
}

OUT = Path(__file__).resolve().parent


def main():
    t0 = time.perf_counter()
    rep = ABL.Reporter(len(DATASETS), OUT / "expansion.log",
                       OUT / "progress.json", "tabular expansion")
    rep.log(f"protocol imported from {_ABL.name}: T={ABL.T}, a={ABL.ADDRESS_SIZE}, "
            f"{len(ABL.SEEDS)} seeds, kappa={ABL.K_RATIOS}, "
            f"alpha={ABL.ALPHA} beta={ABL.BETA} lambda={ABL.LAM}")

    rows = []
    for name, (oml, ver) in DATASETS.items():
        raw, dims = ABL.load_raw_splits(oml, ver)
        # run_cell returns (rows, dims, R, couplers); its docstring claims it
        # returns only the rows, which cost this script a completed run once.
        cell_rows, _dims, _R, _coup = ABL.run_cell(name, ENCODING, raw, dims, rep)
        rows.extend(cell_rows)
        rep.log(f"  {name}: {dims['n_features']} features, "
                f"{dims['n_classes']} classes, {dims['n_train']} train")

    d = pd.DataFrame(rows)
    d.to_csv(OUT / "expansion_detailed.csv", index=False)

    base = d[d.method == "baseline"].groupby("dataset").accuracy.mean()
    p = d[d.method != "baseline"].pivot_table(
        index=["dataset", "k_ratio"], columns="method",
        values="accuracy", aggfunc="mean")
    p["full"] = [base[i] for i, _ in p.index]
    p["headroom"] = p["full"] - p["random"]
    p["gain"] = p["qubo"] - p["random"]
    p["captured"] = p["gain"] / p["headroom"]
    p = p.reset_index()
    p.to_csv(OUT / "expansion_summary.csv", index=False)

    rep.log("\n=== headroom and gain (means over 30 seeds) ===")
    rep.log(p[["dataset", "k_ratio", "full", "random", "qubo",
               "headroom", "gain", "captured"]].round(4).to_string(index=False))

    rep.log("\n=== screening rule h > 0.01: does it still predict? ===")
    for _, r in p.iterrows():
        verdict = "RUN" if r.headroom > 0.01 else ("SKIP" if r.headroom <= 0.005
                                                   else "MARGINAL")
        rep.log(f"  {r.dataset:<20} kappa={r.k_ratio}  h={r.headroom:+.4f} -> "
                f"{verdict:<8} gain={r.gain:+.4f}")

    rep.log(f"\ntotal {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
