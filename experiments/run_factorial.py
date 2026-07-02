#!/usr/bin/env python3
"""
Run the missing cells of the Dataset x address_size factorial, with a single
GLOBAL progress reporter so the whole batch can be monitored from one file.

Default: runs the two protocols needed to complete the 2x2 factorial
(emnist_address28, mnist_address10) without touching the two that already exist.

Global progress  -> experiments/comparison/progress.json
Global log        -> experiments/comparison/run_factorial.log

Usage
-----
python experiments/run_factorial.py
python experiments/run_factorial.py --protocols emnist_address28 mnist_address10
python experiments/run_factorial.py --protocols mnist_address10 --fresh
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT.as_posix()))

from experiments.run_protocol import ProgressReporter, experiments_in, run_one  # noqa: E402

DEFAULT_MISSING = ["emnist_address28", "mnist_address10"]
COMPARISON = _ROOT / "experiments" / "comparison"


def _cfg(protocol: str) -> dict:
    with open(_ROOT / "experiments" / protocol / "config.yaml") as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Factorial runner with global progress")
    ap.add_argument("--protocols", nargs="+", default=DEFAULT_MISSING)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--k_ratios", type=float, nargs="+", default=None)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    # Total experiments across all requested protocols (for the global ETA/%).
    total = 0
    for proto in args.protocols:
        cfg = _cfg(proto)
        seeds = args.seeds if args.seeds else cfg["wisard"]["seeds"]
        k_ratios = args.k_ratios if args.k_ratios else cfg["qubo"]["k_ratios"]
        total += experiments_in(seeds, k_ratios)

    COMPARISON.mkdir(parents=True, exist_ok=True)
    reporter = ProgressReporter(
        total=total,
        progress_paths=[COMPARISON / "progress.json"],
        log_path=COMPARISON / "run_factorial.log",
        title="factorial:" + ",".join(args.protocols),
    )
    reporter.announce()

    for proto in args.protocols:
        run_one(proto, seeds=args.seeds, k_ratios=args.k_ratios,
                fresh=args.fresh, reporter=reporter)

    reporter.finish()


if __name__ == "__main__":
    main()
