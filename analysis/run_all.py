#!/usr/bin/env python3
"""
Generate all paper artifacts from exp05 results in one command.

Runs: generate_table → generate_figures → generate_summary

Usage
-----
python analysis/run_all.py
python analysis/run_all.py --no-pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "analysis"))


def run(args: argparse.Namespace) -> None:
    import generate_table
    import generate_figures
    import generate_summary

    print("=" * 60)
    print("  Generating LaTeX table")
    print("=" * 60)
    generate_table.run(generate_table.parse_args())

    print()
    print("=" * 60)
    print("  Generating figures")
    print("=" * 60)
    fig_args = argparse.Namespace(no_pdf=args.no_pdf)
    generate_figures.run(fig_args)

    print()
    print("=" * 60)
    print("  Generating textual summary")
    print("=" * 60)
    generate_summary.run(generate_summary.parse_args())

    print()
    print("=" * 60)
    print("  All artifacts generated.")
    print("=" * 60)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate all paper artifacts")
    p.add_argument("--no-pdf", action="store_true", help="Skip PDF figures.")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
