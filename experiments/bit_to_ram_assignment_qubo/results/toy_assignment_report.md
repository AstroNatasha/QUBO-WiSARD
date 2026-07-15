# Bit-to-RAM Assignment QUBO — Toy Prototype Report

*Structural sanity check only. No WiSARD is trained, no real dataset is used, and no accuracy claim is made. The objective is purely the within-RAM redundancy of the bit-to-RAM assignment.*

## Toy configuration

- encoded bits `d_eff` = 20
- address size `a` = 5
- RAM nodes `R` = 4  (`R*a = 20 = d_eff`, so a full partition exists)
- redundancy matrix `C`: synthetic, symmetric, non-negative, seed = 1
- penalty weights: `lambda_bit` = 10.0, `lambda_ram` = 10.0

## QUBO size

- variables (x_{i,r}) = d_eff * R = **80**
- nonzero QUBO terms (dict entries) = **960**
- dropped constant offset (from penalty expansion) = 1200 (a feasible QUBO energy + this offset equals the within-RAM redundancy)

## Solver

- **simulated annealing (dwave-neal)**
- QUBO solution feasible: **True** (constraint violations = 0; one-hot-per-bit ok = True, per-RAM-capacity ok = True)
- QUBO raw energy = -1184.0825 (+offset -> 15.9175)
- per-RAM bit counts (should all be 5): [5, 5, 5, 5]

## RAM groups selected by the QUBO

- RAM 0: bits [2, 9, 12, 15, 18]
- RAM 1: bits [1, 5, 10, 16, 17]
- RAM 2: bits [6, 8, 11, 13, 19]
- RAM 3: bits [0, 3, 4, 7, 14]

## Within-RAM redundancy (the objective; lower is better)

- **QUBO assignment: 15.9175**
- feasible-space local search (reference): 13.8174
- random feasible baseline (n = 100): mean = 19.3998, std = 1.2798, best = 16.6557

## Interpretation

The QUBO produced a **feasible** partition (each bit in exactly one RAM, each RAM holding exactly 5 bits). Its within-RAM redundancy (15.9175) is below the random mean (19.3998), a gap of +3.4824; the feasible-space local search reaches 13.8174. This confirms the QUBO encodes the intended objective and constraints: the solver finds valid assignments that group mutually diverse (low-redundancy) bits into the same RAM.

This is a **structural** result only: it shows the assignment problem can be posed and solved as a QUBO on a tiny instance. It says nothing yet about WiSARD classification accuracy.

## Limitations

- Synthetic redundancy matrix — not derived from any dataset.
- Tiny instance (80 variables); does not test scaling.
- The objective optimizes bit statistics (redundancy), a proxy for, not a measure of, downstream WiSARD accuracy.
- Penalty weights are fixed, not tuned; feasibility depends on them.
- No relevance term (constant under full-use constraints); no subset selection.

## Next recommended step

Replace the synthetic `C` with a redundancy matrix estimated on a small real tabular instance (e.g. a reduced PenDigits with a small thermometer `T`), then train a WiSARD under the QUBO mapping vs. random mappings at the same `R`, `a` and compare test accuracy — the first test of whether better bit grouping translates into better classification. Keep instances small enough for SA and exact verification.

*Generated 2026-07-14. Toy prototype; no dataset, no WiSARD training, `src/qubo_wizard/` untouched.*