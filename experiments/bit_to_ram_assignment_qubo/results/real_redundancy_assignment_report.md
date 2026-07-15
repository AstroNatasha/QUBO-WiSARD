# Bit-to-RAM Assignment on a Real Redundancy Matrix — Step 2 Report

**This is NOT a classifier experiment.** No WiSARD is trained and no classification accuracy is measured. It tests only whether the assignment QUBO can reduce *within-RAM redundancy* on a redundancy matrix estimated from real encoded tabular data, relative to random feasible assignments. No accuracy, classification, quantum-advantage, or hardware claim is made.

## Data and encoding

- dataset actually used: **PenDigits (OpenML)**
- samples used (train subset for fit + redundancy): 4000
- raw feature count: 16
- thermometer resolution T: 5 (uniform, fit on train only)
- d_eff before reduction: 80
- constant (zero-variance) encoded bits: 0 (handled by zeroing their correlations; excluded from the reduced subset)
- redundancy: C[i,k] = |Pearson correlation| between encoded bits, symmetric, zero diagonal, in [0,1]

## Intended full setting vs. executed settings

- **Intended full small-tabular setting:** d_eff = 80, a = 5, R = 16, variables = 1280.
- **Reduced setting:** 40 encoded bits, a = 5, R = 8, variables = 320.
- Executed settings below: FULL, REDUCED.

## Setting: FULL

- d_eff used: 80, a: 5, R: 16
- QUBO variables: **1280**, nonzero QUBO terms: **61440**
- solver: simulated annealing (dwave-neal); SA time: 40.106s; local-search time: 3.208s
- QUBO/SA solution feasible: **True** (violations = 0); per-RAM bit counts (should all be 5): [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]
- SA raw energy = -5736.9725 (+offset 5760 -> 23.0275)

Within-RAM redundancy (the objective; lower is better):

- SA / QUBO: **23.0275**
- feasible-space local search: 13.8947
- random feasible baseline (n=500): mean 29.7931, std 1.8649, best 24.831
- SA beats random mean? **True**; SA beats random best? **True**; local search beats SA? **True**

## Setting: REDUCED

- d_eff used: 40, a: 5, R: 8
- QUBO variables: **320**, nonzero QUBO terms: **7680**
- solver: simulated annealing (dwave-neal); SA time: 6.994s; local-search time: 1.962s
- QUBO/SA solution feasible: **True** (violations = 0); per-RAM bit counts (should all be 5): [5, 5, 5, 5, 5, 5, 5, 5]
- SA raw energy = -2865.6897 (+offset 2880 -> 14.3103)

Within-RAM redundancy (the objective; lower is better):

- SA / QUBO: **14.3103**
- feasible-space local search: 10.0898
- random feasible baseline (n=500): mean 18.3001, std 1.4263, best 15.0862
- SA beats random mean? **True**; SA beats random best? **True**; local search beats SA? **True**

## Interpretation

Across the executed setting(s), the QUBO produced **feasible** partitions and reduced within-RAM redundancy **below the random-feasible mean**. This supports the intended structural conclusion:

> The real-data redundancy matrix contains enough structure for the assignment optimizer to reduce within-RAM redundancy relative to random feasible assignments.

The feasible-space local search typically reaches a lower redundancy than SA on the penalized QUBO, indicating headroom in the SA budget / penalty scaling rather than a limitation of the formulation.

This is a **structural** result only. It says nothing about WiSARD classification accuracy, which is the subject of a later step.

## Limitations

- Redundancy is estimated on a training subset; the objective optimizes bit statistics (|correlation|), a proxy for — not a measure of — downstream classification quality.
- Uniform thermometer only; no Gaussian/quantile encoding, no relevance term, no subset selection.
- Fixed penalty weights; feasibility depends on them and on the SA budget.
- Small/medium instances only; no scaling study and no quantum hardware.

## Next recommended step

Train a WiSARD under the QUBO-optimized bit-to-RAM mapping vs. random mappings at the same R and a on the same small tabular data, and compare **test accuracy** — the first test of whether lower within-RAM redundancy translates into better classification. Keep instances small enough for SA and exact verification.

*Generated 2026-07-14. Total runtime 53.13s. Structural test only; no WiSARD trained, `src/qubo_wizard/` untouched.*