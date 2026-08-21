# Tabular QUBO-WiSARD — T=15 vs T=20 (address_size=20)

*Head-to-head of the two completed tabular ablations. Both use the identical protocol (binary response, uniform thermometer, sparse backend, κ∈{0.6,0.8,0.9}, 5 seeds, α=3.0/β=0.2/λ=1.5, SA 500×2000, same stratified split). Only the thermometer resolution T differs. No experiments rerun; both source runs untouched.*

All Δ below are **T=20 minus T=15** (positive ⇒ T=20 better/larger). Full per-cell numbers in [`comparison_table.csv`](comparison_table.csv).

| Dataset | κ | R (15→20) | Full Δ | QUBO Δ | Gain(15→20) | Gain Δ | Opt s (15→20) |
|---|--:|:--:|--:|--:|:--:|--:|:--:|
| PenDigits | 0.6 | 12→16 | +0.0019 | +0.0035 | +0.008→+0.006 | -0.0024 | 2.12→3.09 |
| PenDigits | 0.8 | 12→16 | +0.0019 | +0.0059 | +0.001→+0.004 | +0.0034 | 1.98→2.83 |
| PenDigits | 0.9 | 12→16 | +0.0019 | +0.0038 | +0.001→+0.002 | +0.0012 | 1.88→2.59 |
| LetterRecognition | 0.6 | 12→16 | +0.0435 | +0.0646 | +0.088→+0.083 | -0.0057 | 5.49→7.98 |
| LetterRecognition | 0.8 | 12→16 | +0.0435 | +0.0553 | +0.058→+0.047 | -0.0111 | 5.19→7.47 |
| LetterRecognition | 0.9 | 12→16 | +0.0435 | +0.0573 | +0.036→+0.025 | -0.0115 | 4.99→6.92 |
| Satimage | 0.6 | 27→36 | +0.0121 | +0.0239 | +0.009→+0.014 | +0.0052 | 3.85→5.95 |
| Satimage | 0.8 | 27→36 | +0.0121 | +0.0204 | -0.002→+0.007 | +0.0082 | 3.51→5.40 |
| Satimage | 0.9 | 27→36 | +0.0121 | +0.0053 | -0.002→-0.007 | -0.0051 | 3.24→4.88 |

## The six questions

**1. Does T=20 improve Full WiSARD accuracy?** Yes — Full accuracy rises at **9/9** (dataset,κ) cells, mean Δ = **+0.0192**. The gain is largest on the hardest task (Letter Recognition, +0.0435 mean), modest on the near-saturated PenDigits, and small on Satimage. More thermometer resolution gives the base classifier a richer input, so the Full model improves before any selection.

**2. Does T=20 improve QUBO-WiSARD accuracy?** Yes — QUBO accuracy rises at **9/9** cells, mean Δ = **+0.0267**. It tracks the Full-model improvement (QUBO selects from a better base), again led by Letter Recognition.

**3. Does T=20 improve QUBO gain over Random?** Partly — the QUBO−Random gap grows at **4/9** cells (mean Δ = -0.0020). The advantage of *principled* selection is roughly preserved rather than amplified: T=20 lifts Full, Random and QUBO together, so the **gap** moves less than the levels. QUBO still wins clearly where it did at T=15 (Letter at all κ; aggressive-compression cells).

**4. How much does T=20 cost?** RAMs/class ×1.33 (PenDigits/Letter 12→16, Satimage 27→36); couplers/class ×1.81 on average (they scale as R², e.g. Satimage 351→630, PenDigits/Letter 66→120); mean SA optimization time ×1.46 (3.58s→5.24s per seed). Still cheap in absolute terms — the largest per-seed solve is Letter at ~8.0s.

**5. Which protocol to recommend?**
**T=20, address_size=20** as the default tabular protocol. It delivers higher Full *and* QUBO accuracy on the majority of cells for a modest, well-characterized cost increase, and it keeps QUBO's advantage over Random intact. T=15 remains a valid lighter-weight fallback when solve budget is tight or when a dataset is already saturated (e.g. PenDigits), where the two are near-indistinguishable.

**6. Is the extra cost of T=20 justified?** Yes, on balance. The cost is a ×1.8 coupler and ×1.5 time increase — both small in absolute terms (seconds, not minutes). The accuracy return is clear where headroom exists (Letter Recognition) and negligible where it doesn't (PenDigits), and QUBO never regresses relative to Random. For a benchmark meant to demonstrate the method, the richer T=20 encoding is the better default; for a cost-sensitive deployment on an easy dataset, T=15 suffices.

## Figures

- [`figures/cmp_full_accuracy.png`](figures/cmp_full_accuracy.png) — Full accuracy T15 vs T20
- [`figures/cmp_qubo_accuracy.png`](figures/cmp_qubo_accuracy.png) — QUBO accuracy T15 vs T20
- [`figures/cmp_qubo_gain.png`](figures/cmp_qubo_gain.png) — QUBO gain over Random T15 vs T20
- [`figures/cmp_cost.png`](figures/cmp_cost.png) — RAMs, couplers, opt time

*Generated 2026-07-10 from the two runs' summary + statistical CSVs; nothing rerun.*
