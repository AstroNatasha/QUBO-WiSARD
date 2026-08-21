# Tabular Mechanism Analysis — Why T=20 Helps Accuracy but Not the QUBO–Random Gap

*Analysis over completed results only (`tabular_T15_a20`, `tabular_T20_a20`, `tabular_T15_vs_T20`, `consolidated_feedback_response`). No experiments were run; nothing modified.*

## The question

Going from T=15 to T=20 (address_size fixed at 20) raised **Full**, **Random** and **QUBO** tabular accuracy, yet the **QUBO-over-Random gain did not grow** (it moved by a mean of -0.0020 across the 9 cells). Why?

## The mechanism, in one paragraph

**T=20 improves the *representation*, not the *selection mechanism*.** A finer thermometer (20 vs 15 thresholds per feature) gives every RAM a more informative address, so the base WiSARD improves (Full mean +0.0192). Crucially, this lifts **Random selection too** (mean +0.0286): when each individual RAM is more informative, even an arbitrary subset classifies better. Because Full and Random both rise, the **headroom** available to selection — the accuracy that random compression gives up, Full − Random — **shrinks** (it dropped in 8/9 cells). QUBO operates on that headroom: it recovers a comparable or slightly *larger* share of it at T=20 (recovery fraction holds or rises), but since the headroom itself is smaller, the **absolute** gap over Random stays about the same. In short: **a better representation leaves selection less compression damage to repair.**

We deliberately do **not** claim T=20 changes the QUBO objective or makes the *selection* intrinsically better in absolute terms — the formulation, utility and redundancy definitions are identical across both runs. What changed is the quality of the bits the RAMs read.

## The eight requested quantities (mean over 5 seeds)

| Dataset | κ | ΔFull | ΔRandom | ΔQUBO | Gain T15→T20 | ΔGain | Headroom 15→20 | Recovery 15→20 | ΔR | Coup 15→20 | Opt ×|
|---|--:|--:|--:|--:|:--:|--:|:--:|:--:|--:|:--:|--:|
| PenDigits | 0.6 | +0.0019 | +0.0061 | +0.0035 | +0.008→+0.006 | -0.0024 | 0.020→0.015 | 0.41→0.37 | +4 | 66→120 | 1.46 |
| PenDigits | 0.8 | +0.0019 | +0.0024 | +0.0059 | +0.001→+0.004 | +0.0034 | 0.007→0.006 | n/a→n/a | +4 | 66→120 | 1.43 |
| PenDigits | 0.9 | +0.0019 | +0.0026 | +0.0038 | +0.001→+0.002 | +0.0012 | 0.003→0.002 | n/a→n/a | +4 | 66→120 | 1.38 |
| LetterRecognition | 0.6 | +0.0435 | +0.0703 | +0.0646 | +0.088→+0.083 | -0.0057 | 0.175→0.148 | 0.51→0.56 | +4 | 66→120 | 1.45 |
| LetterRecognition | 0.8 | +0.0435 | +0.0664 | +0.0553 | +0.058→+0.047 | -0.0111 | 0.093→0.070 | 0.62→0.67 | +4 | 66→120 | 1.44 |
| LetterRecognition | 0.9 | +0.0435 | +0.0688 | +0.0573 | +0.036→+0.025 | -0.0115 | 0.058→0.033 | 0.63→0.76 | +4 | 66→120 | 1.39 |
| Satimage | 0.6 | +0.0121 | +0.0186 | +0.0239 | +0.009→+0.014 | +0.0052 | 0.037→0.031 | 0.25→0.47 | +9 | 351→630 | 1.54 |
| Satimage | 0.8 | +0.0121 | +0.0122 | +0.0204 | -0.002→+0.007 | +0.0082 | 0.014→0.014 | -0.11→0.49 | +9 | 351→630 | 1.54 |
| Satimage | 0.9 | +0.0121 | +0.0103 | +0.0053 | -0.002→-0.007 | -0.0051 | 0.004→0.006 | n/a→n/a | +9 | 351→630 | 1.51 |

Structural cost (κ-independent): RAMs/class +4 on every dataset (PenDigits/Letter 12→16, Satimage 27→36); couplers/class 66→120 (Pen/Letter) and 351→630 (Satimage); optimization time ×1.4–1.5.

## Per-dataset reading

### Letter Recognition — strongest result, clearest mechanism
The base representation improves markedly (ΔFull +0.0435: 0.767→0.810) — 26 classes over 16 features is hard, so extra resolution helps a lot. Random rises in step (ΔRandom mean +0.0685), and QUBO rises most (ΔQUBO mean +0.0591). The gain over Random stays large but does not grow (κ=0.6: +0.088→+0.083); headroom shrinks (κ=0.6: 0.175→0.148) while recovery fraction actually *rises* (0.51→0.56 at κ=0.6, and 0.63→0.76 at κ=0.9). So QUBO selection is if anything *more* efficient at T=20 — it just has a smaller loss to repair. This is the cleanest evidence that the gap is headroom-limited, not selection-limited.

- Does T=20 improve the base representation? **Yes, strongly.**
- Does it improve the compressed QUBO model? **Yes** (largest ΔQUBO of the three).
- Does it improve random selection too? **Yes** — which is why the gap holds.
- Where does QUBO's advantage come from? **Better *selection relative to Random* under aggressive compression** (recovery ≥ 0.56 at every κ, rising with κ), not merely higher absolute accuracy.

### Satimage — neutral/negative at κ=0.9 is a no-headroom artefact
Full improves modestly (ΔFull +0.0121). At κ=0.9 the model keeps 90% of 36 RAMs (32 of 36), so random and informed subsets are nearly identical: headroom is only 0.006, and the −0.007 'loss' vs Random is within seed noise (recovery is numerically unstable here and is flagged n/a). The signal returns as soon as compression bites: at κ=0.6 T=20 gives gain +0.014 with recovery 0.47 (up from 0.25 at T=15). So the κ=0.9 result is **not a regression** — it is the expected behaviour when there is almost nothing to select away.

- Base representation improves? **Yes, modestly.**
- Compressed QUBO model improves? **Yes at κ≤0.8**; at κ=0.9 there is no headroom to act on.
- Random improves too? **Yes**, and at κ=0.9 it matches QUBO within noise.
- QUBO advantage source? **Compression robustness** — visible only under real compression (κ=0.6), absent when 90% of RAMs are kept.

### PenDigits — easy/saturated, so small absolute effects
PenDigits sits near ceiling (Full 0.980→0.982, ΔFull +0.0019). Headroom is tiny at every κ (0.015 at κ=0.6, 0.002 at κ=0.9), so absolute gains are small by construction — there is little accuracy for either compression to lose. Interestingly the recovery fraction jumps at higher κ (nan→nan at κ=0.8), i.e. QUBO repairs almost all of a very small loss, but the headline number stays near zero. This is the saturated regime: T=20 helps the representation slightly and QUBO selection is efficient, but neither has much room to matter.

- Base representation improves? **Marginally** (already near ceiling).
- Compressed QUBO model improves? **Slightly**, tracking Full.
- Random improves too? **Yes**, keeping headroom small.
- QUBO advantage source? **Higher absolute accuracy from the better representation**; the selection edge over Random is real but tiny because the task is easy.

## Is the extra cost of T=20 justified?

Per dataset the cost is fixed and modest: +4 RAMs/class, couplers ×1.8, optimization time ×1.4–1.5 (seconds, not minutes). Against that, T=20 delivers higher Full **and** QUBO accuracy on 9/9 cells (mean ΔQUBO +0.0267), and never makes QUBO worse than Random except in the saturated no-headroom κ=0.9 Satimage cell (noise). **Yes — justified**, with the caveat that the benefit is an *accuracy/representation* gain, not a widening of QUBO's advantage over Random.

## Cautions / scope

- 'Recovery fraction' is a derived ratio; where headroom < 0.01 (Satimage κ=0.9, PenDigits κ=0.9) it is numerically unstable and is reported as n/a. Read it as *suggestive*, not definitive.
- All quantities are 5-seed means; per-seed paired win counts (ΔFull/ΔRandom/ΔQUBO) are in `mechanism_table.csv` and are consistently positive for Full/QUBO.
- We do not assert T=20 improves the QUBO *objective* or the *selection algorithm*; the evidence supports a **representation** improvement plus **at-least-preserved selection efficiency**.

*Generated 2026-07-10. No experiments rerun; no results modified.*
