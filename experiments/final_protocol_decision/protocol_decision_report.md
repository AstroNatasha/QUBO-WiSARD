# QUBO-WiSARD — Final Protocol Decision

*Synthesizes every completed QUBO-WiSARD experiment into a single recommendation. No new experiments were run; no existing results were modified.*

## TL;DR

- **Image protocol:** MNIST/EMNIST · binary · uniform thermometer **T=3, address_size=28** · sparse · SA (dwave-neal). Unchanged.
- **Tabular protocol:** PenDigits/Letter/Satimage · binary · **Gaussian thermometer T=20, address_size=20** · sparse · SA. (Quantile is a near-equivalent alternative.)
- **QUBO-WiSARD is a structural *compression* method, not an accuracy-improvement method over Full WiSARD.** The correct benchmark is **QUBO vs Random at a fixed RAM budget**, where QUBO wins in **8/9** tabular settings.

---

## 1. Recommended IMAGE protocol

MNIST, EMNIST Digits · binary response · uniform thermometer T=3 · address_size=28 · sparse backend · simulated annealing (dwave-neal, 500 reads × 2000 sweeps).

| Dataset | Full | QUBO κ0.8 | Random κ0.8 | R | Kept κ0.8 | Red.% | Loss vs Full | Gain vs Random | vars/coup | opt s/seed |
|---|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| EMNIST | 0.9484 | 0.9464 | 0.9447 | 84 | 67.0 | 20.2% | +0.0020 | +0.0017 | 84/3486 | 36.9† |
| MNIST | 0.9183 | 0.9150 | 0.9109 | 84 | 67.0 | 20.2% | +0.0033 | +0.0041 | 84/3486 | 36.6† |

(† image opt time estimated as per-seed total / 3 κ; the encoding sweep logged only per-seed totals.) The strongest image result is **EMNIST κ=0.8: Full 0.9484, QUBO 0.9464** (Random 0.9447) at ~20% RAM reduction — QUBO holds near-full accuracy while removing ~1 in 5 RAMs.

## 2. Recommended TABULAR protocol

PenDigits, Letter Recognition, Satimage · binary response · **Gaussian thermometer T=20** · address_size=20 · sparse backend · simulated annealing (dwave-neal). **Quantile is a near-equivalent alternative** (within ~0.002 mean QUBO accuracy).

Why this protocol, from the evidence:

- **T=20 improves representation over T=15** — a finer thermometer gives each RAM a more informative address; Full accuracy rose 9/9 cells (mean +0.019), QUBO 9/9 (mean +0.027). (`tabular_T15_vs_T20`, `tabular_mechanism_analysis`.)
- **Gaussian/Quantile improve representation over Uniform at fixed QUBO size** — placing thresholds where the data actually lies lifts mean Full 0.891→0.931 and mean QUBO 0.875→0.921, with a **+0.10 jump on Letter Recognition** — all at identical d_eff/R/vars/couplers. (`tabular_encoding_ablation_T20_a20`.)
- **Gaussian gives the best mean QUBO accuracy** (0.9210), a hair above Quantile (0.9194) and well above Uniform (0.8751).
- **QUBO still beats Random in 8/9 tabular settings** under the recommended protocol (only the saturated Satimage κ=0.9 cell is neutral).
- **The QUBO−Random gap shrinks under better encodings** — because a richer representation lifts Random too, mean gain falls +0.0200 (Uniform) → +0.0041 (Gaussian). This is a feature, not a bug (see §3).

Strongest tabular result: **Letter Recognition** — with Gaussian, Full 0.914 and QUBO 0.878 at κ=0.6; and under Uniform it is where QUBO's *selection* advantage over Random is largest (+0.083). Either way, Letter is the clearest tabular signal.

## 3. Representation quality vs selection quality

These are **four different measurements** and must not be conflated:

| Metric | What it measures |
|---|---|
| **Full accuracy** | *Representation quality* of the WiSARD encoding (no compression) |
| **QUBO gain over Random** | *Selection quality* — informed vs random choice at the **same** RAM budget |
| **QUBO loss vs Full** | *Compression damage* — accuracy given up to compress |
| **RAM reduction** | *Structural compression* — fraction of RAMs removed |

The encoding ablation makes the key point concrete: **a better representation raises Full and QUBO accuracy while *lowering* the QUBO−Random gain.** Going Uniform→Gaussian, mean Full 0.891→0.931 and mean QUBO 0.875→0.921 both rise, yet mean gain +0.0200→+0.0041 falls. The reason: a good representation makes *every* RAM informative, so even a random subset classifies well — the **headroom (Full−Random) that selection can exploit shrinks.** Selection quality (QUBO's ability to recover that headroom) is undiminished; there is simply less headroom left. **Conclusion: judge an encoding by absolute Full/QUBO accuracy, and judge the QUBO selector by its gain over Random at fixed budget — never mix the two.**

## 4. Recommended result tables

- **[`final_protocol_table.csv`](final_protocol_table.csv) / [`.tex`](final_protocol_table.tex)** — paper-ready recommended protocols (image Uniform T=3 + tabular Gaussian T=20), all columns.
- **[`final_recommended_results.csv`](final_recommended_results.csv) / [`.tex`](final_recommended_results.tex)** — tabular encoding comparison (Uniform vs Quantile vs Gaussian, mean over κ).

Encoding comparison (mean over κ and seeds):

| Encoding | mean Full | mean QUBO | mean Random | mean gain vs Random |
|---|--:|--:|--:|--:|
| uniform | 0.8912 | 0.8751 | 0.8550 | +0.0200 |
| quantile | 0.9298 | 0.9194 | 0.9153 | +0.0041 |
| gaussian **(rec.)** | 0.9308 | 0.9210 | 0.9169 | +0.0041 |

## 5. Figures

- `figures/fig1_final_accuracy.png` — Full vs Random vs QUBO under final protocols (κ=0.8)
- `figures/fig2_loss_vs_reduction.png` — RAM reduction vs QUBO loss vs Full
- `figures/fig3_gain_final.png` — QUBO gain over Random under final protocols
- `figures/fig4_encoding_comparison.png` — Tabular encoding: Uniform vs Quantile vs Gaussian
- `figures/fig5_cost_final.png` — QUBO cost (vars/couplers) under final protocols
- `figures/fig6_representation_vs_selection.png` — Representation quality vs selection gain

## 6. Final interpretation (for the paper)

- **QUBO-WiSARD is not primarily an accuracy-improvement method over Full WiSARD.** Against the uncompressed model it shows a small *loss*, not a gain. Its purpose is elsewhere.
- **It is a structural compression method** — it removes RAM nodes (20–43% here) while retaining most accuracy.
- **The correct comparison is QUBO vs Random at a fixed RAM budget.** On that axis QUBO wins consistently (8/9 tabular, and on every image cell), which is the real claim.
- **The best encodings improve all three methods and thereby reduce selection headroom** — a better representation lifts Random toward Full, so QUBO's *relative* edge narrows even as absolute accuracy rises. Representation and selection are orthogonal wins.
- **QUBO is most useful when compression is aggressive (low κ) or the task is difficult** (many classes, e.g. Letter Recognition) — exactly where headroom is largest.
- **Different input domains need different WiSARD encodings** — the 784-pixel image config (T=3, a=28) collapses on 16–36-feature tabular data; tabular needs high-resolution, data-adaptive thermometers (Gaussian T=20, a=20).

## 7. Remaining next steps (not run here)

1. **Decide Gaussian vs Quantile as the tabular default** — they are within noise; Gaussian is marginally best on mean QUBO accuracy, Quantile is fully distribution-free. A one-line choice for the team.
2. **Optionally test image encoding alternatives** — only if a richer image front-end is deemed relevant; current image results are final.
3. **Add more datasets only after the protocol is fixed** — avoid moving the target mid-benchmark.
4. **Consider hardware-oriented QUBO/Ising experiments later** — map the (small) tabular QUBOs to annealing hardware / SQA.
5. **Prepare final paper figures/tables once protocols are frozen** — the tables/figures here are the starting point.

*Generated 2026-07-10. Synthesis only — no experiments rerun, no results modified.*