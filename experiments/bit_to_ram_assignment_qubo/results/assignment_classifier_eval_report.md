# Bit-to-RAM Assignment — First Classifier Sanity Check (Step 3)

**This is the FIRST classifier sanity check for the bit-to-RAM assignment idea.** It trains a minimal binary-response WiSARD under different bit-to-RAM mappings and compares test accuracy. It does not claim general WiSARD improvement, quantum advantage, or hardware feasibility.

## Setup

- dataset used: **PenDigits (OpenML)** (16 raw features, 23 mappings evaluated in total)
- split (stratified, seed 42): train 7034 / validation 1759 / test 2199. Encoder and redundancy fit on train only; accuracy reported on test. Validation is held out but not used by this method (there is no post-training selection step).
- encoding: uniform thermometer T=5; d_eff=80; constant bits=0
- WiSARD: **binary response** (no count, no bleaching), one discriminator per class, address_size a=5, R=16 RAMs, identical mapping across classes
- all mappings use the same split, encoding, R, a, and inference rule

## Mapping strategies

| Strategy | n | acc mean | acc std | acc best | acc worst | redundancy | feasible | acc > rand mean | acc > rand best |
|---|--:|--:|--:|--:|--:|--:|:--:|:--:|:--:|
| Random | 20 | 0.7204 | 0.0311 | 0.7722 | 0.6489 | 29.2898 (best 26.2052) | all |  |  |
| SA-QUBO | 1 | 0.7035 | 0.0 | 0.7035 | 0.7035 | 24.7062 | True | False | False |
| LocalSearch | 1 | 0.7299 | 0.0 | 0.7299 | 0.7299 | 13.9378 | True | True | False |
| Greedy | 1 | 0.7012 | 0.0 | 0.7012 | 0.7012 | 22.1295 | True | False | False |

- **Random mapping distribution size:** 20 mappings.
- SA solve time: 17.5s; local-search time: 3.8s; total runtime: 21.7s.
- Correlation between within-RAM redundancy and accuracy across all 23 evaluated mappings: **-0.063** (negative would mean lower redundancy tends to co-occur with higher accuracy).

## Interpretation (cautious)

- The QUBO / local-search assignments achieve **lower within-RAM redundancy** than the random-mapping mean, so the assignment optimizer improves the structural redundancy objective (consistent with Step 2).
- In this first classifier test, the QUBO mapping **does not improve** accuracy relative to the random-mapping distribution in this setting.
- Lower within-RAM redundancy shows **no clear** relationship with accuracy in this setting (corr -0.063); redundancy is at best a weak proxy for classification quality here.

All conclusions are limited to this single small-tabular setting, one dataset, and few mappings.

## Limitations

- One dataset (PenDigits), one small setting (T=5, d_eff=80, a=5, R=16).
- The redundancy objective optimizes bit statistics, a proxy for — not a measure of — accuracy; the two need not align.
- Small random-mapping sample; single SA/LS/greedy mapping each.
- Uniform thermometer only; no relevance term; no subset selection; classical SA only; no quantum hardware.

## Next recommended step

If lower redundancy does not clearly help accuracy, revisit the objective (e.g. a class-aware relevance/redundancy term, or a direct accuracy-guided criterion) before scaling up. If it does help, repeat across more seeds, more tabular datasets, and additional (T, a, R) settings to test robustness. Keep instances small enough for SA and exact verification.

*Generated 2026-07-14. First classifier sanity check; classical SA only; `src/qubo_wizard/` untouched; no quantum-advantage or general-superiority claim.*