# Encoding Ablation — Statistical Analysis (uniform vs quantile vs gaussian)

*Cost-controlled: T=20, a=20 fixed; d_eff, R and QUBO size identical across encodings (verified per cell). Only threshold placement differs, so any accuracy difference is a representation effect. Paired tests (Wilcoxon + sign + Cohen's d) reuse the paper's methodology; with n=5, two-sided p<0.05 is unreachable — we lead with effect size and seed consistency.*

## Mean accuracy by encoding (over all datasets/κ/seeds)

| Encoding | mean Full | mean QUBO | mean gain vs Random | QUBO beats Random |
|---|--:|--:|--:|:--:|
| uniform | 0.8912 | 0.8751 | +0.0200 | 8/9 |
| quantile | 0.9298 | 0.9194 | +0.0041 | 8/9 |
| gaussian | 0.9308 | 0.9210 | +0.0041 | 8/9 |

## The seven questions

**1. Does quantile/distributive improve Full over uniform?** Mean (uniform − quantile) Full = -0.0387 (so quantile is higher on average). quantile is higher in 3/3 (dataset,κ) cells; differences are small and within n=5 noise — a mild, not decisive, edge.

**2. Does Gaussian improve Full over uniform?** Mean (uniform − gaussian) Full = -0.0396. gaussian is higher in 3/3 (dataset,κ) cells; differences are small and within n=5 noise — a mild, not decisive, edge.

**3. Does any encoding improve QUBO accuracy?** Mean (uniform − quantile) QUBO = -0.0443; (uniform − gaussian) QUBO = -0.0460. QUBO accuracy tracks Full (it selects from the same representation), so the encoding ranking on QUBO mirrors the ranking on Full.

**4. Does any encoding improve QUBO gain over Random?** **No — a better encoding tends to *reduce* the QUBO−Random gain, not increase it.** Mean gains: uniform +0.0200, quantile +0.0041, gaussian +0.0041 (largest under uniform). Strikingly, **uniform — the *worst* encoding for absolute accuracy — has the *largest* QUBO−Random gap**. This is the representation-vs-selection mechanism in its sharpest form: the poorer uniform representation leaves a large headroom (Full−Random) for selection to exploit, so QUBO's edge over Random looks big; the richer quantile/gaussian representations lift Random close to Full, shrinking that headroom and hence the gap — while delivering higher absolute accuracy for every method. Gain over Random is therefore the wrong axis on which to choose an encoding; absolute Full/QUBO accuracy is the right one.

**5. Are differences representation-quality, not QUBO size?** **Yes, by construction.** Every cell has identical d_eff, R, QUBO variables and couplers (see per-cell `meta.json`); the solver, utility and redundancy are unchanged. Any accuracy difference can only come from where the thresholds sit — i.e. representation quality, not problem size or optimization effort.

**6. Recommended default tabular encoding.** **gaussian** gives the highest mean QUBO accuracy (spread 0.0460); recommend it as the default tabular encoding.

**7. Is the extra implementation complexity justified?** Yes — an encoding shows a non-trivial mean shift (0.0460) at no extra QUBO cost, so the modest implementation complexity is justified.

## QUBO vs Random within each encoding

| Encoding | Dataset | κ | mean Δ (Q−R) | W/L | d | sign p₁ₛ |
|---|---|--:|--:|:--:|--:|--:|
| uniform | PenDigits | 0.6 | +0.0057 | 4/1 | +0.55 | 0.188 |
| uniform | PenDigits | 0.8 | +0.0045 | 5/0 | +1.26 | 0.031 |
| uniform | PenDigits | 0.9 | +0.0017 | 5/0 | +1.93 | 0.031 |
| uniform | LetterRecognition | 0.6 | +0.0828 | 5/0 | +4.46 | 0.031 |
| uniform | LetterRecognition | 0.8 | +0.0469 | 5/0 | +2.57 | 0.031 |
| uniform | LetterRecognition | 0.9 | +0.0248 | 5/0 | +4.56 | 0.031 |
| uniform | Satimage | 0.6 | +0.0144 | 5/0 | +1.57 | 0.031 |
| uniform | Satimage | 0.8 | +0.0067 | 4/1 | +0.70 | 0.188 |
| uniform | Satimage | 0.9 | -0.0072 | 2/2 | -0.46 | 0.688 |
| quantile | PenDigits | 0.6 | +0.0037 | 3/2 | +0.66 | 0.500 |
| quantile | PenDigits | 0.8 | +0.0020 | 4/1 | +0.73 | 0.188 |
| quantile | PenDigits | 0.9 | -0.0006 | 1/3 | -0.70 | 0.938 |
| quantile | LetterRecognition | 0.6 | +0.0128 | 5/0 | +1.81 | 0.031 |
| quantile | LetterRecognition | 0.8 | +0.0053 | 3/2 | +0.96 | 0.500 |
| quantile | LetterRecognition | 0.9 | +0.0029 | 5/0 | +0.75 | 0.031 |
| quantile | Satimage | 0.6 | +0.0045 | 3/2 | +0.50 | 0.500 |
| quantile | Satimage | 0.8 | +0.0041 | 4/1 | +0.95 | 0.188 |
| quantile | Satimage | 0.9 | +0.0018 | 3/2 | +0.39 | 0.500 |
| gaussian | PenDigits | 0.6 | +0.0012 | 4/1 | +0.17 | 0.188 |
| gaussian | PenDigits | 0.8 | +0.0004 | 2/3 | +0.12 | 0.812 |
| gaussian | PenDigits | 0.9 | +0.0003 | 1/4 | +0.12 | 0.969 |
| gaussian | LetterRecognition | 0.6 | +0.0153 | 5/0 | +2.22 | 0.031 |
| gaussian | LetterRecognition | 0.8 | +0.0086 | 4/0 | +1.58 | 0.062 |
| gaussian | LetterRecognition | 0.9 | +0.0048 | 5/0 | +1.70 | 0.031 |
| gaussian | Satimage | 0.6 | +0.0021 | 2/2 | +0.33 | 0.688 |
| gaussian | Satimage | 0.8 | +0.0047 | 5/0 | +1.80 | 0.031 |
| gaussian | Satimage | 0.9 | -0.0003 | 3/2 | -0.12 | 0.500 |

Full cross-encoding paired tests (Full/Random/QUBO, all pairs) are in `statistical_tests.csv`.

*Generated 2026-07-10. No experiments rerun; no results modified.*