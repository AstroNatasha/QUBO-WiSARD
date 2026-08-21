# Encoding Extension Plan — Thermometer Variants

**Status:** design note only. **Nothing is implemented here.** This is a plan for
adding and fairly comparing three thermometer encodings, in response to
Priscila's question #1 (should we test Gaussian / distributive thermometers?).

The current pipeline already implements a **uniform thermometer** in
[`experiments/run_encoding_experiment.py`](../run_encoding_experiment.py): each
scalar `p` becomes `T` ordered bits, `bit_i = 1 ⇔ p > τ_i`, with **equally
spaced** thresholds `τ_i = τ_base + i·(1−τ_base)/T`. The two proposed variants
change only *where the thresholds sit* — not how many bits there are.

---

## 0. The key invariant

All three encodings emit **exactly `T` bits per feature**. Therefore:

    d_eff = n_features · T            (unchanged across encodings)
    R     = ⌊ d_eff / a ⌋            (unchanged)
    QUBO vars/class    = R           (unchanged)
    QUBO couplers/class = R(R−1)/2   (unchanged)

**The encoding choice does not move any structural/feasibility number.** It moves
the *content* of the bits — which addresses get populated during training, and
hence the utility vector `U`, the redundancy matrix `R_{r,s}`, and ultimately
accuracy. This is what makes a fair comparison clean: dimensionality, RAM count,
and QUBO size are held fixed by construction, so any accuracy difference is
attributable to threshold placement alone.

---

## 1. Uniform thermometer (baseline, already implemented)

**Input transformation.** Thresholds equally spaced over the feature range
(currently `[τ_base, 1]`). Per feature: `bit_i = 1 ⇔ p > τ_i`,
`τ_i = τ_base + i·(1−τ_base)/T`. Assumes inputs already scaled to `[0,1]`.

| Effect | |
|---|---|
| Dimensionality | `n_features · T` |
| RAM count | `⌊d_eff/a⌋` |
| QUBO size | `R` vars, `R(R−1)/2` couplers |

**Weakness on tabular data:** equal spacing wastes bits on sparsely-populated
regions of a skewed feature and under-resolves dense regions. Many thermometer
bits can be almost-always-0 or almost-always-1, producing low-entropy RAM
addresses (weak `U`, inflated redundancy).

---

## 2. Gaussian thermometer

**Input transformation.** Fit a Gaussian to each feature on the **training set**
(`μ_f`, `σ_f`), then place the `T` thresholds at Gaussian quantiles:
`τ_i = μ_f + σ_f · Φ⁻¹((i+1)/(T+1))`, `i = 0..T−1`, where `Φ⁻¹` is the standard
normal inverse-CDF. Thresholds **concentrate near the mean** and spread out in the
tails, matching where a roughly-normal feature actually has resolution. Per
feature still `bit_i = 1 ⇔ p > τ_i`.

| Effect | |
|---|---|
| Input transformation | per-feature `(μ,σ)` fit on train; thresholds at normal quantiles |
| Dimensionality | **`n_features · T` — unchanged** |
| RAM count | **`⌊d_eff/a⌋` — unchanged** |
| QUBO size | **unchanged** (`R` vars, `R(R−1)/2` couplers) |
| Expected qualitative effect | better bit balance for bell-shaped features; higher address entropy ⇒ more informative `U`, potentially higher accuracy at the same QUBO cost |

**Parameters to persist:** `(μ_f, σ_f)` per feature, fit on train, frozen for
val/test (avoid leakage).

---

## 3. Distributive thermometer

**Input transformation.** Distribution-free: place thresholds at the **empirical
quantiles** of each training feature (equal-frequency / equi-populated binning):
`τ_i = quantile_f((i+1)/(T+1))`. By construction each bit fires on ~`1/(T+1)` of
the data, so every thermometer bit is **balanced** regardless of the feature's
shape (skewed, multimodal, heavy-tailed). Per feature `bit_i = 1 ⇔ p > τ_i`.

| Effect | |
|---|---|
| Input transformation | per-feature empirical quantiles on train; thresholds = data quantiles |
| Dimensionality | **`n_features · T` — unchanged** |
| RAM count | **`⌊d_eff/a⌋` — unchanged** |
| QUBO size | **unchanged** |
| Expected qualitative effect | maximal per-bit entropy (each bit ~50/50 over its threshold), robust to non-Gaussian features; usually the safest default for heterogeneous tabular columns |

**Parameters to persist:** the `T` quantile thresholds per feature, fit on train,
frozen for val/test.

**Gaussian vs distributive:** Gaussian is parametric (2 numbers/feature, smooth,
assumes near-normality); distributive is non-parametric (`T` numbers/feature,
adapts to any shape). On tabular data with mixed column distributions,
distributive is expected to be the stronger default; Gaussian is a lighter-weight
middle ground between uniform and distributive.

---

## 4. Implementation sketch (when approved)

Add an `encoding` selector alongside the existing `T` sweep — **do not** fork the
pipeline:

- Introduce a small `encode(X_train, X, T, method)` function returning the `T`-bit
  expansion, with `method ∈ {"uniform", "gaussian", "distributive"}`. Thresholds
  are **fit on `X_train` only** and reused for val/test.
- The rest of the pipeline (WiSARD `fit`, activation tensor, utility, redundancy,
  QUBO build, solve, sparse inference) is untouched — it already consumes a binary
  `uint8` matrix and is agnostic to how the bits were produced.
- Add `encoding` as a column in the results CSVs and as a sweep axis, exactly like
  `response ∈ {count, binary}` is today.

No change to [`src/qubo_wizard/`](../../src/qubo_wizard/) is required — this is a
front-end preprocessing addition only.

---

## 5. A fair comparison experiment

Hold **everything structural fixed** and vary only the encoding:

- **Fixed:** dataset, `T`, `address_size`, seeds (5), `κ ∈ {0.6, 0.8, 0.9}`, QUBO
  weights (`α=3.0, β=0.2, λ=1.5`), solver settings (`num_reads=500,
  num_sweeps=2000`), response function. Because `d_eff`, `R`, and QUBO size are
  identical across encodings (Section 0), **per-QUBO solve cost is also identical**
  — the comparison is not confounded by cost.
- **Varied:** `encoding ∈ {uniform, gaussian, distributive}`.
- **Design:** run on the recommended tabular datasets from the
  [feasibility study](../tabular_feasibility/report.md) (start with PenDigits,
  Letter Recognition, Satimage) at the recommended `T=15–20, a=20`. This is a
  3-encoding × 3-dataset × 5-seed × 3-κ grid.
- **Metrics per cell:** baseline WiSARD accuracy (pre-QUBO), QUBO accuracy at each
  `κ`, QUBO-vs-baseline delta, and **address-entropy / bit-balance diagnostics**
  (mean fraction of 1-bits per thermometer position) — the latter directly tests
  the hypothesis that Gaussian/distributive produce better-balanced bits.
- **Primary question:** does adaptive threshold placement improve QUBO accuracy at
  fixed structural cost? Since cost is constant across encodings, any win is
  "free," which is exactly the case Priscila is asking us to check.

**Recommendation:** implement the shared `encode()` selector first, validate that
`method="uniform"` reproduces the current results bit-for-bit (regression guard),
then add Gaussian and distributive. Test on tabular data, not images.
