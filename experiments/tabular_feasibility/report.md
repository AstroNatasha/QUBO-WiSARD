# Tabular WiSARD Feasibility Study

**Status:** dry-run / structural analysis only. **No experiments were run, no
datasets were loaded, and no existing MNIST/EMNIST results were touched.**

This study responds to Leandro Santiago's methodological note: the image
protocol (`thermometer T=3`, `address_size=28`) must **not** be forced onto
low-dimensional tabular datasets. Below we quantify *why* it collapses and derive
feasible WiSARD configurations for the candidate tabular benchmarks.

Companion artifacts (same directory):

- [`feasibility_table.csv`](feasibility_table.csv) — full 6 datasets × 9 configs grid;
- [`feasibility_table.tex`](feasibility_table.tex) — same table, LaTeX;
- [`generate_feasibility.py`](generate_feasibility.py) — reproducible generator.

---

## 1. Structural relations

Everything here follows from two files already in the repo and needs no
experiment to compute:

- WiSARD RAM count — [`src/qubo_wizard/wisard.py`](../../src/qubo_wizard/wisard.py):
  the input permutation is reshaped into `⌊d_eff / a⌋` tuples of `a` bits, and
  leftover bits are discarded (`usable = (input_size // address_size) * address_size`).
- QUBO size — [`src/qubo_wizard/qubo.py`](../../src/qubo_wizard/qubo.py):
  `build_qubo_matrix` puts one diagonal term per RAM and one off-diagonal
  (redundancy) term for **every** pair `r < s`. The per-class QUBO is therefore a
  complete graph on `R` nodes.

| Quantity | Formula |
|---|---|
| Effective binary dimensionality | `d_eff = n_features · T` |
| RAMs per class `R` (= `n_rams`) | `R = ⌊ d_eff / address_size ⌋` |
| Total RAMs | `R_tot = R · n_classes` |
| QUBO variables per class | `R` (one binary var per RAM) |
| QUBO couplers per class | `R·(R−1)/2` (fully connected) |

The thermometer front-end matches the one already used in the encoding
experiment ([`experiments/run_encoding_experiment.py`](../run_encoding_experiment.py)):
each scalar feature becomes `T` ordered threshold bits, so a raw feature vector
of width `n_features` expands to `n_features · T` bits before the RAM mapping.

**Feasibility rule of thumb (applied to `R`):**

| `R` | Verdict |
|---|---|
| `R < 5` | degenerate / not useful |
| `5 ≤ R < 15` | weak but possible |
| `15 ≤ R ≤ 100` | useful range |
| `100 < R ≤ 150` | useful, upper end |
| `R > 150` | potentially expensive — flag for review |

The QUBO is a *selection* problem: choose a discriminative subset of `R` RAMs.
When `R` is tiny there is nothing to select — with `κ ∈ {0.6, 0.8, 0.9}` the
cardinality target `k = ⌊κR⌋` degenerates (e.g. `R=1 ⇒ k=0 or 1`), the redundancy
graph has almost no edges, and the QUBO cannot express a meaningful compression
trade-off. That is what "degenerate" means here.

---

## 2. Why `T=3, address_size=28` collapses on tabular data

The image config was designed for a **784-pixel** input. Tabular datasets have
**16–64 raw features** — one to two orders of magnitude smaller. Forcing `T=3,
a=28` gives `d_eff = 3·n_features`, then divides by 28:

| Dataset | features | `d_eff = 3·feat` | `R = ⌊d_eff/28⌋` | Verdict |
|---|---:|---:|---:|---|
| Letter Recognition | 16 | 48 | **1** | degenerate |
| PenDigits | 16 | 48 | **1** | degenerate |
| Vehicle | 18 | 54 | **1** | degenerate |
| Image Segmentation | 19 | 57 | **2** | degenerate |
| Satimage | 36 | 108 | **3** | degenerate |
| OptDigits | 64 | 192 | **6** | weak |

Five of six datasets collapse to `R ≤ 3` — a **single-digit RAM count**, below the
degeneracy threshold. With `R=1` there is exactly one binary variable and the
QUBO is trivial; the WiSARD/QUBO machinery has nothing to optimize. Two
compounding effects cause this:

1. **Low resolution.** `T=3` yields only 3 bits per feature, so `d_eff` never
   grows large enough to fill many RAMs.
2. **Oversized address.** `a=28` was chosen so that `784/28 = 28` RAMs *and* so
   that each RAM reads a large receptive field of an image. On a 16–64-bit input,
   `a=28` means a single RAM would consume the entire (or more than the entire)
   binary vector — there simply are not 28 bits to give each of several RAMs.

We already see a preview of this in the repo's own results: the sklearn `digits`
pipeline ([`results/csv/exp04_digits_pipeline_*.csv`](../../results/csv/))
uses a 64-bit input at `a=10` and lands at `R=6` — right at the weak/degenerate
boundary, and its QUBO solve is trivially fast (0.82 s vs 27.9 s for EMNIST).
That is the tabular regime in miniature.

**Conclusion:** `T=3, a=28` is an image-specific operating point. Re-using it on
tabular data does not just lower accuracy — it makes the QUBO structurally empty,
so any "tabular result" produced under it would be meaningless.

---

## 3. Why larger thermometer resolution `T = 10–20` is appropriate

The only lever that raises `d_eff` on a fixed-width tabular input is `T`. A
tabular feature is a *continuous or ordinal scalar*; a 3-bit thermometer throws
away almost all of its resolution. Increasing `T`:

- **restores information** — `T` thresholds approximate the feature's value with
  `log2(T+1)` bits of ordinal resolution instead of ~1.6 bits at `T=3`;
- **grows `d_eff` linearly** — `d_eff = n_features · T`, so moving `T=3 → 20`
  multiplies the binary width by ~6.7×, which is exactly what is needed to
  populate a non-degenerate RAM bank;
- **matches WiSARD practice** — thermometer/unary encodings with `T` in the tens
  are standard for non-image WiSARD inputs, because each RAM tuple then samples a
  mixture of thresholds across several features rather than one coarse bit.

At `T ∈ {10, 15, 20}` even the smallest datasets (Vehicle, 18 features) reach
`d_eff ∈ {180, 270, 360}`, which is enough to fill `R ≈ 9–36` RAMs at the address
sizes considered — squarely in the weak-to-useful band.

---

## 4. Why `address_size ≈ 20` is being considered (Leandro's feedback)

`address_size` trades RAM count against per-RAM capacity:

- **Small `a`** (e.g. 10) → **more RAMs** (`R = d_eff/a` larger), so a *larger*
  QUBO with more selection freedom, but each RAM sees only `2^10 = 1024`
  addresses and generalizes coarsely.
- **Large `a`** (e.g. 20) → **fewer RAMs** but each is a richer pattern detector
  over `2^20 ≈ 10^6` addresses.

Leandro's suggestion of `a ≈ 20` is a deliberate middle ground for tabular data:
it keeps each RAM expressive while — *combined with `T ≈ 15–20`* — still leaving
enough RAMs (`R = n_features·T / 20`) for a non-trivial QUBO. Concretely, at
`T=20, a=20` every candidate dataset lands at `R ∈ [16, 64]`, i.e. inside the
useful range, with a QUBO couplers/class between 120 and ~2000 — large enough to
matter, small enough to solve cheaply. Note the sample-size caveat: `2^20`
addresses per RAM vastly exceeds the training set (≤ 20k samples), so the sparse
backend is essential (it stores only observed addresses) — which the repo already
implements.

---

## 5. Feasibility results across the candidate grid

RAMs per class `R` for every dataset × configuration (full numbers, including
`d_eff`, total RAMs, and couplers, are in
[`feasibility_table.csv`](feasibility_table.csv)):

| Dataset | feat | C | T10 a10 | a15 | a20 | T15 a10 | a15 | a20 | T20 a10 | a15 | a20 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Letter Recognition | 16 | 26 | 16 | 10 | 8 | 24 | 16 | 12 | 32 | 21 | **16** |
| PenDigits | 16 | 10 | 16 | 10 | 8 | 24 | 16 | 12 | 32 | 21 | **16** |
| Satimage | 36 | 6 | 36 | 24 | 18 | 54 | 36 | 27 | 72 | 48 | **36** |
| Image Segmentation | 19 | 7 | 19 | 12 | 9 | 28 | 19 | 14 | 38 | 25 | **19** |
| Vehicle | 18 | 4 | 18 | 12 | 9 | 27 | 18 | 13 | 36 | 24 | **18** |
| OptDigits | 64 | 10 | 64 | 42 | 32 | 96 | 64 | 48 | 128 | 85 | **64** |

Reading the grid:

- **No configuration in the 3×3 tabular grid is degenerate** — the smallest value
  is `R=8` (weak). This is the whole point: even the most conservative tabular
  config (`T=10, a=20`) beats every cell of the image config.
- **`a=20` at `T=10` is often only "weak"** (`R=8–9` for the 16–19 feature
  datasets). Raising `T` to 20 restores `R` to the useful band. This is why the
  recommendation pairs `a=20` with `T=20`, not `T=10`.
- **OptDigits is the largest** and reaches `R=128` at `T=20, a=10` — still below
  the `>150` review flag, but the closest of the set; its natural config is a
  larger `a`.
- **QUBO couplers stay modest** everywhere in the useful band (120 to ~2000 per
  class), well under the EMNIST `T=3, a=28` reference of 3486 couplers/class — so
  tabular QUBOs will be **cheaper to solve** than the current image QUBOs, not
  more expensive.

Per-dataset recommended configuration (highest resolution that stays feasible,
tuple size `a=20` per Leandro):

| Dataset | Recommended | `R` | Band |
|---|---|--:|---|
| Letter Recognition | `T=20, a=20` | 16 | useful |
| PenDigits | `T=20, a=20` | 16 | useful |
| Satimage | `T=20, a=20` | 36 | useful |
| Image Segmentation | `T=20, a=20` | 19 | useful |
| Vehicle | `T=20, a=20` | 18 | useful |
| OptDigits | `T=20, a=20` | 64 | useful |

---

## 6. Which datasets to run first

All six are feasible, but for the **first** tabular benchmark prefer datasets
that are (a) comfortably inside the useful band across configs, (b) have enough
samples to fill `2^a` sparsely without overfitting, and (c) span a range of class
counts to test the per-class QUBO:

1. **PenDigits** — 10 classes, 16 features, ~11k samples; clean, well-balanced,
   `R=16–32` in the useful band; a direct tabular analogue of the digit task the
   pipeline already knows.
2. **Letter Recognition** — 26 classes, 20k samples; stresses the *number of
   per-class QUBOs* (26 QUBOs/seed) more than any other candidate — good for the
   cost story.
3. **Satimage** — 36 features, 6 classes; highest feature count after OptDigits,
   so it reaches useful `R` even at `a=20, T=15`; a non-digit domain for external
   validity.

**Hold OptDigits** as a bridge/sanity dataset — as a tabular 8×8 it overlaps the
existing `digits` pipeline, so it is the cheapest to wire up and validates that
the tabular path reproduces known behavior, but it is the least novel.
**Vehicle and Image Segmentation** are the smallest (846 / 2310 samples); keep
them for a second wave — low sample counts make the `κ`-sweep noisier.

---

## 7. Which configuration to test first

**Start with `T=15, address_size=20`, then bracket it with `T=20, a=20`.**

Rationale:

- `T=15, a=20` is the *middle* of Leandro's suggested ranges and already puts
  every recommended dataset at `R ≥ 13` (Satimage 27, Letter/Seg/PenDigits/Vehicle
  16–19) — enough for a real QUBO without the largest coupler counts.
- `T=20, a=20` is the per-dataset recommendation above (slightly larger `R`,
  strictly more resolution); running it second isolates the effect of `T` alone
  at fixed `a`.
- Keep everything else identical to the image protocol so results are
  comparable: **binary response, sparse backend, `κ ∈ {0.6, 0.8, 0.9}`, 5 seeds**,
  and the same QUBO weights (`α=3.0, β=0.2, λ=1.5`) and solver settings
  (`num_reads=500, num_sweeps=2000`) as
  [`configs/default.yaml`](../../configs/default.yaml).

This gives a clean 2-point `T` line at the recommended `a=20`; the full 3×3 grid
in the table is available if a wider sweep is later justified.

---

## 8. Caveats

- **Dataset dimensions are canonical UCI/Statlog nominal specs**, not values read
  from disk (the raw data is not versioned — see [`.gitignore`](../../.gitignore)).
  Sample counts in particular should be re-checked against the actual downloads
  before the benchmark; feature/class counts are stable.
- `R` is computed with **floor division**; leftover bits are discarded exactly as
  in `WiSARD.__init__`. For configs where `d_eff` is not a multiple of `a`, a few
  input bits are unused (e.g. Letter `T=20, a=15`: `320/15 → R=21`, 5 bits
  dropped). This is faithful to the current implementation, not an approximation.
- Feasibility here is **structural only** — it says the QUBO is non-trivial and
  cheap enough to solve. It does **not** predict accuracy; that requires the
  actual (deferred) experiments.
