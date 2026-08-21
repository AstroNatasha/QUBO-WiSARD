# QUBO Optimization Cost Summary (MNIST / EMNIST)

**Status:** summary of **existing** results only. No experiments were rerun and no
result files were modified. All numbers are read from
[`results/csv/`](../../results/csv/) and
[`experiments/encoding/`](../encoding/). Anything not recorded in those files is
marked **MISSING**.

This answers Priscila's question #2 (computational cost of the QUBO optimization)
using what is already on disk.

---

## 1. Sources

| Source | What it gives |
|---|---|
| [`experiments/encoding/results_summary.csv`](../encoding/results_summary.csv) | `T`-sweep at `a=28`: `d_eff`, `R`, couplers/class, **opt time per seed** |
| [`experiments/encoding/meta.json`](../encoding/meta.json) | solver settings, total runtime (63.56 min) |
| [`results/csv/exp04_emnist_pipeline_*.csv`](../../results/csv/) | per-stage timing breakdown (`a=10`, `R=78`) |
| [`results/csv/exp05_emnist_k_sweep_detailed_*.csv`](../../results/csv/) | per-`k_ratio` solve time (`a=10`, `R=78`) |
| [`results/csv/exp07_solver_comparison_summary_*.csv`](../../results/csv/) | solve time by solver backend |
| [`configs/default.yaml`](../../configs/default.yaml) | `κ={0.6,0.8,0.9}`, 5 seeds, `num_reads=500`, `num_sweeps=2000` |

All QUBOs were solved with **simulated annealing, `num_reads=500`,
`num_sweeps=2000`**, weights `α=3.0, β=0.2, λ=1.5`.

---

## 2. QUBO variables per class

One binary variable per RAM, so **vars/class = `R` = `⌊d_eff/a⌋`**. From the
existing runs:

| Config | `d_eff` | `R` = vars/class |
|---|--:|--:|
| `T=1, a=28` (1-bit, image baseline) | 784 | 28 |
| `T=2, a=28` | 1568 | 56 |
| `T=3, a=28` (image protocol) | 2352 | 84 |
| `a=10` pipeline (exp04/05/07) | 784 | 78 |

## 3. Couplers per class

Fully-connected redundancy graph ⇒ **couplers/class = `R(R−1)/2`** (from
[`qubo.py`](../../src/qubo_wizard/qubo.py); confirmed in `results_summary.csv`):

| `R` | couplers/class |
|--:|--:|
| 28 | 378 |
| 56 | 1 540 |
| 78 | 3 003 |
| 84 | 3 486 |

The `T=3, a=28` image protocol is therefore the **largest** QUBO currently
solved: 84 vars, 3 486 couplers per class.

## 4. Number of QUBOs solved per dataset

Per `(dataset, encoding-config)`: **`n_classes × |κ| × n_seeds`** QUBOs.
For MNIST/EMNIST (`n_classes = 10`, `κ = {0.6, 0.8, 0.9}`, 5 seeds):

    10 classes × 3 κ × 5 seeds = 150 QUBOs per dataset per config.

The encoding sweep covered 2 datasets × 3 `T` × 2 responses = 12 configs, i.e.
**12 × 150 = 1 800 QUBO solves total**, completed in **63.56 min** wall-clock
([`meta.json`](../encoding/meta.json)).

## 5. Optimization time per seed

From `results_summary.csv`, `opt_time_per_seed_s` (one seed = all 10 classes ×
3 κ = 30 QUBOs):

| Config | `R` | opt time / seed (EMNIST) | opt time / seed (MNIST) | ≈ per single QUBO |
|---|--:|--:|--:|--:|
| `T=1, a=28` | 28 | 19.3–19.9 s | 19.5–19.7 s | ~0.65 s |
| `T=2, a=28` | 56 | 55.3–55.7 s | 56.7–57.3 s | ~1.85 s |
| `T=3, a=28` | 84 | 109.3–110.7 s | 109.8–110.3 s | ~3.7 s |

Corroborated by the `a=10, R=78` pipeline: one `k_ratio` across 10 classes takes
`t_solve_total ≈ 27.9 s` (exp04) and `solve_time_s ≈ 28.5–29.0 s` per seed
(exp05) — i.e. **~2.8 s per single-class QUBO at `R=78`**.

## 6. How cost changes with thermometer resolution `T`

`R = n_features·T / a` grows **linearly in `T`**, but solve time grows
**super-linearly** because the coupler count grows as `R² ∝ T²`:

| `T` | `R` | opt/seed | ratio vs `T=1` |
|--:|--:|--:|--:|
| 1 | 28 | 19.3 s | 1.0× |
| 2 | 56 | 55.3 s | 2.9× |
| 3 | 84 | 110.7 s | 5.7× |

Doubling `T` (`1→2`) nearly triples the time; tripling `T` (`1→3`) makes it ~5.7×.
Empirically the solve time scales roughly as **`R^{1.5–2}`** — between linear (in
vars) and quadratic (in couplers). Response function (`count` vs `binary`) has
**negligible** effect on time (e.g. `T=3`: 110.7 s binary vs 109.3 s count).

## 7. How cost changes with `address_size`

Larger `a` ⇒ fewer RAMs ⇒ smaller, cheaper QUBO (but each RAM is a richer
detector over `2^a` addresses). The available data spans two address sizes at
comparable `d_eff = 784`:

| `a` | `R` | per single-class QUBO solve |
|--:|--:|--:|
| 10 | 78 | ~2.8 s (exp04/exp05) |
| 28 | 28 | ~0.65 s (encoding `T=1`) |

Going `a=10 → 28` cuts `R` from 78 to 28 and per-QUBO solve time ~4.3×. So
**`address_size` and cost move in opposite directions**: raising `a` is the main
lever for making a QUBO cheaper at fixed `d_eff`. *(A controlled `a`-only sweep at
fixed `T` on the same dataset is **MISSING** — the two points above come from
different experiments that also differ in `T`/encoding, so treat the 4.3× as
indicative, not a clean elasticity.)*

## 8. Where the time goes — the bottleneck

Per-stage timing (exp04 EMNIST, `R=78`, one `k_ratio`, seconds):

| Stage | Time | Share |
|---|--:|--:|
| WiSARD training (`t_train`) | 0.07 | 0.25 % |
| Activation tensor (`t_activation`) | 0.02 | 0.07 % |
| Utility (`t_utility`) | 0.003 | 0.01 % |
| Redundancy (`t_redundancy`) | 0.003 | 0.01 % |
| **QUBO solve (`t_solve_total`, 10 classes)** | **27.91** | **99.6 %** |
| Sparse inference (`t_sparse`) | 0.03 | 0.11 % |

**The bottleneck is QUBO solving, by ~400×.** WiSARD training is trivial
(<0.1 s), and QUBO *construction* is effectively free: the closest proxies for
construction cost are the utility + redundancy stages (~0.006 s combined). The
`build_qubo_matrix` call itself is **not separately timed** in the logs
(**MISSING**), but since it is a single dict assembly of `R + R(R−1)/2` entries
(≈3 500 for `R=84`) it is bounded well under the millisecond scale of the
redundancy step it follows — negligible next to the multi-second anneal.

Solver-backend note (exp07, `R=78`, `k=0.8`): `neal_sa` 30.3 s, `openjij_sa`
24.8 s, `openjij_sqa` (quantum-SA) **178 s** — the SQA backend is ~6× more
expensive for the same problem. The protocol uses classical SA.

---

## 9. Takeaways for the tabular benchmark

- The current image QUBOs (`R=84`, 3 486 couplers) are the **worst case** on
  cost. Every recommended tabular config (`R ≤ 64`, see the
  [tabular feasibility study](../tabular_feasibility/report.md)) has **fewer
  variables and fewer couplers**, so per-QUBO solve time will be **lower** than
  the current EMNIST runs.
- Cost per benchmark scales with **`n_classes`**, not just `R`: Letter
  Recognition (26 classes) will solve `26 × 3 × 5 = 390` QUBOs per config —
  ~2.6× the QUBO count of a 10-class dataset — even though each QUBO is small.
  Budget by `n_classes × |κ| × n_seeds × (per-QUBO time at that R)`.
- The dominant knob for total cost is the **solver** (`num_reads × num_sweeps`),
  not construction. If tabular runs need to be faster, reduce anneal effort
  before touching the pipeline.

**MISSING items:** (a) `build_qubo_matrix` is not independently timed; (b) there
is no clean single-variable `address_size` sweep at fixed `T`/dataset; (c) no
tabular timing exists yet (by design — experiments deferred).
