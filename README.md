# QUBO-WiSARD

Reproduction package for **"Structural Compression of Weightless Neural Networks: A QUBO
Formulation and Its Operating Range"** (manuscript in [`paper_neurocomputing/`](paper_neurocomputing/)).

A trained WiSARD classifier is a collection of interchangeable RAM nodes. This work
formulates the choice of *which nodes to keep* as a Quadratic Unconstrained Binary
Optimization problem, solved once per class discriminator after training. The classifier
is never retrained and the stored memories are never modified: the optimizer produces only
a binary mask applied at inference. The uncompressed model is therefore an upper reference
rather than a competitor, and the decisive comparison is against **random selection at the
same budget**, which isolates the quality of the selection from the effect of shrinking the
model.

The objective, solved per class, is

```math
E_c(w_c)=
-\alpha \sum_{r=1}^{R}\tilde{U}_{c,r}w_{c,r}
+\beta \sum_{r<s}\rho_{r,s}w_{c,r}w_{c,s}
+\lambda\left(\sum_{r=1}^{R}w_{c,r}-k\right)^2
```

with $\tilde{U}_{c,r}$ a per-node discriminative utility, $\rho_{r,s}$ the pairwise
redundancy between activation profiles, and $k=\lfloor \kappa R\rfloor$ the retention
budget. Setting $\beta = 0$ collapses the problem to a ranking, so the quadratic term is
what the formulation has to justify.

All optimization uses classical simulated annealing (`dwave-neal`). The formulation maps
to the Ising form without auxiliary variables, but **no quantum advantage is claimed,
measured, or implied**.

## Headline results

Over 30 seeds per configuration, paired Wilcoxon signed-rank:

| | |
|---|---|
| Significant wins over random selection | 22 of 27 (encoding, dataset, $\kappa$) cells |
| Advantage at $\kappa = 0.2$ (Letter Recognition) | $+0.1427$ |
| Advantage at $\kappa = 0.6$ / $0.8$ / $0.9$ (mean) | $+0.0168$ / $+0.0084$ / $+0.0021$ |
| Memory retained at $\kappa = 0.6$ | $54.8\%$–$56.0\%$ |
| Inference speedup | up to $1.99\times$ |
| Solver optimality at $R=16$ | exact optimum in 140 of 140 cells (exhaustive enumeration) |

The advantage grows monotonically as compression tightens. The method is for **aggressive**
compression: at $\kappa = 0.9$ four of nine cells are indistinguishable from random, and one
is significantly worse. A screening test costing two evaluations and no optimization
predicts which regime a given model is in.

Negative results are reported as part of the contribution: a memory-aware knapsack
constraint is dominated, input-bit selection is worse than a ranking, and transfer to
random forest pruning gains nothing because those forests have no pruning headroom.

## Repository layout

```text
.
├── src/                    the method: encoding, WiSARD, QUBO construction, solvers
├── experiments/            one directory per experiment: runner, results, figures
├── analysis/               shared statistical machinery and dataset setup
├── configs/                default configuration
├── paper_neurocomputing/   the manuscript (Elsevier CAS)
├── requirements-lock.txt   exact resolved environment (reproduces the numbers)
├── requirements.txt        loose bounds (development)
└── pyproject.toml
```

## Reproducing

**Environment.** The reported numbers were produced under Python 3.14.4 on Ubuntu 26.04,
16 CPU cores, no GPU:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

Use `requirements-lock.txt`, not `requirements.txt`: the latter carries loose lower bounds
and will resolve to different versions than the ones the results depend on.

**Data.** Nothing is versioned here. The tabular datasets are fetched from OpenML with
pinned versions and the image datasets through `torchvision`, both automatically on first
run. See [`analysis/DATA_SETUP.md`](analysis/DATA_SETUP.md).

**Experiments.** Each directory under `experiments/` is self-contained: a `run_*.py` that
produces `*_detailed.csv`, and where applicable an `analyze_*.py` that produces the
statistical tables. The entry points behind the main claims:

| claim | entry point |
|---|---|
| Main tabular results, 30 seeds, encoding ablation | `experiments/tabular_encoding_ablation_T20_a20_seeds30/run_ablation.py` then `analyze_ablation.py` |
| Sweep to $\kappa = 0.2$ and solver-optimality check | `experiments/aggressive_kappa/run_aggressive.py` |
| Pairwise term vs. greedy top-$k$ | `experiments/redundancy_check/run_redundancy_check.py` |
| Redundancy-weight sensitivity and leakage-free calibration | `experiments/beta_sweep/run_beta_sweep.py`, `run_beta_calibrated.py` |
| Memory, latency and optimization cost | `experiments/cost_metrics/run_cost_metrics.py` |
| Transfer to random forest pruning | `experiments/generalization_rf/run_rf_pruning.py` |
| Reference context against MLP and random forest | `experiments/reference_context/run_reference_models.py` |

Runs are deterministic given the seed: `dwave-neal` receives an explicit seed and the data
split is fixed by `random_state=42` independently of the model seed.

Appendix C of the manuscript is the authoritative checklist: it records the splits, the
objective coefficients ($\alpha = 3.0$, $\beta = 0.2$, $\lambda = 1.5$), the solver budget
(500 reads, 2000 sweeps), the software versions, and the caveats.

**Building the manuscript.** See [`paper_neurocomputing/README.md`](paper_neurocomputing/README.md).

## Scope of this branch

`main` carries only what is needed to reproduce the paper. Earlier drafts, superseded
result sets, presentation material, and a separate course project on bit-to-RAM assignment
are preserved on the `archive/pre-submission` branch.

## Authors

Natasha Costa da Fonseca and collaborators.
