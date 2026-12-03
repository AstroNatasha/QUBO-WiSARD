# QUBO-WiSARD: pruning weightless neural networks as a QUBO

Post-training RAM-node selection for WiSARD, formulated as one QUBO per discriminator. The repository contains:

- the formulation and solvers, implemented with [Ket](https://quantumket.org) (`ket-lang==0.10.5.0b4`);
- classical solution with Ket's exact and parallel-tempering solvers;
- solution with QAOA, comparing the X mixer and the XY mixer (Dicke state or warm start);
- FALQON (first and second order) and Decoded Quantum Interferometry (DQI);
- noisy simulation through `ket.ibm.IBMDevice` and Qiskit Aer (depolarising sweep and IBM `FakeFez`);
- the raw results behind every table and figure of the article.

The formulation was first presented as a poster at the 3rd Quantum Computing School, ICTP-SAIFR, São Paulo, 2026.

## Contents

| path | content |
| --- | --- |
| `qubo_wisard/` | library: vectorised WiSARD (`wisard.py`), datasets (`data.py`), cached instances (`instance.py`), QUBO, solvers and baselines (`qubo.py`), Ket QAOA circuits (`qaoa.py`), FALQON 1st/2nd order with live execution (`falqon.py`), DQI with sparse error registers (`dqi.py`) |
| `experiments/` | experiment scripts and analysis/plotting scripts (see below) |
| `experiments/scratch/` | early exploration scripts (baseline accuracies, first QUBO consistency check), kept for reference; not maintained |
| `results/` | raw results (`*.json`, `*.npy`), summaries (`*.csv`) and run logs (`log_*.txt`) |
| `patches/` | `ket-prepare-state-clamp.patch`: fix for `ket.qulib.prepare.state` (math domain error), see `patches/README.md` |
| `pyproject.toml`, `uv.lock` | environment (managed with [uv](https://docs.astral.sh/uv/)) |
| `legacy/` | earlier version of the code and its results (PyPI releases v0.1.0 and v0.1.1), not maintained |

The following are not distributed and are recreated automatically:

- `data/`: OpenML datasets, downloaded on first use;
- `results/cache/`: trained WiSARD instances, about 1 GB;
- `.venv/`.

## Reproduce

The analysis scripts can be run directly on the published `results/`. Re-running the experiments overwrites them.

```bash
uv sync
mkdir -p figures paper_telo paper_esann paper_qcai2027   # output folders of the analysis scripts

# classical benchmark: 9 datasets x 5 kappa x 10 seeds
for d in letter pendigits satimage segment vehicle optdigits spambase mnist fashion; do
  uv run python -m experiments.classical $d 10; done
uv run python -m experiments.tune                                # (beta, lambda) selection on validation
uv run python -m experiments.scaling letter 40,20,12,10,8,5,4 5  # R = 8 ... 80
uv run python -m experiments.scaling mnist 56,28,16,8,7 3        # R = 14 ... 112

# QAOA: 5 instances x 3 ansatze, p = 1..4, then noisy transfer (depolarising / FakeFez)
for i in letterA letterE letterM pend0 pend7; do for m in x xy xyw; do
  RAYON_NUM_THREADS=1 uv run python -m experiments.qaoa_run $i $m 4 6
  uv run python -m experiments.noise_run $i $m 1,2
  uv run python -m experiments.noise_run $i $m 1,2 fez; done; done
uv run python -m experiments.gate_cost

# FALQON (1st/2nd order, X/XY drivers, Ket live execution) and DQI (l = 1, 2 in Ket, l = 3 analytic)
for i in letterA letterE letterM pend0 pend7; do RAYON_NUM_THREADS=3 uv run python -m experiments.falqon_run $i; done
uv run python -m experiments.dqi_run
uv run python -m experiments.falqon_noise letterA xy 0.2 2 10,30 0.001   # etc. (noisy transfer)

# fitness landscape + runtime of randomised search heuristics (36 enumerable instances)
uv run python -m experiments.landscape

# tables and figures (written to figures/ and paper_*/)
uv run python -m experiments.analyze_classical
uv run python -m experiments.analyze_scaling
uv run python -m experiments.analyze_quantum
uv run python -m experiments.analyze_falqon_dqi
uv run python -m experiments.analyze_landscape
```

Running all experiments takes several hours on a 20-core machine. The FakeFez XY runs are the slowest, at about 1–2 h each.
