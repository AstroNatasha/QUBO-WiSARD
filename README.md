# QUBO-WiSARD: pruning weightless neural networks as a QUBO

Post-training RAM-node selection for WiSARD, formulated as one QUBO per discriminator. The repository contains:

- the formulation and solvers, implemented with [Ket](https://quantumket.org) (`ket-lang==0.10.5.0b4`);
- classical solution with Ket's exact and parallel-tempering solvers;
- solution with QAOA, comparing the X mixer and the XY mixer (Dicke state or warm start);
- FALQON (first and second order) and Decoded Quantum Interferometry (DQI);
- noisy simulation through `ket.ibm.IBMDevice` and Qiskit Aer (depolarising sweep and IBM `FakeFez`);
- the raw results behind every table and figure of the article.

The formulation was first presented as a poster at the 3rd Quantum Computing School, ICTP-SAIFR, São Paulo, 2026.

## Install

```bash
pip install qubo-wisard                 # library: formulation, Ket classical solvers, QAOA, FALQON, DQI
pip install "qubo-wisard[experiments]"  # adds Qiskit Aer (noisy simulation) and matplotlib
```

Version 0.2.0 implements the formulation used in the article: binary responses with bleaching, utility and
class-conditional redundancy from exact leave-one-out responses, and the Ket exact and
parallel-tempering solvers. Versions 0.1.x implement an earlier formulation (count responses,
statistics from a validation set, Pearson redundancy, simulated annealing); their code is in `legacy/`.

## Usage

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from qubo_wisard.qubo import RamSelectionQUBO, redundancy, solve, utility
from qubo_wisard.wisard import GaussianThermometer, WiSARD, accuracy, choose_bleach

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
Xva, Xte, yva, yte = train_test_split(Xte, yte, test_size=0.5, stratify=yte, random_state=0)

enc = GaussianThermometer(bits=8).fit(Xtr)
Btr, Bva, Bte = (enc.transform(Z) for Z in (Xtr, Xva, Xte))
model = WiSARD(tuple_size=24, num_classes=10, seed=0).fit(Btr, ytr)   # 22 RAM nodes per class
bleach, _ = choose_bleach(model, Bva, yva)

loo = model.loo_responses(Btr, ytr, bleach)          # exact leave-one-out responses
U, rho = utility(loo, ytr), redundancy(loo, ytr)
k = int(np.floor(0.4 * model.num_rams))              # keep 40% of the RAM nodes
mask = np.stack([solve(RamSelectionQUBO(U[c], rho[c], k, beta=1.0, lam=2.0))[0] for c in range(10)])

resp = model.responses(Bte, bleach)
print(accuracy(resp, yte), accuracy(resp, yte, mask))  # full vs pruned network
```

`solve` uses Ket's exact solver up to 26 variables and parallel tempering with swap polishing above.
`qubo_wisard.qaoa.QAOAProblem` builds the X- and XY-mixer QAOA circuits of the same QUBO in Ket.
The script is also in `examples/basic_usage.py`.

## Contents

| path | content |
| --- | --- |
| `qubo_wisard/` | library: vectorised WiSARD (`wisard.py`), datasets (`data.py`), cached instances (`instance.py`), QUBO, solvers and baselines (`qubo.py`), Ket QAOA circuits (`qaoa.py`), FALQON 1st/2nd order with live execution (`falqon.py`), DQI with sparse error registers (`dqi.py`) |
| `experiments/` | experiment scripts and analysis/plotting scripts (see below) |
| `experiments/scratch/` | early exploration scripts (baseline accuracies, first QUBO consistency check), kept for reference; not maintained |
| `results/` | raw results (`*.json`, `*.npy`), summaries (`*.csv`) and run logs (`log_*.txt`) |
| `patches/` | `ket-prepare-state-clamp.patch`: fix for `ket.qulib.prepare.state` (math domain error), see `patches/README.md` |
| `examples/` | usage example (`basic_usage.py`) |
| `pyproject.toml`, `uv.lock` | environment (managed with [uv](https://docs.astral.sh/uv/)) |
| `legacy/` | earlier version of the code and its results (PyPI releases v0.1.0 and v0.1.1), not maintained |

The following are not distributed and are recreated automatically:

- `data/`: OpenML datasets, downloaded on first use;
- `results/cache/`: trained WiSARD instances, about 1 GB;
- `.venv/`.

## Reproduce

The analysis scripts can be run directly on the published `results/`. Re-running the experiments overwrites them.

```bash
uv sync --extra experiments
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
