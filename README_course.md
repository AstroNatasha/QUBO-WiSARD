# Structural Design of a WiSARD Network as a Binary Optimization Problem

**Course project, quantum computing.**

> This is a self-contained course project living alongside the main QUBO-WiSARD research
> code in this repository. It is a different problem: the research code selects *which
> RAM nodes to keep*, while this project decides *which input bits address which RAM
> node*. See [README.md](README.md) for the research project.

---

## What this project is

A WiSARD weightless neural network has no learned weights. It splits the encoded input
bits into groups; each group is the address of one RAM node. The encoder fixes the bits,
but it does not fix the **structure**: which bits are grouped together to address which
RAM node. In standard practice that mapping is chosen uniformly at random and frozen.

This project formulates that structural choice as a constrained binary optimization
problem suitable for gate-based quantum optimization, and backs it with a small
classical proof of concept.

- Variables: `x_{i,r} = 1` if bit `i` is assigned to RAM `r`.
- Geometry: `N` bits, `R` RAM nodes, address size `n`, with `N = R * n`.
- Constraints: one-hot per bit, and cardinality `n` per RAM.

The full formulation is in [docs/formulation.tex](docs/formulation.tex) (Overleaf-ready).

## The fixed decisions

**A. Keep WiSARD specifically.** The bit-to-RAM assignment is natively discrete: what is
being chosen is a memory address, not a multiplicative weight, so there is no meaningful
continuous relaxation. That discreteness is the only reason a QUBO/Ising framing is
coherent, and the construction is deliberately not generalized to continuous-weight
networks.

**B. Not a linear assignment problem.** If the value of placing bit `i` in RAM `r` were a
constant `c_{i,r}`, this would be in P and the Hungarian algorithm would solve it. It is
not: a RAM node responds only to the joint address of all `n` of its bits, so the value
of placing a bit depends on its co-occupants. The hardness comes from that quadratic
interaction, giving a quadratic-assignment / balanced-partitioning structure that is
NP-hard in general.

**C. Two formulations, clearly distinguished.**

| | model | locality | status |
|---|---|---|---|
| (1) | `H_obj = -sum_{i<i'} w_{i,i'} sum_r x_{i,r} x_{i',r}` | 2-local | an explicit **truncation** |
| (2) | `H_HUBO = -sum_r sum_{|S|=n} U(S) prod_{i in S} x_{i,r}` | `k`-local, `k = n` | the **faithful** objective |

A RAM of address size `n` has a utility that is an order-`n` interaction of its addressed
bits. The QUBO only ever sees the **2-body slice** of that.

**D. The higher-order form favours the gate-based route.** A `k`-local cost term maps
natively to a multi-qubit phase rotation `exp(-i*gamma*Z...Z)` via a CNOT ladder, one
`Rz`, and the inverse ladder: `2(k-1)` CNOTs, one rotation, and **no auxiliary
variables**. Classical QUBO solvers and quantum annealers (2-local hardware) must instead
gadgetize with ancillas. This is a **representational** fit, **not a speedup**: evaluating
the cost classically is trivial.

**E. Constraints.** One-hot per bit (`sum_r x_{i,r} = 1`) and cardinality per RAM
(`sum_i x_{i,r} = n`). Both have a penalty encoding. The one-hot family can instead be
*preserved* by an XY mixer (Quantum Alternating Operator Ansatz). The cardinality family
is **not** simultaneously preserved by that mixer, since the two families partition the
same variable array along rows versus columns. The design tension is documented, not
resolved.

## Layout

| path | what it is |
|---|---|
| [docs/formulation.tex](docs/formulation.tex) | the formulation, Overleaf-compatible LaTeX |
| [src/wisard.py](src/wisard.py) | minimal count-aware WiSARD (fit/predict) on binarized tabular data |
| [src/qubo.py](src/qubo.py) | utilities from data, the 2-local `Q` matrix, the `k`-local HUBO dict, both penalties |
| [src/solve_classical.py](src/solve_classical.py) | brute force, feasible-space local search, simulated annealing |
| [src/circuit_view.py](src/circuit_view.py) | display helper: draws the CNOT ladder + `Rz` circuit |
| [experiments/run_poc.py](experiments/run_poc.py) | end-to-end comparison of random vs QUBO vs local-search mappings |
| [notebooks/presentation.ipynb](notebooks/presentation.ipynb) | the class presentation; a display layer over the modules above |

Note that `src/qubo_wizard/` is the *other* project in this repository and is unrelated
to these modules.

## How to run

Install (the course project needs only the first four packages):

```bash
pip install -r requirements-course.txt
```

Run the proof of concept end to end:

```bash
python experiments/run_poc.py
```

This prints the solver comparison on a tiny instance and then the mapping comparison
across train/test splits.

Run the presentation notebook:

```bash
jupyter notebook notebooks/presentation.ipynb
```

or execute it headlessly, which is how it is verified:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/presentation.ipynb
```

Everything runs classically. `dwave-neal` and `qiskit` are optional: without `dwave-neal`
a numpy simulated-annealing fallback is used, and without `qiskit` the circuit figure is
drawn in matplotlib. The notebook uses a fixed seed, so the presented numbers reproduce.

The default dataset is PenDigits via OpenML. If the download is unavailable, the code
falls back to the sklearn bundled digits set and then to a synthetic generator, so it
still runs fully offline.

## Results

On PenDigits with `N = 12` bits, `R = 3` RAMs, `n = 4`, over 5 train/test splits:

| method | mean accuracy | s.d. |
|---|---|---|
| random mapping | 0.7090 | 0.0146 |
| QUBO-optimized (2-local truncation, SA) | 0.7364 | 0.0108 |
| local search (faithful k-local HUBO) | 0.7584 | 0.0116 |
| brute force (faithful k-local HUBO) | 0.7584 | 0.0116 |

Optimizing the mapping beats a random mapping, and optimizing the faithful objective
beats optimizing the truncation.

The cost of the truncation is isolated on a constructed instance whose label is the
parity of two disjoint 4-bit groups. There the faithful objective recovers exactly those
groups, `((0,1,2,3), (4,5,6,7))`, while exhaustive optimization *of the truncated
objective* recovers `((0,2,6,7), (1,3,4,5))` and loses 1.93 of the 2.03 available bits.
Simulated annealing reaches that same truncated optimum, so the loss is the 2-body
truncation itself, not solver error.

## What is and is not claimed

This project claims a coherent formulation, not a result about quantum performance. The
structural design of a WiSARD network is a genuinely discrete optimization problem whose
faithful objective is `k`-local with `k` equal to the RAM address size, and that
higher-order objective has a native gate-based representation costing `2(k-1)` CNOTs and
one rotation per term with no ancillas, where 2-local routes must either truncate or
gadgetize. **No quantum advantage is claimed or demonstrated at any point.** Every number
here was produced by a classical solver; the circuit is illustrative and is never run as
a solver. The instances are deliberately tiny so that exhaustive ground truth exists, and
at that size brute force settles them in milliseconds, so classical baselines currently
win outright: feasible-space local search is exact here, fast, and needs no penalty
tuning. The NP-hardness of the general problem class is a worst-case statement about the
family and says nothing about the difficulty of these particular instances, and it is not
used as evidence that quantum resources are needed. The utilities are plug-in mutual
information estimates, biased upward with subset size, so only equal-sized subsets are
ever compared; the marginal-MI bit *selection* step is itself a 1-body truncation with
the same blind spot one level down, which is noted in the code and left unsolved.
