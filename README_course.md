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
problem suitable for gate-based quantum optimization, backs it with a small classical
proof of concept, and verifies the gate-based construction with an exact statevector
emulation of a QAOA circuit.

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
| [src/qaoa.py](src/qaoa.py) | exact statevector emulation: cost layer, X and XY mixers, QAOA |
| [src/encoding.py](src/encoding.py) | thermometer encoders and the tabular protocol splits |
| [experiments/run_poc.py](experiments/run_poc.py) | end-to-end comparison of random vs QUBO vs local-search mappings |
| [experiments/run_scaled_poc.py](experiments/run_scaled_poc.py) | the same question at the repository's full tabular protocol |
| [experiments/run_qaoa_demo.py](experiments/run_qaoa_demo.py) | the quantum emulation demo and its verifications |
| [notebooks/presentation.ipynb](notebooks/presentation.ipynb) | the class presentation; a display layer over the modules above |

Note that `src/qubo_wizard/` is the *other* project in this repository and is unrelated
to these modules.

## How to run

Install (only the core packages are required; the rest are optional):

```bash
pip install -r requirements-course.txt
```

Run the proof of concept end to end:

```bash
python experiments/run_poc.py
```

This prints the solver comparison on a tiny instance and then the mapping comparison
across train/test splits.

Run the full-protocol experiment (includes the replication check):

```bash
python experiments/run_scaled_poc.py
```

Run the quantum emulation demo:

```bash
python experiments/run_qaoa_demo.py
```

Run the presentation notebook:

```bash
jupyter notebook notebooks/presentation.ipynb
```

or execute it headlessly, which is how it is verified:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/presentation.ipynb
```

No quantum hardware is involved anywhere. The QAOA emulation in `src/qaoa.py` is pure
numpy and needs no quantum library at all. `dwave-neal` and `qiskit` are optional: without
`dwave-neal` a numpy simulated-annealing fallback is used, and without `qiskit` the circuit
figure is drawn in matplotlib and the independent cross-check is skipped. The notebook uses
a fixed seed, so the presented numbers reproduce.

The notebook takes roughly two minutes end to end; the QAOA cell is the slow part, since it
emulates the circuit once per optimizer evaluation.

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

## Escala real: o protocolo tabular deste repositório

The PoC above uses a deliberately tiny geometry so that exhaustive ground truth
exists. [experiments/run_scaled_poc.py](experiments/run_scaled_poc.py) runs the same
structural question at the protocol actually used by the main research code in this
repository: gaussian thermometer `T=20`, `address_size=20`, sparse RAM backend, binary
response with `bleach=1`, stratified split with seed 42.

For a 16-feature dataset that gives **320 bits and 16 RAMs**, so the structural problem
has **5120 binary variables**.

**Protocol replication check.** With a random bit-to-RAM assignment, which is what the
research code's "Full" model uses, this implementation reproduces the accuracies
reported in `experiments/tabular_encoding_ablation_T20_a20/`:

| dataset | encoding | replicated | reference | diff |
|---|---|---|---|---|
| LetterRecognition | uniform | 0.8103 | 0.8103 | +0.0000 |
| LetterRecognition | quantile | 0.9124 | 0.9124 | -0.0000 |
| LetterRecognition | gaussian | 0.9144 | 0.9144 | +0.0000 |
| PenDigits | uniform | 0.9822 | 0.9822 | +0.0000 |
| PenDigits | quantile | 0.9826 | 0.9826 | +0.0000 |
| PenDigits | gaussian | 0.9857 | 0.9858 | -0.0001 |

The thermometer encoder in [src/encoding.py](src/encoding.py) is additionally verified
**bit-identical** against `thermometer_encodings.py` for all three methods.

**Result: optimizing the bit-to-RAM assignment** (5 mapping seeds, gaussian, T=20, a=20):

| dataset | random assignment | optimized | gain | wins |
|---|---|---|---|---|
| LetterRecognition | 0.9159 +/- 0.0019 | **0.9269** +/- 0.0020 | **+0.0111** | 5/5 |
| PenDigits | 0.9849 +/- 0.0010 | **0.9886** +/- 0.0012 | **+0.0037** | 5/5 |

Two observations. First, the optimized Letter accuracy (0.9269) **exceeds the Full
baseline of 0.9144** reported for that protocol, because the research code optimizes
*which RAMs to keep* on top of a random assignment, while this optimizes *the assignment
itself*. The two act on different axes. Second, the gain is **3x larger on Letter than on
PenDigits**, which is consistent with saturation: PenDigits sits at 98.5% and leaves
little for structural optimization to recover.

### Why the tiny instance still exists

Two things are impossible at this scale, and both are stated rather than worked around:

- **brute force**, since the feasible set is astronomically large;
- **the explicit HUBO and the quantum emulation**, since writing every k-local term
  needs `C(320,20)` monomials and the statevector would need `2**5120` amplitudes.

The faithful objective is nonetheless **evaluated exactly** at this scale, on demand, by
`UtilityOracle` in [src/qubo.py](src/qubo.py). The distinction matters: writing the HUBO
down needs every subset, but *evaluating* it on a given assignment needs only the `R`
subsets that assignment actually uses. **The k-local objective is evaluable at full scale
even where it is not writable at full scale.** Only the quantum encoding, which must
materialize every term as a gate, is restricted to the tiny instance.

## Quantum emulation

`src/qaoa.py` is an **exact statevector emulation** on numpy: the full complex vector of
`2**16 = 65536` amplitudes is evolved under the gates being claimed. It is a real
emulation of a gate-based circuit. It is **not** quantum hardware, and it is **not** a
quantum annealer or an adiabatic simulation. The route taken is the **circuit-based** one,
for the reason given in Decision D.

Note that `dwave-neal`, used by the classical QUBO route, is **not** quantum: it is
classical Metropolis-Hastings simulated annealing on a CPU, despite the vendor name.

The emulation checks, numerically, what the formulation asserts on paper:

| check | result |
|---|---|
| `x = (1-Z)/2` gives a Pauli-Z cost Hamiltonian matching the binary objective | agrees to `2e-13` |
| **Decision D**: each k-local term is a CNOT ladder + `Rz` + inverse ladder | agrees to `3e-16`, using 1400 CNOTs and **0 ancillas** |
| the whole simulator against an independent qiskit implementation | agrees to `1e-17` |
| **Decision E**: the XY mixer preserves one-hot but not cardinality | one-hot mass `1.000000` at every angle; cardinality mass swings `0.002` to `0.273` |

QAOA itself, on the faithful k-local objective with the XY mixer (so the one-hot penalty
is dropped entirely), 16 qubits, layerwise INTERP warm start, COBYLA:

| p | expected energy | P(optimum) | feasible mass | one-hot mass |
|---|---|---|---|---|
| 1 | -2.2008 | 0.0209 | 0.7240 | 1.000000 |
| 2 | -2.8625 | 0.0272 | 0.9321 | 1.000000 |
| 3 | -3.2388 | 0.0289 | 0.9651 | 1.000000 |
| 4 | -3.3085 | 0.0300 | 0.9796 | 1.000000 |

Exact optimum: `-3.5430`. Uniform pick among the 70 feasible states: energy `-3.3680`,
P(optimum) `0.0286`.

Read that honestly. The energy falls monotonically with depth and the constraint handling
works perfectly, but at `p = 4` the probability of sampling the optimum (`0.0300`) barely
exceeds uniform guessing within the feasible set (`0.0286`), and the expected energy is
still worse than a uniform feasible pick. Conditioned on feasibility the circuit is close
to uniform, so most of what QAOA achieves here is enforcing constraints, not optimizing
the objective. The likely cause is the Decision E tension: cardinality is the family no
mixer here preserves, so it must enter as a penalty whose scale sits on top of a narrow
objective spread. We report this rather than tuning until a favourable number appears.

## What is and is not claimed

This project claims a coherent formulation, not a result about quantum performance. The
structural design of a WiSARD network is a genuinely discrete optimization problem whose
faithful objective is `k`-local with `k` equal to the RAM address size, and that
higher-order objective has a native gate-based representation costing `2(k-1)` CNOTs and
one rotation per term with no ancillas, where 2-local routes must either truncate or
gadgetize. **No quantum advantage is claimed or demonstrated at any point.** The QAOA
circuit is genuinely emulated, exactly, on 16 qubits, and it loses: it barely beats
uniform guessing within the feasible set and its expected energy stays worse than a
uniform feasible pick. Every other number here was produced by a classical solver. The instances are deliberately tiny so that exhaustive ground truth exists, and
at that size brute force settles them in milliseconds, so classical baselines currently
win outright: feasible-space local search is exact here, fast, and needs no penalty
tuning. The NP-hardness of the general problem class is a worst-case statement about the
family and says nothing about the difficulty of these particular instances, and it is not
used as evidence that quantum resources are needed. The utilities are plug-in mutual
information estimates, biased upward with subset size, so only equal-sized subsets are
ever compared; the marginal-MI bit *selection* step is itself a 1-body truncation with
the same blind spot one level down, which is noted in the code and left unsolved.
