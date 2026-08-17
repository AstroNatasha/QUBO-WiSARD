# QUBO-WiSARD

A combinatorial perspective on weightless neural networks through QUBO-based selection of discriminative memory nodes.

> **Also in this repository:** [README_course.md](README_course.md) documents a separate
> course project on the *structural* problem, namely the assignment of encoded input bits
> to RAM nodes, formulated as a 2-local QUBO and a k-local HUBO. It is independent of the
> RAM-selection work described below and lives in `src/wisard.py`, `src/qubo.py`,
> `src/solve_classical.py`, `experiments/run_poc.py` and `notebooks/presentation.ipynb`.

---

## Overview

This project investigates how the internal structure of a WiSARD classifier can be optimized using combinatorial optimization.

Traditional WiSARD models use all RAM nodes equally during inference, even though many of these memory units may be redundant or weakly informative. In this work, RAM selection is formulated as a Quadratic Unconstrained Binary Optimization (QUBO) problem, allowing the model to identify compact and discriminative subsets of memory nodes.

The proposed approach, called **QUBO-WiSARD**, combines:

- discriminative utility maximization;
- redundancy reduction between RAM activations;
- structural sparsity constraints.

The resulting formulation connects weightless neural networks with combinatorial optimization and annealing-based computation.

---

## Main Idea

Each RAM node inside the WiSARD discriminator is treated as a binary decision variable:

- `1` → RAM is active
- `0` → RAM is removed

The optimization seeks subsets of RAMs that:

1. maximize discriminative contribution;
2. avoid redundant activation patterns;
3. maintain a target compression level.

The optimization objective is:


```math
E_c(w_c)=
-\alpha \sum_{r=1}^{R}\tilde{U}_{c,r}w_{c,r}
+\beta \sum_{r,s}\rho_{r,s}w_{c,r}w_{c,s}
+\lambda\left(\sum_{r=1}^{R}w_{c,r}-k\right)^2
```

where:

- $\tilde{U}_{c,r}$ represents discriminative utility;
- $\rho_{r,s}$ models redundancy between RAMs;
- $k$ controls the target number of active RAMs.

---

## Motivation

Weightless neural networks are naturally interpretable because classification emerges from memory lookups instead of learned weights.

However, their structure is usually fixed after initialization.

This project explores the hypothesis that:

> WiSARD architectures contain exploitable structural redundancy that can be optimized through principled combinatorial selection.

Instead of pruning numerical weights, we optimize the selection of memory-based pattern detectors.

---

## Methodology

The pipeline is composed of the following stages:

1. Train baseline WiSARD
2. Compute activation tensor
3. Estimate discriminative utility
4. Model redundancy
5. Construct QUBO
6. Solve optimization with simulated annealing
7. Perform sparse inference

---

## Experimental Setup

### Dataset

- EMNIST Digits
- 28×28 grayscale images
- Binary thresholding

### WiSARD Configuration

- Address size: `a = 10`
- RAMs per class: `R = 78`

### Compression Levels

```math
k = \lfloor \kappa R \rfloor
```

with:

- `κ = 0.6`
- `κ = 0.8`
- `κ = 0.9`

---

## Results

| Method | κ | Accuracy | RAM Reduction |
|---|---|---|---|
| WiSARD Baseline | – | 0.669 | 0% |
| Random Selection | 0.8 | 0.653 | 21.8% |
| QUBO-WiSARD | 0.8 | 0.670 | 21.8% |

Key observations:

- QUBO-WiSARD preserves baseline performance while reducing active RAMs;
- the method consistently outperforms random selection under the same sparsity level;
- the results indicate that WiSARD contains meaningful structural redundancy.

---

## Conceptual Contribution

This work proposes a reinterpretation of WiSARD:

- RAMs behave as binary pattern detectors;
- classification emerges from aggregating subsets of patterns;
- QUBO acts as a principled subset selection mechanism.

This creates a bridge between:

- weightless neural networks;
- structured model compression;
- combinatorial optimization;
- annealing-based computation.

---

## Computational Perspective

The optimization is currently solved using classical simulated annealing, but the formulation is naturally compatible with:

- Ising mappings;
- quantum annealing;
- adiabatic quantum computing frameworks.

The project therefore sits at the intersection of:

- neural computation;
- optimization;
- emerging computational paradigms.

---

## Repository Structure

```text
.
├── QuantumWiSARD.ipynb
├── data/
├── experiments/
├── models/
├── results/
├── figures/
└── README.md
```

---

## Future Directions

Possible extensions include:

- quantum annealing implementations;
- alternative utility and redundancy metrics;
- adaptive RAM mapping strategies;
- applications to other weightless architectures;
- deployment on resource-constrained hardware.

---


---

## Authors

Developed by Natasha Costa da Fonseca and collaborators.
