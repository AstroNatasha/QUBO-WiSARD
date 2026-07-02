# QUBO-WiSARD — Old vs New protocol report

- **OLD**: emnist_digits, address_size=10 → 78 RAMs/class
- **NEW**: mnist, address_size=28 → 28 RAMs/class

Only two knobs changed (dataset + address_size). The QUBO objective, weights (α=3.0, β=0.2, λ=1.5), solver (SA, 500 reads × 2000 sweeps), seeds and k_ratios are identical.

## Comparison table

| Setting | Dataset | Address Size | RAMs/Class | Accuracy | Compression |
| --- | --- | --- | --- | --- | --- |
| WiSARD Baseline | emnist_digits | 10 | 78 | 0.6691 ± 0.0226 | 0% |
| QUBO-WiSARD (k=0.6) | emnist_digits | 10 | 45.9 | 0.6555 ± 0.0410 | 41.1% |
| Random Selection (k=0.6) | emnist_digits | 10 | 46.0 | 0.6393 ± 0.0487 | 41.0% |
| QUBO-WiSARD (k=0.8) | emnist_digits | 10 | 61.0 | 0.6609 ± 0.0335 | 21.8% |
| Random Selection (k=0.8) | emnist_digits | 10 | 62.0 | 0.6533 ± 0.0319 | 20.5% |
| QUBO-WiSARD (k=0.9) | emnist_digits | 10 | 69.0 | 0.6762 ± 0.0249 | 11.5% |
| Random Selection (k=0.9) | emnist_digits | 10 | 70.0 | 0.6616 ± 0.0304 | 10.3% |
| WiSARD Baseline | mnist | 28 | 28 | 0.6300 ± 0.0435 | 0% |
| QUBO-WiSARD (k=0.6) | mnist | 28 | 16.0 | 0.5952 ± 0.0498 | 42.9% |
| Random Selection (k=0.6) | mnist | 28 | 16.0 | 0.5731 ± 0.0511 | 42.9% |
| QUBO-WiSARD (k=0.8) | mnist | 28 | 21.9 | 0.6134 ± 0.0460 | 21.8% |
| Random Selection (k=0.8) | mnist | 28 | 22.0 | 0.6009 ± 0.0551 | 21.4% |
| QUBO-WiSARD (k=0.9) | mnist | 28 | 24.2 | 0.6191 ± 0.0473 | 13.7% |
| Random Selection (k=0.9) | mnist | 28 | 25.0 | 0.6138 ± 0.0461 | 10.7% |

## Impact on QUBO size (computed from the run)

| Metric | OLD (a=10) | NEW (a=28) | Change |
| --- | --- | --- | --- |
| RAMs / class = QUBO vars / class | 78 | 28 | −64.1% |
| QUBO vars total (×10 classes) | 780 | 280 | −64.1% |
| Quadratic terms (couplers) / class | 3003 | 378 | −87.4% |
| Search space / class | 2^78 | 2^28 | ÷2^50 (≈100.0000000000%) |
| Dense WiSARD memory (theoretical) | 1.60 MB | 150.3 GB | infeasible dense → solved via sparse backend |

## Timing (mean over seeds)

| Metric | OLD | NEW |
| --- | --- | --- |
| Train time (s) | 0.102 | 0.064 |
| QUBO solve time per (k,seed), 10 classes (s) | 32.068 | 6.433 |
| QUBO solve time per class (s) | 3.2068 | 0.6433 |
| Total wall time (min) | 7.603 | 1.666 |

## Accuracy (best QUBO config)

- OLD baseline 0.6691 → best QUBO 0.6762 (κ=0.9)
- NEW baseline 0.6300 → best QUBO 0.6191 (κ=0.9)

## Quantum-computing feasibility (variable counts from code)

The RAM-selection QUBO is one fully-connected problem per class (complete graph K_n, n = RAMs/class).

**Quantum annealers (e.g. D-Wave).** The logical problem is a clique K_n. OLD needs K_78 (3003 couplers); NEW needs K_28 (378 couplers). Both embed on current Pegasus-topology hardware (largest embeddable clique ≈ 180), but minor-embedding a clique costs ~n²/4 physical qubits, so the NEW problem uses roughly 7.8× fewer physical qubits and chains, improving embeddability and reducing chain-break noise.

**Gate-model (QAOA).** Qubits per QAOA circuit = QUBO variables = n. NEW uses 28 qubits vs OLD's 78; two-qubit gates per QAOA layer ∝ couplers, so −87.4% entangling gates per layer. 28 qubits is within reach of current noisy gate-model devices, whereas a fully-connected 78-variable QAOA circuit is not reliably executable at useful depth today.

**Scalability.** With fixed 784 inputs, RAMs/class = 784/a, so the QUBO shrinks as a grows. The classical bottleneck is the WiSARD memory (dense 2^a, e.g. 140 GB at a=28) — resolved here with a sparse backend that stores only observed addresses (a few MB).

## Differences observed

- Best QUBO accuracy is **lower** on NEW (0.6191) vs OLD (0.6762).
- NEW cuts QUBO variables by **64.1%** and couplers by **87.4%**.
- Larger address_size means each RAM sees a 28-bit pattern: more specific addresses, fewer RAMs, coarser ensemble.

## Advantages of the NEW protocol (MNIST, a=28)

- Dramatically smaller QUBO → genuinely runnable on near-term gate-model and more efficiently on annealers.
- MNIST is the canonical, widely-recognised baseline (cleaner comparison for a paper).
- Fewer variables ⇒ smaller search space ⇒ SA/quantum converge faster.

## Disadvantages of the NEW protocol

- Larger address_size makes each RAM more selective; without the sparse backend it is classically infeasible (2^28 dense table).
- Fewer RAMs = less redundancy for the QUBO to exploit; the utility/redundancy trade-off operates over a smaller pool.
- Generalisation per-RAM can be more brittle (each address seen by fewer samples).

## Recommendation

**Report both.** NEW is far better for quantum feasibility (−64.1% variables) but loses 0.0571 accuracy vs OLD; lead with NEW for the quantum story and keep OLD as the high-accuracy reference.
