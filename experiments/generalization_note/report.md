# Generalization Beyond WiSARD — Conceptual Note

**Status:** conceptual note only. No code, no experiments. This answers
Priscila's question #3: could the QUBO-WiSARD methodology generalize to other ML
models?

---

## 1. The generalization criterion

QUBO-WiSARD is not really "about" WiSARD. It is a method for **structural
selection**: given a trained model made of interchangeable discrete parts, choose
a subset of those parts that

1. maximizes a per-part **discriminative utility** `U`,
2. penalizes **redundancy** `R_{r,s}` between selected parts,
3. respects a **cardinality / sparsity** target `k`,

by minimizing the QUBO

    E(w) = −α Σ_r U_r w_r  +  β Σ_{r<s} R_{r,s} w_r w_s  +  λ(Σ_r w_r − k)².

The method therefore transfers to **any model that satisfies one criterion**:

> **The model must contain discrete structural components that can be selected,
> pruned, activated, or removed** — such that each component maps to one binary
> variable `w_r ∈ {0,1}`, and one can define (a) a utility per component and
> (b) a pairwise redundancy between components.

If those three ingredients — binary on/off parts, a utility score, a pairwise
interaction — exist, the *same* QUBO applies. Nothing in the formulation is
specific to RAM nodes.

---

## 2. Candidate analogues

For each, the mapping is: **what is `w_r`? what is `U_r`? what is `R_{r,s}`?**

| Setting | Binary variable `w_r` | Utility `U_r` | Redundancy `R_{r,s}` |
|---|---|---|---|
| **Feature selection** | keep feature `r` | feature relevance (MI, margin, importance) | feature–feature correlation / mutual information |
| **Sensor selection** | activate sensor `r` | information gain of sensor | spatial/signal correlation between sensors |
| **Prototype selection** | keep exemplar `r` (k-NN, RBF centers) | per-prototype classification contribution | similarity / coverage overlap between prototypes |
| **Decision-tree node selection** | keep node/branch `r` | node purity gain / usage | co-activation on the same samples |
| **Ensemble member selection** | keep model `r` (bagging/boosting/forest) | member accuracy / margin | prediction-error correlation between members |
| **Pruning of lightweight NNs** | keep neuron/channel/filter `r` | activation magnitude / saliency | activation correlation between units |

In every row the structure is identical to the WiSARD case: a bank of
interchangeable parts, each scored, each pairwise-comparable — exactly the QUBO's
three ingredients. **Ensemble-member selection and feature selection are the most
immediate transfers**, because utility and redundancy are already standard,
well-defined quantities there (member accuracy + error-correlation; relevance +
feature-correlation), and both are classic combinatorial-selection problems that
map to a QUBO with essentially no new modeling.

---

## 3. Why WiSARD is the natural first case study

WiSARD is the cleanest possible instance of the criterion, for four reasons:

1. **RAM nodes *are* binary variables.** Each discriminator is literally a bank of
   `R` independent RAM nodes. Selecting a subset of RAMs is already a
   yes/no-per-node decision, so the mapping `RAM r ↔ w_r ∈ {0,1}` is exact and
   requires **no relaxation** — unlike neuron pruning (where "importance" is
   continuous and thresholding is heuristic) or feature selection (where features
   may interact nonlinearly). The discreteness is native, not imposed.
2. **Utility and redundancy are directly computable** from the model's own
   activation tensor (see [`src/qubo_wizard/utility.py`](../../src/qubo_wizard/utility.py)
   and [`redundancy.py`](../../src/qubo_wizard/redundancy.py)) — no gradients, no
   retraining, no surrogate model.
3. **Per-class decomposition.** WiSARD builds one discriminator per class, so the
   selection factors into `n_classes` independent QUBOs of `R` variables each —
   small, parallelizable problems that are ideal for validating the method before
   scaling to a single large coupled QUBO (as an ensemble or a big network would
   require).
4. **Interpretability.** Because classification is memory lookups rather than
   learned weights, a selected RAM subset is directly inspectable — you can see
   *which* pattern detectors survived, which makes the method's behavior legible
   in a way that pruned dense-network weights are not.

In short: WiSARD gives the QUBO its variables "for free." That is why it is the
right proving ground — success here isolates the *selection* idea from the
confound of how you discretize a fundamentally continuous model.

---

## 4. What would need to change to generalize

The QUBO machinery is model-agnostic; three things are model-specific and must be
re-defined per target:

- **Utility `U_r`** — a scoring function appropriate to the model (e.g. member
  accuracy for ensembles, saliency for NN channels). This is the main modeling
  effort.
- **Redundancy `R_{r,s}`** — a pairwise interaction (error correlation, activation
  correlation, coverage overlap). Defines the QUBO's off-diagonal.
- **Problem decomposition** — WiSARD's per-class split may not exist elsewhere;
  ensembles/feature-selection give a **single** QUBO over all components, whose
  size (and thus solve cost) grows with the number of parts, per the same
  `R(R−1)/2` coupler scaling documented in the
  [cost summary](../optimization_cost_summary/report.md).

**Bottom line:** the methodology generalizes cleanly to any model with
selectable discrete parts, a per-part utility, and a pairwise redundancy. WiSARD
is the ideal first case study because its RAM nodes provide those binary
variables natively; ensemble-member and feature selection are the most promising
next targets.
