"""
Sparse inference and random baseline for QUBO-WiSARD.

Sparse inference only computes scores for RAMs that are active (weight=1)
in the binary selection matrix. For each class, inactive RAMs are skipped
entirely — their addresses are never looked up in memory.

Core indexing trick (per class c, per batch):
    active_rams  = np.where(weights[c])[0]        # [n_active]
    addr_active  = addresses[:, active_rams]       # [n_batch, n_active]
    memory_c     = model.memory[c]                 # [n_rams, n_addresses]

    hits = memory_c[active_rams[:, None], addr_active.T]
    #   active_rams[:, None] : [n_active, 1]
    #   addr_active.T        : [n_active, n_batch]
    #   → hits               : [n_active, n_batch]

    scores[:, c] = hits.sum(axis=0, dtype=np.uint32)

This is equivalent to the Numba loop in the notebook but uses pure NumPy
vectorised indexing. No Numba dependency required.
"""

from __future__ import annotations

import numpy as np

try:
    from tqdm.auto import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

__all__ = ["predict_sparse", "random_baseline_weights"]


def _maybe_tqdm(iterable, desc: str = "", verbose: bool = True, **kwargs):
    if verbose and _HAS_TQDM:
        return _tqdm(iterable, desc=desc, leave=False, **kwargs)
    return iterable


def predict_sparse(
    model,
    X: np.ndarray,
    weights: np.ndarray,
    batch_size: int = 512,
    verbose: bool = True,
) -> np.ndarray:
    """
    Predict class labels using only the selected (active) RAMs per class.

    Each class uses its own subset of RAMs defined by the binary weights matrix.
    Inactive RAMs (weight=0) contribute zero to the score and are not accessed
    in memory — the lookup is skipped entirely via np.where.

    Parameters
    ----------
    model : WiSARD
        A fitted WiSARD instance.
    X : ndarray [n_samples, input_size], uint8
        Binary input samples.
    weights : ndarray [n_classes, n_rams], uint8
        Binary selection matrix from a QUBO solver or random baseline.
        weights[c, r] = 1 means RAM r is active for class c.
    batch_size : int
        Samples per batch.
    verbose : bool
        Show tqdm progress bar (requires tqdm).

    Returns
    -------
    predictions : ndarray [n_samples]
        Predicted class labels, same dtype as model.classes_.
    """
    n_classes = len(model.classes_)
    n_rams = model.n_rams

    # Precompute active RAM indices per class — done once outside the batch loop
    active_by_class = {
        c_idx: np.where(weights[c_idx])[0]
        for c_idx in range(n_classes)
    }

    all_preds = []

    for start in _maybe_tqdm(
        range(0, len(X), batch_size), desc="Sparse inference", verbose=verbose
    ):
        end = min(start + batch_size, len(X))
        X_batch = X[start:end]
        n_batch = X_batch.shape[0]

        # Addresses for ALL RAMs — cheap and shared across all classes
        addresses = model._addresses_all_rams(X_batch)  # [n_batch, n_rams]

        scores = np.zeros((n_batch, n_classes), dtype=np.uint32)

        for c_idx in range(n_classes):
            active_rams = active_by_class[c_idx]
            if len(active_rams) == 0:
                continue

            addr_active = addresses[:, active_rams]        # [n_batch, n_active]
            memory_c    = model.memory[c_idx]              # [n_rams, n_addresses]

            # Vectorised lookup for all active RAMs of this class:
            #   active_rams[:, None] : [n_active, 1]
            #   addr_active.T        : [n_active, n_batch]
            #   → hits               : [n_active, n_batch]  (uint16 values)
            hits = memory_c[active_rams[:, None], addr_active.T]
            scores[:, c_idx] = hits.sum(axis=0, dtype=np.uint32)

        pred_idx = np.argmax(scores, axis=1)
        all_preds.append(model.classes_[pred_idx])

    return np.concatenate(all_preds)


def random_baseline_weights(
    n_classes: int,
    n_rams: int,
    k_ratio: float,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a random RAM selection as an experimental baseline.

    For each class, selects exactly k = floor(k_ratio × n_rams) RAMs uniformly
    at random without replacement. This is the null hypothesis: QUBO selection
    should outperform random selection at the same compression level.

    Parameters
    ----------
    n_classes : int
    n_rams : int
    k_ratio : float
        Fraction of RAMs to keep. k = max(1, floor(k_ratio × n_rams)).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    weights : ndarray [n_classes, n_rams], uint8
        Binary selection matrix. Each row has exactly k ones.
    """
    k = max(1, int(k_ratio * n_rams))
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_classes, n_rams), dtype=np.uint8)

    for c in range(n_classes):
        idx = rng.choice(n_rams, size=k, replace=False)
        weights[c, idx] = 1

    return weights
