"""
RAM activation tensor construction.

The activation tensor A[s, c, r] encodes how strongly RAM r of class c
responded to sample s: it is the raw hit count from training memory,
i.e. how many training samples of class c produced that same RAM address.

This representation carries more information than a binary 0/1 flag:
a RAM address seen many times during training has a higher count and
should contribute more to utility estimation.

Memory layout expected from WiSARD: memory[c_idx, ram_id, address] — uint16.
"""

from __future__ import annotations

import numpy as np

try:
    from tqdm.auto import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

__all__ = ["build_activation_tensor"]


def _maybe_tqdm(iterable, desc: str = "", verbose: bool = False, **kwargs):
    if verbose and _HAS_TQDM:
        return _tqdm(iterable, desc=desc, leave=False, **kwargs)
    return iterable


def build_activation_tensor(
    model,
    X: np.ndarray,
    batch_size: int | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """
    Build the RAM activation tensor for a set of samples.

    For each sample s, class c, and RAM r:
        A[s, c, r] = model.memory[c, r, address(s, r)]

    where address(s, r) is the integer address that sample s maps to in RAM r.

    Parameters
    ----------
    model : WiSARD
        A fitted WiSARD instance. Must have .memory, .classes_, .n_rams.
    X : ndarray [n_samples, input_size], uint8
        Binary input samples (same format used for fit/predict).
    batch_size : int | None
        Number of samples per batch. None processes all samples at once.
        Use batching for very large X to control peak memory usage.
    verbose : bool
        Show tqdm progress bar over batches (requires tqdm).

    Returns
    -------
    A : ndarray [n_samples, n_classes, n_rams], float32
    """
    n_samples = X.shape[0]
    n_classes = len(model.classes_)
    n_rams = model.n_rams

    A = np.zeros((n_samples, n_classes, n_rams), dtype=np.float32)

    _batch = batch_size if batch_size is not None else n_samples

    for start in _maybe_tqdm(
        range(0, n_samples, _batch), desc="Building activation tensor", verbose=verbose
    ):
        end = min(start + _batch, n_samples)
        addresses = model._addresses_all_rams(X[start:end])  # [batch, n_rams]

        for ram_id in range(n_rams):
            addr = addresses[:, ram_id]
            # memory[:, ram_id, addr] → [n_classes, batch]; transpose to [batch, n_classes]
            A[start:end, :, ram_id] = model.memory[:, ram_id, addr].T

    return A
