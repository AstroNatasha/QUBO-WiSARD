"""
WiSARD weightless neural network classifier.

Vectorized implementation extracted from the final notebook experiment (cells 34/37).

Memory backend: SparseRAMMemory. Conceptually the count table is
memory[class_idx, ram_id, address] with shape (n_classes, n_rams, 2^address_size),
dtype uint16, but it is stored SPARSELY — only the addresses actually observed in
training are kept (as sorted key/value arrays per (class, RAM)). Unobserved
addresses return count 0, so results are numerically identical to a dense array,
while memory scales with the number of observed addresses (≤ n_train) instead of
2^address_size. This makes large address sizes (e.g. a=28 → 2^28 addresses/RAM)
feasible: the dense layout would need ~140 GB, the sparse one a few MB.

Access patterns provided (all return the same values a dense lookup would):
  - all_classes(ram_id, addr)        → [n_classes, len(addr)]  (used by scoring/activation)
  - class_rams(c_idx, ram_ids, cols) → [n_active, n_batch]     (used by sparse inference)

Binarization/thresholding is a preprocessing step — the class expects uint8 binary input.
"""

from __future__ import annotations

import numpy as np

try:
    from tqdm.auto import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

__all__ = ["WiSARD", "SparseRAMMemory"]


def _maybe_tqdm(iterable, desc: str = "", verbose: bool = True, **kwargs):
    if verbose and _HAS_TQDM:
        return _tqdm(iterable, desc=desc, leave=False, **kwargs)
    return iterable


class SparseRAMMemory:
    """
    Sparse replacement for the dense (n_classes, n_rams, 2^address_size) count table.

    For each (class, RAM) pair it stores only the addresses observed during
    training, as two parallel arrays:
        keys : sorted uint32 addresses that were seen
        vals : uint16 hit counts for those addresses (capped at 65535)

    Lookups use binary search (np.searchsorted). Any address not present returns
    count 0 — exactly what the dense array would have held. The stored size is
    therefore proportional to the number of distinct observed addresses
    (at most n_train per RAM) rather than 2^address_size.

    The mathematical content is identical to the dense backend; only the storage
    layout changes.
    """

    def __init__(self, n_classes: int, n_rams: int,
                 response: str = "count", bleach: int = 1) -> None:
        self.n_classes = n_classes
        self.n_rams = n_rams
        # Response transform applied to looked-up counts:
        #   "count"  -> raw training-occurrence counts (default; legacy behaviour)
        #   "binary" -> classical WiSARD/bleaching response: 1 if count >= bleach,
        #               else 0. With bleach=1 this is the standard binary response.
        if response not in ("count", "binary"):
            raise ValueError(f"response must be 'count' or 'binary', got {response!r}")
        self.response = response
        self.bleach = int(bleach)
        # _keys[c][r] / _vals[c][r] are 1-D numpy arrays (or None until set).
        self._keys: list[list] = [[None] * n_rams for _ in range(n_classes)]
        self._vals: list[list] = [[None] * n_rams for _ in range(n_classes)]

    def set_ram(self, c_idx: int, ram_id: int, keys: np.ndarray, vals: np.ndarray) -> None:
        """Store the observed (address, count) pairs for one (class, RAM)."""
        self._keys[c_idx][ram_id] = keys
        self._vals[c_idx][ram_id] = vals

    def _counts(self, c_idx: int, ram_id: int, addr: np.ndarray) -> np.ndarray:
        """Response (uint32) for an array of addresses at one (class, RAM).

        Returns raw counts when response=="count"; returns the binary/bleaching
        response 1[count >= bleach] when response=="binary".
        """
        keys = self._keys[c_idx][ram_id]
        out = np.zeros(addr.shape[0], dtype=np.uint32)
        if keys is None or keys.size == 0:
            return out
        vals = self._vals[c_idx][ram_id]
        pos = np.searchsorted(keys, addr)
        valid = pos < keys.size
        pos_safe = np.where(valid, pos, 0)
        match = valid & (keys[pos_safe] == addr)
        out[match] = vals[pos_safe[match]]
        if self.response == "binary":
            out = (out >= self.bleach).astype(np.uint32)
        return out

    def all_classes(self, ram_id: int, addr: np.ndarray) -> np.ndarray:
        """
        Counts for one RAM across all classes.

        Equivalent to dense `memory[:, ram_id, addr]`.

        Returns
        -------
        ndarray [n_classes, len(addr)], uint32
        """
        out = np.zeros((self.n_classes, addr.shape[0]), dtype=np.uint32)
        for c_idx in range(self.n_classes):
            out[c_idx] = self._counts(c_idx, ram_id, addr)
        return out

    def class_rams(
        self, c_idx: int, ram_ids: np.ndarray, addr_cols: np.ndarray
    ) -> np.ndarray:
        """
        Counts for a set of RAMs of one class, one address column per RAM.

        Equivalent to dense `memory[c_idx][ram_ids[:, None], addr_cols.T]`.

        Parameters
        ----------
        c_idx : int
        ram_ids : ndarray [n_active]
        addr_cols : ndarray [n_batch, n_active]
            addr_cols[:, i] are the addresses for RAM ram_ids[i].

        Returns
        -------
        hits : ndarray [n_active, n_batch], uint32
        """
        n_active = ram_ids.shape[0]
        n_batch = addr_cols.shape[0]
        hits = np.zeros((n_active, n_batch), dtype=np.uint32)
        for i in range(n_active):
            hits[i] = self._counts(c_idx, int(ram_ids[i]), addr_cols[:, i])
        return hits

    @property
    def n_entries(self) -> int:
        """Total number of stored (address, count) pairs across all (class, RAM)."""
        return int(sum(
            k.size for row in self._keys for k in row if k is not None
        ))

    @property
    def nbytes(self) -> int:
        """Approximate bytes used by the stored key/value arrays."""
        total = 0
        for row_k, row_v in zip(self._keys, self._vals):
            for k, v in zip(row_k, row_v):
                if k is not None:
                    total += k.nbytes + v.nbytes
        return total

    def __repr__(self) -> str:
        return (
            f"SparseRAMMemory(n_classes={self.n_classes}, n_rams={self.n_rams}, "
            f"entries={self.n_entries}, ~{self.nbytes / 1e6:.2f} MB)"
        )


class WiSARD:
    """
    WiSARD (Wilkes, Stonham, Aleksander Recognition Device) classifier.

    Classifies binary patterns using a set of randomly addressed RAM nodes.
    Each RAM stores hit counts per address observed during training.
    Inference aggregates RAM responses across all active nodes per class.

    Parameters
    ----------
    input_size : int
        Number of input bits. For EMNIST 28x28: 784.
    address_size : int
        Bits per RAM address. Determines RAM count R = input_size // address_size
        and capacity 2^address_size addresses per RAM.
        With input_size=784 and address_size=10: R=78 RAMs, 1024 addresses each.
    seed : int
        Seed for the random input permutation that assigns bits to RAMs.
    n_classes : int | None
        Optional expected number of classes. If provided, validated at fit time.
    """

    def __init__(
        self,
        input_size: int,
        address_size: int = 10,
        seed: int = 42,
        n_classes: int | None = None,
        response: str = "count",
        bleach: int = 1,
    ) -> None:
        self.input_size = input_size
        self.address_size = address_size
        self.seed = seed
        self.n_classes = n_classes
        # Response function used at lookup time. "count" reproduces the legacy
        # frequency-count behaviour; "binary" gives the classical WiSARD/bleaching
        # response 1[count >= bleach]. This affects scoring, the activation tensor,
        # and sparse inference uniformly, since they all read through the memory.
        if response not in ("count", "binary"):
            raise ValueError(f"response must be 'count' or 'binary', got {response!r}")
        self.response = response
        self.bleach = int(bleach)

        rng = np.random.default_rng(seed)
        indices = np.arange(input_size)
        rng.shuffle(indices)

        # Discard leftover bits that don't fill a complete RAM
        usable = (input_size // address_size) * address_size
        indices = indices[:usable]

        self.tuples: np.ndarray = indices.reshape(-1, address_size)  # [n_rams, address_size]
        self.n_rams: int = self.tuples.shape[0]
        self.powers: np.ndarray = (2 ** np.arange(address_size)).astype(np.uint32)

        self.classes_: np.ndarray | None = None
        self.class_to_idx: dict[int, int] | None = None
        self.memory: SparseRAMMemory | None = None

    # ------------------------------------------------------------------
    # Core address computation
    # ------------------------------------------------------------------

    def _addresses_all_rams(self, X: np.ndarray) -> np.ndarray:
        """
        Compute RAM addresses for all samples and all RAMs simultaneously.

        Each RAM converts its slice of input bits into an integer address via
        binary weighting: addr = sum(bit_i * 2^i).

        Parameters
        ----------
        X : ndarray [n_samples, input_size], uint8

        Returns
        -------
        addresses : ndarray [n_samples, n_rams], uint32
        """
        n_samples = X.shape[0]
        addresses = np.empty((n_samples, self.n_rams), dtype=np.uint32)

        for ram_id in range(self.n_rams):
            bits = X[:, self.tuples[ram_id]]          # [n_samples, address_size]
            addresses[:, ram_id] = bits @ self.powers  # dot product → integer address

        return addresses

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> "WiSARD":
        """
        Train the WiSARD classifier.

        For each (class, RAM) pair, counts how many training samples of that class
        produced each possible address. Counts are capped at uint16 max (65535).

        Parameters
        ----------
        X : ndarray [n_samples, input_size], uint8
            Binary input — must be pre-binarized before calling fit.
        y : ndarray [n_samples,], int
            Class labels.
        verbose : bool
            Show tqdm progress bar during training (requires tqdm).

        Returns
        -------
        self
        """
        self.classes_ = np.unique(y)
        self.class_to_idx = {int(c): i for i, c in enumerate(self.classes_)}

        if self.n_classes is not None and len(self.classes_) != self.n_classes:
            raise ValueError(
                f"Expected {self.n_classes} classes, found {len(self.classes_)} in y."
            )

        n_classes = len(self.classes_)
        max_count = np.iinfo(np.uint16).max

        # Sparse backend: only observed addresses are stored, so memory does not
        # scale with 2^address_size. The stored counts are identical to what a
        # dense bincount-with-cap would have produced. The response transform
        # (count vs binary/bleaching) is applied at lookup time.
        self.memory = SparseRAMMemory(
            n_classes, self.n_rams, response=self.response, bleach=self.bleach
        )

        addresses = self._addresses_all_rams(X)  # [n_samples, n_rams]

        for ram_id in _maybe_tqdm(range(self.n_rams), desc="Training", verbose=verbose):
            addr_ram = addresses[:, ram_id]  # [n_samples]

            for c in self.classes_:
                c_idx = self.class_to_idx[int(c)]
                addr_c = addr_ram[y == c]

                if addr_c.size == 0:
                    self.memory.set_ram(
                        c_idx, ram_id,
                        np.empty(0, dtype=np.uint32),
                        np.empty(0, dtype=np.uint16),
                    )
                    continue

                # Unique addresses come back sorted → ready for binary search.
                keys, counts = np.unique(addr_c, return_counts=True)
                counts = np.minimum(counts, max_count).astype(np.uint16)
                self.memory.set_ram(c_idx, ram_id, keys.astype(np.uint32), counts)

        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _scores_batch(self, X_batch: np.ndarray) -> np.ndarray:
        """
        Compute raw RAM response scores for a single batch.

        Returns
        -------
        scores : ndarray [n_samples, n_classes], uint32
        """
        addresses = self._addresses_all_rams(X_batch)
        n_samples = X_batch.shape[0]
        n_classes = len(self.classes_)

        scores = np.zeros((n_samples, n_classes), dtype=np.uint32)

        for ram_id in range(self.n_rams):
            addr = addresses[:, ram_id]
            # all_classes → [n_classes, n_samples]; transpose to add to scores
            scores += self.memory.all_classes(ram_id, addr).T

        return scores

    def predict_scores(
        self,
        X: np.ndarray,
        batch_size: int = 512,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Compute raw RAM response scores for all samples.

        Scores represent the aggregate activation of each class's RAM nodes.
        Column order follows self.classes_.

        Parameters
        ----------
        X : ndarray [n_samples, input_size], uint8
        batch_size : int
        verbose : bool

        Returns
        -------
        scores : ndarray [n_samples, n_classes], uint32
        """
        chunks = [
            self._scores_batch(X[start: min(start + batch_size, len(X))])
            for start in _maybe_tqdm(
                range(0, len(X), batch_size), desc="Scoring", verbose=verbose
            )
        ]
        return np.concatenate(chunks)

    def predict(
        self,
        X: np.ndarray,
        batch_size: int = 512,
        verbose: bool = True,
    ) -> np.ndarray:
        """
        Predict class labels for all samples.

        Parameters
        ----------
        X : ndarray [n_samples, input_size], uint8
        batch_size : int
        verbose : bool

        Returns
        -------
        predictions : ndarray [n_samples,]
            Predicted class labels, same dtype as y passed to fit.
        """
        scores = self.predict_scores(X, batch_size=batch_size, verbose=verbose)
        return self.classes_[np.argmax(scores, axis=1)]
