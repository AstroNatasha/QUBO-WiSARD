"""Minimal count-aware WiSARD classifier for binarized tabular data.

This module is deliberately small. It exists so that the structural optimization
studied in this project (which bits address which RAM node) can be evaluated on a
real classifier, not so that it competes with a production WiSARD implementation.

Terminology follows docs/formulation.tex:

    N   number of encoded input bits
    R   number of RAM nodes
    n   address size of one RAM node, with N = R * n
    S_r the set of bit indices assigned to RAM r

A *mapping* is represented in two interchangeable ways:

    partition : tuple of R tuples, partition[r] = sorted bit indices of RAM r
    labels    : integer array of length N, labels[i] = RAM index of bit i

Only balanced partitions (every RAM holds exactly n bits) are considered, which is
the cardinality constraint of the formulation.
"""

from __future__ import annotations

import numpy as np

# A dense count table has shape (n_classes, R, 2 ** n). Address sizes used in this
# project are small (n <= 6), so dense storage is both simpler and faster than
# dictionaries. This guard stops a caller from accidentally allocating gigabytes.
MAX_ADDRESS_SIZE = 20

# Above this address size the "auto" backend switches from dense tables to sparse
# ones. 2**16 slots per (class, RAM) is still cheap; 2**20 is not.
DENSE_BACKEND_MAX = 16


# ---------------------------------------------------------------------------
# mapping helpers
# ---------------------------------------------------------------------------

def labels_to_partition(labels, n_rams):
    """Convert a bit -> RAM label array into a partition (tuple of tuples)."""
    labels = np.asarray(labels, dtype=int)
    return tuple(
        tuple(int(i) for i in np.flatnonzero(labels == r)) for r in range(n_rams)
    )


def partition_to_labels(partition, n_bits):
    """Convert a partition into a bit -> RAM label array."""
    labels = np.full(n_bits, -1, dtype=int)
    for r, group in enumerate(partition):
        for i in group:
            labels[i] = r
    if np.any(labels < 0):
        raise ValueError("partition does not cover every bit")
    return labels


def check_partition(partition, n_bits, address_size):
    """Raise ValueError unless `partition` is a balanced partition of the bits."""
    seen = [i for group in partition for i in group]
    if sorted(seen) != list(range(n_bits)):
        raise ValueError(
            f"partition must cover each of the {n_bits} bits exactly once, got {partition}"
        )
    for r, group in enumerate(partition):
        if len(group) != address_size:
            raise ValueError(
                f"RAM {r} holds {len(group)} bits, expected address size {address_size}"
            )


def random_partition(n_bits, n_rams, address_size, rng):
    """Draw a uniformly random balanced partition of the bits."""
    if n_bits != n_rams * address_size:
        raise ValueError("n_bits must equal n_rams * address_size")
    order = rng.permutation(n_bits)
    return tuple(
        tuple(sorted(int(i) for i in order[r * address_size:(r + 1) * address_size]))
        for r in range(n_rams)
    )


# ---------------------------------------------------------------------------
# addressing
# ---------------------------------------------------------------------------

def compute_addresses(X_bits, partition):
    """Map each sample to one integer address per RAM node.

    Parameters
    ----------
    X_bits : (n_samples, n_bits) array of 0/1
    partition : tuple of R tuples of bit indices

    Returns
    -------
    (n_samples, R) integer array of addresses.
    """
    X_bits = np.asarray(X_bits, dtype=np.uint8)
    n_samples = X_bits.shape[0]
    addresses = np.zeros((n_samples, len(partition)), dtype=np.int64)
    for r, group in enumerate(partition):
        # Bit j of the group contributes 2**j. The group order is fixed by the
        # partition, so the same mapping always yields the same addresses.
        weights = (1 << np.arange(len(group), dtype=np.int64))
        addresses[:, r] = X_bits[:, list(group)].astype(np.int64) @ weights
    return addresses


# ---------------------------------------------------------------------------
# sparse storage
# ---------------------------------------------------------------------------

class SparseCountTable:
    """Sparse replacement for the dense (n_classes, n_rams, 2**n) count table.

    For each (class, RAM) pair it keeps only the addresses actually observed in
    training, as sorted keys plus counts, and looks them up by binary search. An
    address never seen returns 0, exactly as the dense table would have held, so
    the mathematics is unchanged and only the storage layout differs.

    This is what makes address_size = 20 possible: the dense table would need
    2**20 = 1048576 slots per (class, RAM), while the number of distinct observed
    addresses is at most the number of training samples.

    Mirrors SparseRAMMemory in src/qubo_wizard/wisard.py, which the tabular
    protocol of this repository uses.
    """

    def __init__(self, n_classes, n_rams):
        self.n_classes = n_classes
        self.n_rams = n_rams
        self._keys = [[None] * n_rams for _ in range(n_classes)]
        self._vals = [[None] * n_rams for _ in range(n_classes)]

    def set_ram(self, c_idx, ram_id, keys, vals):
        self._keys[c_idx][ram_id] = keys
        self._vals[c_idx][ram_id] = vals

    def counts(self, c_idx, ram_id, addr):
        """Raw counts (int64) for an array of addresses at one (class, RAM)."""
        keys = self._keys[c_idx][ram_id]
        out = np.zeros(addr.shape[0], dtype=np.int64)
        if keys is None or keys.size == 0:
            return out
        pos = np.searchsorted(keys, addr)
        valid = pos < keys.size
        pos_safe = np.where(valid, pos, 0)
        match = valid & (keys[pos_safe] == addr)
        out[match] = self._vals[c_idx][ram_id][pos_safe[match]]
        return out


# ---------------------------------------------------------------------------
# classifier
# ---------------------------------------------------------------------------

class CountWiSARD:
    """Count-aware WiSARD.

    Each (class, RAM) pair owns a table of access counts indexed by address. Two
    scoring modes are provided:

    ``mode="count"``
        The response of a class is the sum over RAM nodes of the stored counts at
        the query addresses, normalized by the number of training samples of that
        class. This is the count-aware behaviour and is the default.

    ``mode="binary"``
        The classic WiSARD response: the number of RAM nodes whose stored count at
        the query address is at least ``bleaching``.

    Parameters
    ----------
    partition : tuple of R tuples of bit indices
    address_size : int, address size n of each RAM node
    mode : {"count", "binary"}
    bleaching : int, count threshold used by ``mode="binary"``
    """

    def __init__(self, partition, address_size, mode="count", bleaching=1,
                 backend="auto"):
        if mode not in ("count", "binary"):
            raise ValueError(f"unknown mode {mode!r}")
        if backend not in ("auto", "dense", "sparse"):
            raise ValueError(f"unknown backend {backend!r}")
        self.partition = tuple(tuple(g) for g in partition)
        self.address_size = int(address_size)
        self.mode = mode
        self.bleaching = int(bleaching)
        # A dense table costs 2**address_size slots per (class, RAM); beyond a
        # modest address size that is untenable and the sparse backend is used.
        if backend == "auto":
            backend = "dense" if self.address_size <= DENSE_BACKEND_MAX else "sparse"
        if backend == "dense" and self.address_size > MAX_ADDRESS_SIZE:
            raise ValueError(
                f"address_size {address_size} exceeds MAX_ADDRESS_SIZE={MAX_ADDRESS_SIZE} "
                'for the dense backend; use backend="sparse"'
            )
        self.backend = backend
        self.classes_ = None
        self.counts_ = None
        self.class_sizes_ = None

    def fit(self, X_bits, y):
        X_bits = np.asarray(X_bits, dtype=np.uint8)
        y = np.asarray(y)
        n_bits = X_bits.shape[1]
        check_partition(self.partition, n_bits, self.address_size)

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_rams = len(self.partition)
        n_addresses = 1 << self.address_size

        self.class_sizes_ = np.zeros(n_classes, dtype=np.int64)
        addresses = compute_addresses(X_bits, self.partition)

        if self.backend == "dense":
            self.counts_ = np.zeros((n_classes, n_rams, n_addresses), dtype=np.int64)
            for c_idx, c in enumerate(self.classes_):
                rows = np.flatnonzero(y == c)
                self.class_sizes_[c_idx] = len(rows)
                for r in range(n_rams):
                    self.counts_[c_idx, r] = np.bincount(
                        addresses[rows, r], minlength=n_addresses
                    )
        else:
            self.counts_ = SparseCountTable(n_classes, n_rams)
            for c_idx, c in enumerate(self.classes_):
                rows = np.flatnonzero(y == c)
                self.class_sizes_[c_idx] = len(rows)
                for r in range(n_rams):
                    keys, vals = np.unique(addresses[rows, r], return_counts=True)
                    self.counts_.set_ram(c_idx, r, keys, vals.astype(np.int64))
        return self

    def decision_function(self, X_bits):
        """Return the (n_samples, n_classes) response matrix."""
        if self.counts_ is None:
            raise RuntimeError("call fit before predicting")
        X_bits = np.asarray(X_bits, dtype=np.uint8)
        addresses = compute_addresses(X_bits, self.partition)
        n_samples = X_bits.shape[0]
        n_classes = len(self.classes_)
        scores = np.zeros((n_samples, n_classes), dtype=float)

        for c_idx in range(n_classes):
            if self.backend == "dense":
                cols = [self.counts_[c_idx, r][addresses[:, r]]
                        for r in range(len(self.partition))]
            else:
                cols = [self.counts_.counts(c_idx, r, addresses[:, r])
                        for r in range(len(self.partition))]
            per_ram = np.stack(cols, axis=1)
            if self.mode == "count":
                # Normalizing by class size keeps an over-represented class from
                # winning on raw counts alone.
                denom = max(int(self.class_sizes_[c_idx]), 1)
                scores[:, c_idx] = per_ram.sum(axis=1) / denom
            else:
                scores[:, c_idx] = (per_ram >= self.bleaching).sum(axis=1)
        return scores

    def predict(self, X_bits):
        scores = self.decision_function(X_bits)
        # NOTE: ties are broken by the lowest class index, which is deterministic
        # but arbitrary. With mode="count" exact ties are rare; with mode="binary"
        # they are common, which is one reason count-aware scoring is the default.
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X_bits, y):
        return float(np.mean(self.predict(X_bits) == np.asarray(y)))


def accuracy_of_mapping(partition, address_size, X_train, y_train, X_test, y_test,
                        mode="count", bleaching=1, backend="auto"):
    """Train a CountWiSARD with the given mapping and return its test accuracy."""
    model = CountWiSARD(partition, address_size, mode=mode, bleaching=bleaching,
                        backend=backend)
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)
