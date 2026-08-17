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

    def __init__(self, partition, address_size, mode="count", bleaching=1):
        if mode not in ("count", "binary"):
            raise ValueError(f"unknown mode {mode!r}")
        if address_size > MAX_ADDRESS_SIZE:
            raise ValueError(
                f"address_size {address_size} exceeds MAX_ADDRESS_SIZE={MAX_ADDRESS_SIZE}; "
                "this minimal implementation uses dense count tables"
            )
        self.partition = tuple(tuple(g) for g in partition)
        self.address_size = int(address_size)
        self.mode = mode
        self.bleaching = int(bleaching)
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

        self.counts_ = np.zeros((n_classes, n_rams, n_addresses), dtype=np.int64)
        self.class_sizes_ = np.zeros(n_classes, dtype=np.int64)

        addresses = compute_addresses(X_bits, self.partition)
        for c_idx, c in enumerate(self.classes_):
            rows = np.flatnonzero(y == c)
            self.class_sizes_[c_idx] = len(rows)
            for r in range(n_rams):
                self.counts_[c_idx, r] = np.bincount(
                    addresses[rows, r], minlength=n_addresses
                )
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
            per_ram = np.stack(
                [self.counts_[c_idx, r][addresses[:, r]] for r in range(len(self.partition))],
                axis=1,
            )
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
                        mode="count", bleaching=1):
    """Train a CountWiSARD with the given mapping and return its test accuracy."""
    model = CountWiSARD(partition, address_size, mode=mode, bleaching=bleaching)
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)
