#!/usr/bin/env python3
"""
Bloom filter RAM nodes: a drop-in memory backend for the WiSARD used here.

Bloom WiSARD (Santiago et al., ESANN 2019; Neurocomputing 416, 2020) replaces the
lookup table of each RAM node with a Bloom filter, trading an exact membership
test for a probabilistic one. This module implements that substitution against
the interface `qubo_wizard.wisard.SparseRAMMemory` exposes, so the model, the
activation tensor, the utility and redundancy statistics and the QUBO are all
reached without modification.

Two things separate this from the sorted-array and dictionary backends, and both
matter for how results must be read:

1. It is NOT an equivalence. A Bloom filter admits false positives, so a node
   fires on addresses it never saw. Predictions therefore differ from the exact
   backend by construction, and every reference number (Full, Random, QUBO) has
   to be recomputed inside the Bloom regime rather than borrowed from the exact
   one.

2. It only supports the binary response. A plain Bloom filter answers set
   membership and cannot return an occurrence count, so `response="count"` and
   bleaching above 1 are refused rather than silently approximated. The
   protocol of this paper uses `response="binary"` with `bleach=1`, which is
   exactly a membership query, so nothing is given up here.

Hashing is the H3 family, as in BTHOWeN: for an address of `address_size` bits,
each hash keeps one random value per input bit and XORs the values whose bit is
set. It is a linear map over GF(2), cheap in hardware (an XOR tree), and the
filter length must be a power of two so that the XOR stays in range.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BloomRAMMemory", "theoretical_fp_rate", "optimal_k"]


def theoretical_fp_rate(n_items: int, m_bits: int, k_hashes: int) -> float:
    """Standard Bloom false-positive rate, (1 - e^{-kn/m})^k."""
    if n_items <= 0:
        return 0.0
    return float((1.0 - np.exp(-k_hashes * n_items / m_bits)) ** k_hashes)


def optimal_k(n_items: int, m_bits: int) -> int:
    """The k minimising the false-positive rate for given n and m: (m/n) ln 2."""
    if n_items <= 0:
        return 1
    return max(1, int(round((m_bits / n_items) * np.log(2.0))))


class BloomRAMMemory:
    """Bloom filter replacement for SparseRAMMemory.

    Each (class, RAM) pair holds one filter of `m_bits` bits, so the stored size
    is fixed per node rather than proportional to how many addresses that node
    observed. That is the hardware-realistic choice and the one Bloom WiSARD and
    BTHOWeN make, and it has a consequence worth noting: because every node then
    costs the same memory, a knapsack constraint on memory collapses exactly
    onto the cardinality constraint used in this paper.

    Parameters
    ----------
    n_classes, n_rams : int
    address_size : int
        Width in bits of a RAM address; fixes the size of the H3 tables.
    m_bits : int
        Filter length. Must be a power of two.
    k_hashes : int
        Number of hash functions.
    seed : int
        Seeds the H3 tables. Fixed tables are shared by every (class, RAM), which
        mirrors a hardware implementation where the hash unit is not per node.
    response, bleach :
        Accepted for interface compatibility; only ("binary", 1) is supported.
    """

    def __init__(self, n_classes: int, n_rams: int, address_size: int,
                 m_bits: int = 1024, k_hashes: int = 4, seed: int = 42,
                 response: str = "binary", bleach: int = 1) -> None:
        if response != "binary" or int(bleach) != 1:
            raise ValueError(
                "a plain Bloom filter answers set membership only; use "
                'response="binary" with bleach=1 (a counting Bloom filter '
                "would be needed for anything else)"
            )
        if m_bits & (m_bits - 1) != 0:
            raise ValueError(f"m_bits must be a power of two, got {m_bits}")

        self.n_classes = n_classes
        self.n_rams = n_rams
        self.address_size = int(address_size)
        self.m_bits = int(m_bits)
        self.k_hashes = int(k_hashes)
        self.response = "binary"
        self.bleach = 1

        # H3: one random value per (hash, input bit), each < m_bits so that the
        # XOR of any subset stays inside the filter.
        rng = np.random.default_rng(seed)
        self._h3 = rng.integers(0, self.m_bits,
                                size=(self.k_hashes, self.address_size),
                                dtype=np.uint32)

        # One bit array per (class, RAM), stored unpacked for lookup speed.
        self._bits = np.zeros((n_classes, n_rams, self.m_bits), dtype=bool)
        self._n_inserted = np.zeros((n_classes, n_rams), dtype=np.int64)

    # -- hashing ------------------------------------------------------------
    def _hash_all(self, addr: np.ndarray) -> np.ndarray:
        """H3 hashes of an address array.

        Returns
        -------
        ndarray [k_hashes, len(addr)], uint32 — positions inside the filter.
        """
        addr = np.asarray(addr, dtype=np.uint64)
        # bits[i, b] = bit b of address i
        shifts = np.arange(self.address_size, dtype=np.uint64)
        bits = ((addr[:, None] >> shifts[None, :]) & np.uint64(1)).astype(bool)
        out = np.zeros((self.k_hashes, addr.shape[0]), dtype=np.uint32)
        for j in range(self.k_hashes):
            contrib = np.where(bits, self._h3[j][None, :], np.uint32(0))
            out[j] = np.bitwise_xor.reduce(contrib, axis=1)
        return out

    # -- interface expected by WiSARD --------------------------------------
    def set_ram(self, c_idx: int, ram_id: int, keys, vals=None) -> None:
        """Insert the observed addresses of one (class, RAM) into its filter.

        `vals` is ignored: a Bloom filter records membership, not counts. The
        argument is kept so the signature matches SparseRAMMemory.
        """
        keys = np.asarray(keys)
        if keys.size == 0:
            self._n_inserted[c_idx, ram_id] = 0
            return
        pos = self._hash_all(keys)
        self._bits[c_idx, ram_id, pos.reshape(-1)] = True
        self._n_inserted[c_idx, ram_id] = int(keys.size)

    def _counts(self, c_idx: int, ram_id: int, addr: np.ndarray) -> np.ndarray:
        """Membership response (0/1) for an array of addresses at one node."""
        addr = np.asarray(addr)
        if addr.size == 0:
            return np.zeros(0, dtype=np.uint32)
        if self._n_inserted[c_idx, ram_id] == 0:
            return np.zeros(addr.shape[0], dtype=np.uint32)
        pos = self._hash_all(addr)
        hit = self._bits[c_idx, ram_id, pos]          # [k, n]
        return np.all(hit, axis=0).astype(np.uint32)  # AND over the k probes

    def all_classes(self, ram_id: int, addr: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_classes, addr.shape[0]), dtype=np.uint32)
        for c_idx in range(self.n_classes):
            out[c_idx] = self._counts(c_idx, ram_id, addr)
        return out

    def class_rams(self, c_idx: int, ram_ids: np.ndarray,
                   addr_cols: np.ndarray) -> np.ndarray:
        hits = np.zeros((ram_ids.shape[0], addr_cols.shape[0]), dtype=np.uint32)
        for i in range(ram_ids.shape[0]):
            hits[i] = self._counts(c_idx, int(ram_ids[i]), addr_cols[:, i])
        return hits

    @property
    def n_entries(self) -> int:
        return int(self._n_inserted.sum())

    # -- accounting and diagnostics ----------------------------------------
    def stored_bytes(self) -> int:
        """Bits actually needed by the filters, packed: n_classes * n_rams * m / 8."""
        return self.n_classes * self.n_rams * self.m_bits // 8

    def load_factor(self) -> np.ndarray:
        """Fraction of set bits per (class, RAM); the empirical fill of each filter."""
        return self._bits.mean(axis=2)

    def expected_fp_rates(self) -> np.ndarray:
        """Per-node theoretical false-positive rate given how much each holds."""
        out = np.zeros_like(self._n_inserted, dtype=float)
        for c in range(self.n_classes):
            for r in range(self.n_rams):
                out[c, r] = theoretical_fp_rate(
                    int(self._n_inserted[c, r]), self.m_bits, self.k_hashes)
        return out


def from_exact(sparse_mem, address_size: int, m_bits: int, k_hashes: int,
               seed: int = 42) -> BloomRAMMemory:
    """Build a Bloom backend holding the same addresses as a fitted exact one."""
    bloom = BloomRAMMemory(sparse_mem.n_classes, sparse_mem.n_rams,
                           address_size=address_size, m_bits=m_bits,
                           k_hashes=k_hashes, seed=seed)
    for c in range(sparse_mem.n_classes):
        for r in range(sparse_mem.n_rams):
            keys = sparse_mem._keys[c][r]
            if keys is not None and keys.size:
                bloom.set_ram(c, r, keys)
    return bloom
