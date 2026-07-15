"""
Minimal WiSARD classifier that takes an EXPLICIT input-bit-to-RAM mapping.

Used to compare bit-to-RAM assignments (random / SA-QUBO / local-search / greedy) under
identical R, address_size, encoding, and data split. This is self-contained and does NOT
modify or import src/qubo_wizard/.

Classifier definition (as specified for this step):
  * binary WiSARD response (no count response, no bleaching);
  * one discriminator per class;
  * every discriminator uses the SAME bit-to-RAM mapping;
  * training records, per (class, RAM), the set of addresses observed for that class;
  * inference score for a class = number of RAMs whose queried address was observed in
    training for that class;
  * prediction = argmax score (ties broken by lowest class index via argmax).

A "mapping" is an integer array of shape [R, a]: mapping[r] are the `a` input-bit indices
read by RAM r. Address of RAM r for a sample = sum_j bit[mapping[r,j]] * 2^j.
"""

from __future__ import annotations

import numpy as np

__all__ = ["assign_to_mapping", "MinimalWiSARD", "greedy_redundancy_mapping",
           "mapping_col_counts_ok"]


def assign_to_mapping(assign: np.ndarray, R: int, a: int) -> np.ndarray:
    """Convert a bit->RAM assignment (assign[i]=r) into a [R, a] mapping of bit indices.

    Bits within a RAM are sorted for determinism. Requires each RAM to receive exactly
    `a` bits (feasible partition).
    """
    mapping = np.full((R, a), -1, dtype=int)
    for r in range(R):
        bits = np.sort(np.where(assign == r)[0])
        if len(bits) != a:
            raise ValueError(f"RAM {r} has {len(bits)} bits, expected {a} (infeasible mapping)")
        mapping[r] = bits
    return mapping


def mapping_col_counts_ok(mapping: np.ndarray, d_eff: int, a: int) -> tuple[bool, list[int]]:
    """Check the mapping is a valid partition: every bit used exactly once, each RAM has a."""
    flat = mapping.reshape(-1)
    counts = np.bincount(flat, minlength=d_eff)
    each_bit_once = bool(np.all(counts == 1)) and len(flat) == d_eff
    per_ram = [int(mapping.shape[1])] * mapping.shape[0]  # a per RAM by construction
    return (each_bit_once and mapping.shape[1] == a), per_ram


class MinimalWiSARD:
    """Binary-response WiSARD over a fixed bit-to-RAM mapping."""

    def __init__(self, mapping: np.ndarray, n_classes: int):
        self.mapping = np.asarray(mapping, dtype=int)      # [R, a]
        self.R, self.a = self.mapping.shape
        self.n_classes = n_classes
        self.powers = (2 ** np.arange(self.a)).astype(np.int64)   # [a]
        self.n_addr = 1 << self.a                           # 2^a addresses per RAM
        self.memory = None                                  # bool [n_classes, R, 2^a]

    def _addresses(self, X_bin: np.ndarray) -> np.ndarray:
        """Return integer addresses [n, R] for all samples/RAMs."""
        # X_bin[:, mapping] -> [n, R, a]; dot powers -> [n, R]
        return (X_bin[:, self.mapping].astype(np.int64) * self.powers).sum(axis=2)

    def fit(self, X_bin: np.ndarray, y: np.ndarray) -> "MinimalWiSARD":
        X_bin = np.asarray(X_bin, dtype=np.uint8)
        y = np.asarray(y)
        addr = self._addresses(X_bin)                       # [n, R]
        self.memory = np.zeros((self.n_classes, self.R, self.n_addr), dtype=bool)
        for c in range(self.n_classes):
            mask = (y == c)
            if not mask.any():
                continue
            ac = addr[mask]                                 # [n_c, R]
            for r in range(self.R):
                # mark every observed address for (class c, RAM r) as seen (binary)
                self.memory[c, r, np.unique(ac[:, r])] = True
        return self

    def predict(self, X_bin: np.ndarray) -> np.ndarray:
        X_bin = np.asarray(X_bin, dtype=np.uint8)
        addr = self._addresses(X_bin)                       # [n, R]
        n = X_bin.shape[0]
        scores = np.zeros((n, self.n_classes), dtype=np.int32)
        for c in range(self.n_classes):
            for r in range(self.R):
                # binary response: +1 where the queried address was observed in training
                scores[:, c] += self.memory[c, r, addr[:, r]]
        return scores.argmax(axis=1)


def greedy_redundancy_mapping(C: np.ndarray, d_eff: int, R: int, a: int) -> np.ndarray:
    """Deterministic greedy partition minimizing within-RAM redundancy.

    Fill RAMs one at a time. Each RAM is seeded with the lowest-index remaining bit, then
    grown by repeatedly adding the remaining bit with the smallest summed redundancy to the
    bits already in that RAM, until it holds `a` bits. Returns assign[i]=r.
    """
    remaining = list(range(d_eff))
    assign = np.full(d_eff, -1, dtype=int)
    for r in range(R):
        seed = remaining.pop(0)
        members = [seed]
        assign[seed] = r
        while len(members) < a:
            best_bit, best_cost = None, np.inf
            for b in remaining:
                cost = float(sum(C[b, m] for m in members))
                if cost < best_cost:
                    best_cost, best_bit = cost, b
            members.append(best_bit)
            assign[best_bit] = r
            remaining.remove(best_bit)
    return assign
