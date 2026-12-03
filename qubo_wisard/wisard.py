"""Minimal, vectorised WiSARD weightless neural network.

The model keeps, for every class discriminator c and RAM node r, the set of
addresses written during training together with their write counts (needed for
bleaching). Inference is expressed through a binary *response tensor*
``resp[n, c, r]`` which makes post-training RAM selection cheap to evaluate:
any mask ``M[c, r]`` can be scored without touching the memories again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm


class GaussianThermometer:
    """Thermometer encoder with Gaussian-quantile thresholds (fit per feature)."""

    def __init__(self, bits: int = 20):
        self.bits = bits

    def fit(self, X: np.ndarray) -> "GaussianThermometer":
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-12
        q = norm.ppf(np.arange(1, self.bits + 1) / (self.bits + 1))
        self.thr = mu[:, None] + sd[:, None] * q[None, :]  # (F, T)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X[:, :, None] > self.thr[None]).reshape(len(X), -1).astype(np.uint8)


class SimpleThreshold:
    """Pixel binarisation for image datasets (T thresholds evenly spaced)."""

    def __init__(self, bits: int = 1, vmax: float = 255.0):
        self.bits, self.vmax = bits, vmax

    def fit(self, X):
        self.thr = np.arange(1, self.bits + 1) / (self.bits + 1) * self.vmax
        return self

    def transform(self, X):
        return (X[:, :, None] > self.thr[None, None]).reshape(len(X), -1).astype(np.uint8)


@dataclass
class WiSARD:
    tuple_size: int
    num_classes: int
    seed: int = 0
    mapping: np.ndarray | None = None
    memories: list = field(default_factory=list)  # [c][r] -> (sorted addr, counts)

    def _addresses(self, B: np.ndarray) -> np.ndarray:
        """Binary inputs (N, D) -> RAM addresses (N, R) as int64."""
        Bm = B[:, self.mapping].reshape(len(B), self.num_rams, self.tuple_size)
        w = (1 << np.arange(self.tuple_size, dtype=np.int64))[::-1]
        return (Bm.astype(np.int64) * w).sum(-1)

    def fit(self, B: np.ndarray, y: np.ndarray) -> "WiSARD":
        rng = np.random.default_rng(self.seed)
        D = B.shape[1]
        self.num_rams = int(np.ceil(D / self.tuple_size))
        pad = self.num_rams * self.tuple_size - D
        perm = rng.permutation(D)
        # pad by re-using random input bits so every RAM has the same arity
        self.mapping = np.concatenate([perm, rng.choice(D, pad, replace=False)]) if pad else perm
        A = self._addresses(B)
        self.memories = []
        for c in range(self.num_classes):
            Ac = A[y == c]
            mem_c = []
            for r in range(self.num_rams):
                addr, cnt = np.unique(Ac[:, r], return_counts=True)
                mem_c.append((addr, cnt))
            self.memories.append(mem_c)
        return self

    def memory_sizes(self) -> np.ndarray:
        """Number of stored (non-zero) entries per RAM, shape (C, R)."""
        return np.array([[len(m[0]) for m in mc] for mc in self.memories])

    def counts(self, B: np.ndarray) -> np.ndarray:
        """Write counts read at the addressed positions, shape (N, C, R)."""
        A = self._addresses(B)
        out = np.zeros((len(B), self.num_classes, self.num_rams), dtype=np.int32)
        for c in range(self.num_classes):
            for r in range(self.num_rams):
                addr, cnt = self.memories[c][r]
                idx = np.searchsorted(addr, A[:, r])
                idx = np.minimum(idx, len(addr) - 1)
                hit = addr[idx] == A[:, r]
                out[:, c, r] = np.where(hit, cnt[idx], 0)
        return out

    def loo_responses(self, B: np.ndarray, y: np.ndarray, bleach: int = 1) -> np.ndarray:
        """Exact leave-one-out responses on the *training* set: each sample's own
        write is removed from its class discriminator before reading."""
        cnt = self.counts(B)
        cnt[np.arange(len(B)), y, :] -= 1
        return (cnt >= bleach).astype(np.uint8)

    def responses(self, B: np.ndarray, bleach: int = 1) -> np.ndarray:
        return (self.counts(B) >= bleach).astype(np.uint8)

    def timed_inference(self, B: np.ndarray, mask: np.ndarray, bleach: int, repeats: int = 3):
        """Wall-clock inference touching only the retained RAMs (for speed-up)."""
        best = np.inf
        for _ in range(repeats):
            t0 = time.perf_counter()
            A = self._addresses(B)
            scores = np.zeros((len(B), self.num_classes))
            for c in range(self.num_classes):
                for r in np.flatnonzero(mask[c]):
                    addr, cnt = self.memories[c][r]
                    idx = np.minimum(np.searchsorted(addr, A[:, r]), len(addr) - 1)
                    scores[:, c] += (addr[idx] == A[:, r]) & (cnt[idx] >= bleach)
                scores[:, c] /= max(mask[c].sum(), 1)
            pred = scores.argmax(1)
            best = min(best, time.perf_counter() - t0)
        return pred, best


def masked_scores(resp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalised discriminator scores with a RAM mask (C, R)."""
    m = mask.astype(np.float32)
    return (resp * m[None]).sum(-1) / np.maximum(m.sum(-1), 1)[None]


def accuracy(resp: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is None:
        mask = np.ones(resp.shape[1:], dtype=np.uint8)
    return float((masked_scores(resp, mask).argmax(1) == y).mean())


def choose_bleach(model: WiSARD, Bval, yval, candidates=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32)):
    cnt = model.counts(Bval)
    accs = {b: accuracy((cnt >= b).astype(np.uint8), yval) for b in candidates}
    return max(accs, key=accs.get), accs
