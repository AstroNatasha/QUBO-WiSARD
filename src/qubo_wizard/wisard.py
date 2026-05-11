"""
WiSARD weightless neural network classifier.

Vectorized implementation extracted from the final notebook experiment (cells 34/37).

Memory layout: memory[class_idx, ram_id, address] — shape (n_classes, n_rams, 2^address_size), dtype uint16.
This layout is intentional: it enables the activation tensor computation in activation.py
via memory[:, ram_id, addr] which yields [n_classes, n_samples] in a single array lookup.

Binarization/thresholding is a preprocessing step — the class expects uint8 binary input.
"""

from __future__ import annotations

import numpy as np

try:
    from tqdm.auto import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

__all__ = ["WiSARD"]


def _maybe_tqdm(iterable, desc: str = "", verbose: bool = True, **kwargs):
    if verbose and _HAS_TQDM:
        return _tqdm(iterable, desc=desc, leave=False, **kwargs)
    return iterable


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
    ) -> None:
        self.input_size = input_size
        self.address_size = address_size
        self.seed = seed
        self.n_classes = n_classes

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
        self.memory: np.ndarray | None = None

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
        n_addresses = 2 ** self.address_size

        self.memory = np.zeros(
            (n_classes, self.n_rams, n_addresses),
            dtype=np.uint16,
        )

        addresses = self._addresses_all_rams(X)  # [n_samples, n_rams]

        for ram_id in _maybe_tqdm(range(self.n_rams), desc="Training", verbose=verbose):
            addr_ram = addresses[:, ram_id]  # [n_samples]

            for c in self.classes_:
                c_idx = self.class_to_idx[int(c)]
                mask = y == c

                counts = np.bincount(addr_ram[mask], minlength=n_addresses)
                counts = np.minimum(counts, np.iinfo(np.uint16).max)
                self.memory[c_idx, ram_id] = counts.astype(np.uint16)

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
            # memory[:, ram_id, addr] → [n_classes, n_samples]; transpose to add
            scores += self.memory[:, ram_id, addr].T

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
