"""Minimal end-to-end QUBO-WiSARD example on synthetic data.

No dataset download: two synthetic clusters of binary vectors stand in for
two classes. Runs in well under a second.

    python3 -m pip install -e .
    python3 examples/basic_usage.py
"""

from __future__ import annotations

import numpy as np

from qubo_wisard import QUBOSelector, WiSARD


def make_synthetic_binary_dataset(
    n_per_class: int = 200, input_size: int = 64, seed: int = 0
):
    """Two classes of binary vectors, separated by their bit-flip probability."""
    rng = np.random.default_rng(seed)
    X0 = (rng.random((n_per_class, input_size)) < 0.15).astype(np.uint8)
    X1 = (rng.random((n_per_class, input_size)) < 0.85).astype(np.uint8)
    X = np.vstack([X0, X1])
    y = np.array([0] * n_per_class + [1] * n_per_class)

    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def main() -> None:
    X, y = make_synthetic_binary_dataset()
    n = len(y)
    X_train, y_train = X[: n // 2], y[: n // 2]
    X_val, y_val = X[n // 2 : 3 * n // 4], y[n // 2 : 3 * n // 4]
    X_test, y_test = X[3 * n // 4 :], y[3 * n // 4 :]

    # address_size=8 over input_size=64 -> n_rams = 8 RAM nodes per class.
    model = WiSARD(
        input_size=64, address_size=8, seed=1, response="binary", bleach=1
    )
    model.fit(X_train, y_train, verbose=False)

    full_acc = (model.predict(X_test, verbose=False) == y_test).mean()
    print(f"Uncompressed accuracy ({model.n_rams} RAMs/class): {full_acc:.3f}")

    # Select half the RAM nodes per class via the QUBO objective:
    #   E_c(w) = -alpha*sum(U*w) + beta*sum_{r<s}(rho*w_r*w_s) + lam*(sum(w)-k)^2
    selector = QUBOSelector(alpha=3.0, beta=0.2, lam=1.5, k_ratio=0.5, solver="neal")
    selector.fit(model, X_val, y_val, verbose=False)

    kept = selector.weights_.sum(axis=1)
    print(f"RAMs kept per class: {kept.tolist()} (target k = {selector.k_})")

    compressed_preds = selector.predict(model, X_test, verbose=False)
    compressed_acc = (compressed_preds == y_test).mean()
    print(f"QUBO-selected accuracy: {compressed_acc:.3f}")

    # The intermediate pipeline objects are inspectable, not hidden:
    print(f"utility_ shape:    {selector.utility_.shape}")
    print(f"redundancy_ shape: {selector.redundancy_.shape}")
    print(f"energies_:         {selector.energies_}")


if __name__ == "__main__":
    main()
