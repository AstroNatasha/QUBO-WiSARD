"""compute_margin_utility and compute_redundancy_matrix on hand-checkable arrays."""

import numpy as np

from qubo_wisard.redundancy import compute_redundancy_matrix
from qubo_wisard.utility import compute_margin_utility


def test_margin_utility_hand_computed():
    # 4 samples, 2 classes, 2 RAMs.
    # Class 0 samples: s0, s1 (y=0). Class 1 samples: s2, s3 (y=1).
    # A[s, c, r]: activation of RAM r under class-c's discriminator for sample s.
    A = np.array(
        [
            # class 0 col      class 1 col
            [[10.0, 0.0], [0.0, 0.0]],   # s0, y=0
            [[8.0, 0.0], [0.0, 0.0]],    # s1, y=0
            [[0.0, 0.0], [0.0, 9.0]],    # s2, y=1
            [[0.0, 0.0], [0.0, 7.0]],    # s3, y=1
        ],
        dtype=np.float32,
    )
    y = np.array([0, 0, 1, 1])

    U = compute_margin_utility(A, y, classes=np.array([0, 1]), normalize=False)

    # Class 0, RAM 0: pos mean (s0,s1) = 9.0, neg mean (s2,s3) = 0.0 -> U = 9.0
    assert np.isclose(U[0, 0], 9.0)
    # Class 0, RAM 1: pos mean = 0.0, neg mean = 0.0 -> U = 0.0
    assert np.isclose(U[0, 1], 0.0)
    # Class 1, RAM 1: pos mean (s2,s3) = 8.0, neg mean (s0,s1) = 0.0 -> U = 8.0
    assert np.isclose(U[1, 1], 8.0)
    assert np.isclose(U[1, 0], 0.0)


def test_margin_utility_normalization_is_per_class_minmax():
    A = np.array(
        [
            [[10.0, 2.0]],
            [[0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 1])
    U = compute_margin_utility(A, y, classes=np.array([0]), normalize=True)
    # Single class row: min->0, max->1.
    assert np.isclose(U[0].min(), 0.0)
    assert np.isclose(U[0].max(), 1.0)


def test_redundancy_perfectly_correlated_rams():
    # 3 RAMs, class axis irrelevant here (averaged over), 6 samples.
    # RAM 0 and RAM 1 are identical (correlation 1). RAM 2 is independent-ish.
    rng = np.random.default_rng(0)
    base = rng.random(20)
    ram2 = rng.random(20)
    A_agg = np.stack([base, base, ram2], axis=1)  # [n_samples, n_rams]
    A = A_agg[:, None, :]  # single class axis, shape [n_samples, 1, n_rams]

    R = compute_redundancy_matrix(A, absolute=True)

    assert R.shape == (3, 3)
    assert np.allclose(np.diag(R), 0.0)
    assert np.isclose(R[0, 1], 1.0, atol=1e-6)
    assert np.isclose(R[1, 0], 1.0, atol=1e-6)
    assert R[0, 2] < 0.9  # not perfectly correlated with independent noise


def test_redundancy_zero_variance_ram_gives_zero_not_nan():
    rng = np.random.default_rng(1)
    varying = rng.random(10)
    constant = np.full(10, 3.0)
    A_agg = np.stack([varying, constant], axis=1)
    A = A_agg[:, None, :]

    R = compute_redundancy_matrix(A)
    assert not np.isnan(R).any()
    assert R[0, 1] == 0.0
