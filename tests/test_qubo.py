"""build_qubo_matrix / build_qubo_for_all_classes against a hand-computed case.

Q[r,r] = -alpha * U[r] + gamma + lam * (1 - 2k)
Q[r,s] = beta * R[r,s] + 2 * lam      (r < s)
"""

import numpy as np
import pytest

from qubo_wisard.qubo import build_qubo_for_all_classes, build_qubo_matrix


def test_build_qubo_matrix_hand_computed():
    U = np.array([0.1, 0.5, 0.9])
    R = np.array(
        [
            [0.0, 0.2, 0.4],
            [0.2, 0.0, 0.6],
            [0.4, 0.6, 0.0],
        ]
    )
    alpha, beta, lam, k = 2.0, 1.0, 1.0, 2

    Q = build_qubo_matrix(U, R, alpha, beta, lam, k)

    # Diagonal: -alpha*U[r] + lam*(1-2k) = -alpha*U[r] - 3
    assert np.isclose(Q[(0, 0)], -2 * 0.1 - 3.0)
    assert np.isclose(Q[(1, 1)], -2 * 0.5 - 3.0)
    assert np.isclose(Q[(2, 2)], -2 * 0.9 - 3.0)

    # Off-diagonal: beta*R[r,s] + 2*lam
    assert np.isclose(Q[(0, 1)], 1.0 * 0.2 + 2.0)
    assert np.isclose(Q[(0, 2)], 1.0 * 0.4 + 2.0)
    assert np.isclose(Q[(1, 2)], 1.0 * 0.6 + 2.0)

    # Upper-triangular only, no duplicate/lower entries, no self-pairs missing.
    assert set(Q.keys()) == {(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)}


def test_build_qubo_matrix_gamma_shifts_diagonal_only():
    U = np.array([0.1, 0.5])
    R = np.zeros((2, 2))
    Q_no_gamma = build_qubo_matrix(U, R, alpha=1.0, beta=1.0, lam=1.0, k=1, gamma=0.0)
    Q_gamma = build_qubo_matrix(U, R, alpha=1.0, beta=1.0, lam=1.0, k=1, gamma=5.0)

    for r in range(2):
        assert np.isclose(Q_gamma[(r, r)] - Q_no_gamma[(r, r)], 5.0)
    assert np.isclose(Q_gamma[(0, 1)], Q_no_gamma[(0, 1)])


def test_build_qubo_matrix_rejects_invalid_k():
    U = np.array([0.1, 0.5])
    R = np.zeros((2, 2))
    with pytest.raises(ValueError):
        build_qubo_matrix(U, R, alpha=1.0, beta=1.0, lam=1.0, k=0)
    with pytest.raises(ValueError):
        build_qubo_matrix(U, R, alpha=1.0, beta=1.0, lam=1.0, k=3)


def test_build_qubo_matrix_rejects_wrong_shape():
    U = np.array([0.1, 0.5, 0.9])
    R = np.zeros((2, 2))
    with pytest.raises(ValueError):
        build_qubo_matrix(U, R, alpha=1.0, beta=1.0, lam=1.0, k=1)


def test_build_qubo_for_all_classes_k_ratio_semantics():
    # n_rams=3, k_ratio=0.6 -> k = max(1, int(0.6*3)) = max(1, 1) = 1.
    n_classes, n_rams = 2, 3
    U = np.full((n_classes, n_rams), 0.5)
    R = np.zeros((n_rams, n_rams))

    qubo_by_class = build_qubo_for_all_classes(
        U, R, alpha=1.0, beta=1.0, lam=1.0, k_ratio=0.6
    )

    assert set(qubo_by_class.keys()) == {0, 1}
    # k=1 -> lam*(1-2*1) = -1 on every diagonal entry (U is uniform here).
    for c_idx in (0, 1):
        Q = qubo_by_class[c_idx]
        for r in range(n_rams):
            assert np.isclose(Q[(r, r)], -1.0 * 0.5 + 1.0 * (1 - 2 * 1))


def test_beta_zero_collapses_pairwise_term_to_cardinality_only():
    U = np.array([0.2, 0.8])
    R = np.array([[0.0, 0.9], [0.9, 0.0]])
    Q = build_qubo_matrix(U, R, alpha=1.0, beta=0.0, lam=1.0, k=1)
    # With beta=0, the off-diagonal term is exactly 2*lam regardless of R.
    assert np.isclose(Q[(0, 1)], 2.0 * 1.0)
