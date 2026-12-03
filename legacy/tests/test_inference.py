"""predict_sparse and random_baseline_weights."""

import numpy as np

from qubo_wisard.inference import predict_sparse, random_baseline_weights
from qubo_wisard.wisard import WiSARD


def _toy_model():
    rng = np.random.default_rng(2)
    X0 = (rng.random((4, 8)) < 0.1).astype(np.uint8)
    X1 = (rng.random((4, 8)) < 0.9).astype(np.uint8)
    X = np.vstack([X0, X1])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    model = WiSARD(input_size=8, address_size=4, seed=3, response="binary", bleach=1)
    model.fit(X, y, verbose=False)
    return model, X, y


def test_predict_sparse_with_all_rams_matches_dense_predict():
    model, X, y = _toy_model()
    n_classes, n_rams = len(model.classes_), model.n_rams
    weights_all = np.ones((n_classes, n_rams), dtype=np.uint8)

    dense = model.predict(X, verbose=False)
    sparse = predict_sparse(model, X, weights_all, verbose=False)
    assert np.array_equal(dense, sparse)


def test_predict_sparse_with_no_active_rams_is_arbitrary_but_valid_shape():
    model, X, y = _toy_model()
    n_classes, n_rams = len(model.classes_), model.n_rams
    weights_none = np.zeros((n_classes, n_rams), dtype=np.uint8)

    preds = predict_sparse(model, X, weights_none, verbose=False)
    assert preds.shape == (X.shape[0],)


def test_random_baseline_weights_deterministic_and_correct_cardinality():
    w1 = random_baseline_weights(n_classes=3, n_rams=10, k_ratio=0.4, seed=42)
    w2 = random_baseline_weights(n_classes=3, n_rams=10, k_ratio=0.4, seed=42)
    assert np.array_equal(w1, w2)

    # k = max(1, int(0.4*10)) = 4 ones per row.
    assert np.all(w1.sum(axis=1) == 4)
    assert w1.shape == (3, 10)
    assert w1.dtype == np.uint8


def test_random_baseline_weights_different_seed_differs():
    w1 = random_baseline_weights(n_classes=1, n_rams=20, k_ratio=0.5, seed=1)
    w2 = random_baseline_weights(n_classes=1, n_rams=20, k_ratio=0.5, seed=2)
    assert not np.array_equal(w1, w2)
