"""WiSARD fit/predict and activation-tensor construction, on tiny synthetic data."""

import numpy as np

from qubo_wisard.activation import build_activation_tensor
from qubo_wisard.wisard import WiSARD


def _toy_dataset():
    """8 samples, 8 input bits, 2 classes, address_size=4 -> 2 RAMs.

    Class 0 samples are all-zero-ish, class 1 samples are all-one-ish, so a
    memorizing (bleach=1) WiSARD trained and evaluated on the same data must
    recover the training labels exactly regardless of the random bit
    permutation seed.
    """
    rng = np.random.default_rng(0)
    n_per_class = 4
    X0 = (rng.random((n_per_class, 8)) < 0.1).astype(np.uint8)
    X1 = (rng.random((n_per_class, 8)) < 0.9).astype(np.uint8)
    X = np.vstack([X0, X1])
    y = np.array([0] * n_per_class + [1] * n_per_class)
    return X, y


def test_fit_predict_recovers_training_labels():
    X, y = _toy_dataset()
    model = WiSARD(input_size=8, address_size=4, seed=1, response="binary", bleach=1)
    model.fit(X, y, verbose=False)

    preds = model.predict(X, verbose=False)
    assert np.array_equal(preds, y)


def test_n_rams_and_tuples_shape():
    model = WiSARD(input_size=8, address_size=4, seed=1)
    assert model.n_rams == 2
    assert model.tuples.shape == (2, 4)


def test_both_response_modes_recover_training_labels():
    X, y = _toy_dataset()
    count_model = WiSARD(input_size=8, address_size=4, seed=1, response="count")
    binary_model = WiSARD(input_size=8, address_size=4, seed=1, response="binary", bleach=1)
    count_model.fit(X, y, verbose=False)
    binary_model.fit(X, y, verbose=False)

    # Same address assignment (same seed); both response modes should
    # memorize this trivially separable toy set on the training data itself.
    assert np.array_equal(count_model.predict(X, verbose=False), y)
    assert np.array_equal(binary_model.predict(X, verbose=False), y)


def test_activation_tensor_shape():
    X, y = _toy_dataset()
    model = WiSARD(input_size=8, address_size=4, seed=1, response="binary", bleach=1)
    model.fit(X, y, verbose=False)

    A = build_activation_tensor(model, X, verbose=False)
    assert A.shape == (X.shape[0], len(model.classes_), model.n_rams)
    assert A.dtype == np.float32


def test_invalid_response_raises():
    import pytest

    with pytest.raises(ValueError):
        WiSARD(input_size=8, address_size=4, response="not_a_response")
