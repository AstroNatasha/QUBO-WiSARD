"""Thermometer encoding: fit_thresholds / apply_thresholds / encode_thermometer.

No network access: load_tabular_splits (OpenML fetch) is intentionally not
exercised here.
"""

import numpy as np
import pytest

from qubo_wisard.encoding import apply_thresholds, encode_thermometer, fit_thresholds


@pytest.mark.parametrize("method", ["uniform", "quantile", "gaussian"])
def test_encode_thermometer_shape_and_binary(method):
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(50, 3))
    X = rng.normal(size=(5, 3))
    T = 8

    bits = encode_thermometer(X_train, X, T=T, method=method)

    assert bits.shape == (5, 3 * T)
    assert bits.dtype == np.uint8
    assert set(np.unique(bits)).issubset({0, 1})


def test_thermometer_bits_are_monotonic_with_value():
    # A thermometer code fires more bits for larger values: strictly
    # increasing feature values must give a non-decreasing bit count.
    X_train = np.linspace(-3, 3, 100).reshape(-1, 1)
    X = np.array([[-2.0], [0.0], [2.0]])
    T = 10

    bits = encode_thermometer(X_train, X, T=T, method="uniform")
    counts = bits.sum(axis=1)
    assert counts[0] <= counts[1] <= counts[2]


def test_thresholds_fit_on_train_only_are_reused_on_test():
    X_train = np.array([[0.0], [10.0]])
    params = fit_thresholds(X_train, T=4, method="uniform")
    # Applying to a point outside the train range must clip, not re-fit.
    bits_low = apply_thresholds(params, np.array([[-100.0]]))
    bits_high = apply_thresholds(params, np.array([[1000.0]]))
    assert bits_low.sum() == 0
    assert bits_high.sum() == 4


def test_invalid_method_raises():
    with pytest.raises(ValueError):
        fit_thresholds(np.zeros((5, 1)), T=4, method="not_a_method")
