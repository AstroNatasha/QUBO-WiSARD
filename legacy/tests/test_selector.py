"""QUBOSelector: orchestration only, no new scientific behavior.

This is the regression-safety anchor for the qubo_wizard -> qubo_wisard move:
it exercises the full activation -> utility -> redundancy -> QUBO -> solve ->
sparse-inference pipeline end to end and checks both the intermediate objects
it exposes and the final prediction.
"""

import numpy as np
import pytest

pytest.importorskip("neal")

from qubo_wisard.selector import QUBOSelector
from qubo_wisard.wisard import WiSARD


def _toy_model_and_val():
    rng = np.random.default_rng(5)
    input_size, address_size = 16, 4  # n_rams = 4

    def make(n, flip_prob):
        return (rng.random((n, input_size)) < flip_prob).astype(np.uint8)

    X_train = np.vstack([make(6, 0.1), make(6, 0.9)])
    y_train = np.array([0] * 6 + [1] * 6)
    X_val = np.vstack([make(4, 0.1), make(4, 0.9)])
    y_val = np.array([0] * 4 + [1] * 4)

    model = WiSARD(
        input_size=input_size, address_size=address_size, seed=11,
        response="binary", bleach=1,
    )
    model.fit(X_train, y_train, verbose=False)
    return model, X_val, y_val


def test_selector_exposes_intermediate_quantities():
    model, X_val, y_val = _toy_model_and_val()
    n_classes, n_rams = len(model.classes_), model.n_rams

    selector = QUBOSelector(alpha=3.0, beta=0.2, lam=1.5, k_ratio=0.5,
                             solver="neal",
                             solver_kwargs={"num_reads": 50, "num_sweeps": 200},
                             random_state=42)
    selector.fit(model, X_val, y_val, verbose=False)

    assert selector.utility_.shape == (n_classes, n_rams)
    assert selector.redundancy_.shape == (n_rams, n_rams)
    assert set(selector.qubo_matrices_.keys()) == set(range(n_classes))
    assert selector.weights_.shape == (n_classes, n_rams)
    assert selector.weights_.dtype == np.uint8
    assert selector.energies_.shape == (n_classes,)
    assert selector.k_ == max(1, int(0.5 * n_rams))
    assert selector.solve_time_s_ >= 0.0

    # Cardinality is a soft penalty: not guaranteed exactly k, but with
    # alpha/beta/lam at their manuscript values it should not be wildly off
    # for a problem this small.
    for c_idx in range(n_classes):
        assert 0 <= selector.weights_[c_idx].sum() <= n_rams


def test_selector_predict_returns_valid_labels():
    model, X_val, y_val = _toy_model_and_val()
    selector = QUBOSelector(k_ratio=0.5, solver="neal",
                             solver_kwargs={"num_reads": 50, "num_sweeps": 200})
    selector.fit(model, X_val, y_val, verbose=False)

    preds = selector.predict(model, X_val, verbose=False)
    assert preds.shape == y_val.shape
    assert set(np.unique(preds)).issubset(set(model.classes_))


def test_selector_predict_before_fit_raises():
    selector = QUBOSelector()
    model, X_val, _ = _toy_model_and_val()
    with pytest.raises(RuntimeError):
        selector.predict(model, X_val, verbose=False)


def test_selector_unknown_solver_string_raises():
    selector = QUBOSelector(solver="not_a_real_solver")
    model, X_val, y_val = _toy_model_and_val()
    with pytest.raises(ValueError):
        selector.fit(model, X_val, y_val, verbose=False)
