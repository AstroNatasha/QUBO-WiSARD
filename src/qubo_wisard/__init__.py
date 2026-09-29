"""
qubo_wisard: QUBO-based structural RAM selection for WiSARD classifiers.

Minimal usage
-------------
    from qubo_wisard import WiSARD, QUBOSelector

    model = WiSARD(input_size=..., address_size=20, response="binary", bleach=1)
    model.fit(X_train, y_train)

    selector = QUBOSelector(alpha=3.0, beta=0.2, lam=1.5, k_ratio=0.6)
    selector.fit(model, X_val, y_val)

    preds = selector.predict(model, X_test)

Modules
-------
wisard      : WiSARD weightless neural network (vectorized) and SparseRAMMemory
encoding    : thermometer encoding and the tabular dataset-split protocol
activation  : RAM activation tensor construction
utility     : discriminative utility metrics
redundancy  : inter-RAM redundancy matrix
qubo        : QUBO matrix assembly
solver      : solver abstraction (neal, OpenJij, Qiskit stub)
inference   : sparse inference and random baseline
selector    : QUBOSelector, a thin orchestration of the pipeline above

Only WiSARD and QUBOSelector are exported at the top level. Everything else is
reached through its own module (e.g. `from qubo_wisard.qubo import build_qubo_matrix`)
so the underlying pipeline stays directly usable.
"""

from .selector import QUBOSelector
from .wisard import WiSARD

__all__ = ["WiSARD", "QUBOSelector", "__version__"]

__version__ = "0.1.1"
