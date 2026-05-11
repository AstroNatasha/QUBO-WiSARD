"""
qubo_wizard — QUBO-based RAM selection for WiSARD classifiers.

Modules
-------
wisard      : WiSARD weightless neural network (vectorized)
activation  : RAM activation tensor construction
utility     : discriminative utility metrics
redundancy  : inter-RAM redundancy matrix
qubo        : QUBO matrix assembly
solver      : solver abstraction (neal, OpenJij, Qiskit)
inference   : sparse inference and random baseline
"""

__version__ = "0.1.0"
