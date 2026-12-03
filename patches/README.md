# Patches for upstream projects

## `ket-prepare-state-clamp.patch` (ket-lang 0.10.5.0b4)

`ket.qulib.prepare.state` can fail with `ValueError: math domain error` on valid amplitude
vectors: after renormalisation, a partial probability sum can exceed 1 by a few ulps, and
`asin(sqrt(x))` then fails. The patch clamps the argument to [0, 1], converts the
probabilities to Python floats, and gives an explicit error for an all-zero vector. The
commit message contains a 4-qubit reproducer.

The patch paths are relative to the Python package root (`ket/qulib/prepare.py`). From the
Ket repository:

```bash
git am ket-prepare-state-clamp.patch                     # if the package lives at ./ket
git am --directory=<path-to-python-src> ket-prepare-state-clamp.patch   # e.g. --directory=src
```

Verified on a copy of the installed package. The reproducer passes, and the prepared states
match the targets to 4e-16 for 200 random complex vectors (1-7 qubits).

This project no longer depends on the fix. `qubo_wisard/dqi.py` now prepares its states with
explicit controlled rotations.
