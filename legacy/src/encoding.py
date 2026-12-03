"""Deprecated alias: see `qubo_wisard.encoding` for the implementation and docs.

This flat top-level module is kept only so that existing experiment scripts that
do `from encoding import load_tabular_splits` (after adding `src/` to sys.path)
keep working unchanged. It re-exports `qubo_wisard.encoding` in full; there is no
separate implementation here.
"""

from qubo_wisard.encoding import *  # noqa: F401,F403
