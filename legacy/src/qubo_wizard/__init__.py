"""
qubo_wizard: deprecated compatibility alias for `qubo_wisard`.

This package name predates the QUBO-WiSARD / "WiSARD not WiZARD" spelling
correction. It is kept only so that existing experiment scripts that were
written against `qubo_wizard` keep working unchanged. It contains no
implementation of its own: every submodule re-exports the corresponding
`qubo_wisard` module (`from qubo_wisard.<name> import *`), so there is a single
source of truth for the scientific code.

New code should import `qubo_wisard` directly:

    from qubo_wisard import WiSARD, QUBOSelector

This alias may be removed in a future release once the historical scripts
listed in the packaging audit have been migrated.
"""

from qubo_wisard import __version__
from qubo_wisard.wisard import WiSARD

__all__ = ["WiSARD", "__version__"]
