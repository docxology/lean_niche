"""Compatibility shim for the consolidated orchestrator base class.

The canonical implementation lives in :mod:`src.python.core.orchestrator_base`.
Re-exporting it keeps legacy imports working without leaving an outdated copy
of the Lean templates in the package.
"""

from .core.orchestrator_base import *  # noqa: F401,F403
