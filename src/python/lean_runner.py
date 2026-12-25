"""Compatibility shim for the canonical Lean runner.

The canonical implementation lives in :mod:`src.python.core.lean_runner`.
Re-exporting it keeps legacy imports working while guaranteeing the same
admission-gating behaviour as the core module.
"""

from .core.lean_runner import LeanRunner

__all__ = ["LeanRunner"]
