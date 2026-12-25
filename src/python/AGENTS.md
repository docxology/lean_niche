# Python Source

**Layout**: analysis/ cli.py control/ core/ dynamical/ integration/ statistical/ utils/ visualization/
**Domain modules**: analysis/, control/, dynamical/, integration/, statistical/
**Core infrastructure**: core/ contains orchestrator and Lean runner
**Utilities**: utils/, visualization/ for support functions
**CLI**: cli.py, visualization/ for user interfaces
**Orchestration**: core/lean_runner.py, core/orchestrator_base.py (top-level shims retained for compatibility)
**Package structure**: __init__.py files throughout

Python orchestration layer for Lean mathematical environment.
See README.md for Python-Lean integration patterns.
Verify: `python -m pytest src/tests/python/` for Python test suite.
