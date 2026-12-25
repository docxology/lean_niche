# src/python/ — Python Companion Package

The `lean-niche` Python package (`pyproject.toml`): utilities that drive Lean
execution, analyze results, and visualize output.

## Contents
- `cli.py` — command-line interface (entry point)
- `lean_runner.py` — compatibility shim re-exporting `core.lean_runner.LeanRunner`
- `orchestrator_base.py` — compatibility shim for the orchestrator base class
- `core/` — canonical lean_runner, orchestrator base, logging config
- `analysis/` — mathematical analysis, comprehensive analysis, data generation
- `statistical/`, `dynamical/`, `control/` — per-domain analysis modules
- `integration/` — cross-domain integration analysis
- `visualization/` — plotting tools (the only importable visualization package)
- `utils/` — CLI utilities and documentation link checks

Install with `pip install -e .`; tests in `src/tests/python/` (pytest).
