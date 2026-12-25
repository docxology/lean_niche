# AGENTS: `scripts/` — Thin Orchestrator Contract

## Contract

- Scripts in `scripts/` are thin orchestrators ONLY: argparse/CLI handling,
  path bootstrap, logging, and a single delegated call into a `src/python/`
  entrypoint (or the Lake/Lean toolchain for shell scripts).
- Business, data, analysis, and verification logic lives in `src/python/`,
  importable and covered by tests in `src/tests/python/`. Never add logic to
  a script: move it into the delegated module and call it from the script.
- New scripts MUST be added to the inventory in this file and in README.md.

## Inventory

| Script | Delegates to | Notes |
|--------|--------------|-------|
| `build.sh` | `lake clean`, `lake update`, `lake --wfail build`, `lake exe test_suite`, `lake env lean` | Multi-target (`clean\|update\|build\|test\|docs\|analyze\|perf\|verify\|lean\|all`); shell-level orchestration only |
| `test.sh` | `lake --wfail build`, `lake exe test_suite`, `lake env lean` | Lean-only suite; Python tests run via pytest, not this script |
| `analyze.sh` | inline `find`/`wc`/`grep`/`lake env lean` reporting | Metrics/reporting; no src module yet |
| `docs.sh` | `find` and `wc` source inventory | Writes `outputs/documentation/code_metrics.md` |
| `verify_setup.py` | `src/python/utils/setup_verifier.py` (`SetupVerifier`) | Sanctioned role: environment check; logic moved out of the script 2026-09 |
| `verify_lean_proofs.py` | `lake env lean` (logic currently inline) | Legacy deviation: verification logic not yet migrated to `src/` |
| `check_docs_links.py` | `src/python/utils/docs_links.py` (`check_docs_links`) | Thin orchestrator for documentation link validation |

## Gotchas

- Follow the [deployment guide](../docs/deployment.md) for pinned setup.
- `verify_setup.py` bootstraps `sys.path` to the repo root before importing
  `src.python.utils.setup_verifier`. After `lake --wfail build`, run it as
  `lake env uv run --no-sync --python 3.13 python scripts/verify_setup.py`.
  See [the diagnostic notes](README.md) for the legacy proof files it also checks.
- `toml` is NOT a project dependency: `SetupVerifier` treats it as optional
  and skips the `lakefile.toml` syntax check when absent.
- Run the Python suite from the repository root with
  `uv run --no-sync --python 3.13 python -m pytest src/tests/python/`
  (`python -m` puts the repo root on `sys.path`).
- `make test` runs the default `test.sh all` Lean checks, including
  `lake update` in the dependency check.
- `examples/statistical_analysis_example.py` imports
  `scripts.verify_lean_proofs` directly (legacy private script import).
- Keep the directory free of `__pycache__/` and `.DS_Store` (gitignored).
