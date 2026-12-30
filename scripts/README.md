# scripts/ — Development Scripts

Thin orchestrators for day-to-day development: argument parsing, path
bootstrap, logging, and a single delegated call into `src/python/` or the
Lake/Lean toolchain. Testable logic lives in `src/` (contract in AGENTS.md).

## Inventory

| Script | Purpose | Delegates to | Run command |
|--------|---------|--------------|-------------|
| `build.sh` | Lake build lifecycle + per-file Lean compilation checks (targets: `clean`, `update`, `build`, `test`, `docs`, `analyze`, `perf`, `verify`, `lean`, `all`) | `lake clean`, `lake update`, `lake --wfail build`, `lake exe test_suite`, `lake env lean` | `./scripts/build.sh [target]` |
| `test.sh` | Lean compilation, import, integration, and dependency checks | `lake --wfail build`, `lake exe test_suite`, `lake env lean`, `lake update` | `./scripts/test.sh [mode]` |
| `analyze.sh` | Code metrics: structure, theorems, dependencies, complexity, documentation coverage, recommendations | inline `find`/`wc`/`grep`/`lake env lean` reporting | `./scripts/analyze.sh [structure\|theorems\|dependencies\|complexity\|documentation\|recommendations\|lean\|all]` |
| `docs.sh` | Local source-file and line counts in `outputs/documentation/code_metrics.md` | `find` and `wc` | `./scripts/docs.sh` |
| `verify_setup.py` | Environment/setup verification: structure, config files, Lean compilation + imports, Python/LaTeX sources, scripts | `src/python/utils/setup_verifier.py` (`SetupVerifier`) | `lake env uv run --no-sync --python 3.13 python scripts/verify_setup.py` |
| `verify_lean_proofs.py` | Write JSON reports and exit nonzero on failed verification, including admissions | `lake env lean` compiler (verification logic currently inline — see AGENTS.md) | `python scripts/verify_lean_proofs.py <lean_file> <output_prefix>` |
| `check_docs_links.py` | Validate relative Markdown links under `docs/` | `src/python/utils/docs_links.py` (`check_docs_links`) | `python scripts/check_docs_links.py` |

Follow the [deployment guide](../docs/deployment.md) to prepare the pinned Lean
toolchain and locked Python 3.13 environment. Run the Python suite from the
repository root:

```sh
uv run --no-sync --python 3.13 python -m pytest src/tests/python/
```

Run the optional setup diagnostic after `lake --wfail build`. The `lake env`
prefix lets its compiler subprocesses resolve the built library. It also checks
legacy proof files outside the default targets. With the pinned Lean release,
`DynamicalSystems.lean`, `Lyapunov.lean`, and `Visualization.lean` currently
produce compilation errors, so the diagnostic exits with status 1. The
[deployment guide](../docs/deployment.md) lists the project’s acceptance checks.

`test.sh` accepts `unit`, `integration`, `performance`, `coverage`,
`dependencies`, `lean`, and `all`. Both `build.sh` and `test.sh` default to
`all`. `build.sh update` and `build.sh all` run `lake update`, as do
`test.sh dependencies` and `test.sh all`. `make setup` installs Python packages
with pip into `venv/` and runs `lake update`.
