# Verification — lean_niche

Run these checks from a clean checkout:

```bash
uv sync --locked --python 3.13
lake --wfail build && lake exe test_suite
uv run --no-sync --python 3.13 python -m pytest -q
```

| Surface | Verified by |
| --- | --- |
| Tests | CI runs Lean (`lake --wfail build`, `lake exe test_suite`, example checks) and the Python verification tests with pytest and coverage. |
| Repository standard | run the public standalone conformance audit from [docxology/template](https://github.com/docxology/template) against this checkout with CalVer required |
| Manuscript sources | every section listed in `docs/manuscript/config.yaml` exists, is non-empty, and contains no unresolved placeholders |
| Versioning | the planned development version `2026.12.30` matches the [versioning guide](guides/versioning-and-releases.md) and is checked by `tests/test_repository_standard.py` |

## Documentation tools

The optional `docs` group uses Python 3.13 or newer. To check it in a
separate environment without changing the project environment, run the
following commands from the repository root in a POSIX shell.

```sh
(
  export UV_PROJECT_ENVIRONMENT=.venv-docs
  uv sync --locked --only-group docs --python 3.13
  uv run --no-sync --python 3.13 python -m sphinx --version
  uv run --no-sync --python 3.13 python -c "import docutils, myst_parser, sphinx_autodoc_typehints, sphinx_gallery, sphinx_rtd_theme"
)
```

The documentation job checks Sphinx and its extensions. The separate manuscript
job validates Markdown output on Python 3.12. The package and its test tools
continue to support Python 3.11 and newer. Use `make docs` for the source
inventory described in [development](development.md).

## Expected results

All commands above pass from a clean checkout. Record exact command output when
changing results, figures, or manuscript claims.
