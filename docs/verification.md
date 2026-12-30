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

## Expected results

All commands above pass from a clean checkout. Record exact command output when
changing results, figures, or manuscript claims.
