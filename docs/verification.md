# Verification — lean_niche

Run these checks from a clean checkout:

```bash
python -m pytest -q
lake --wfail build && lake exe test_suite
```

| Surface | Verified by |
| --- | --- |
| Tests | CI runs Lean (`lake --wfail build`, `lake exe test_suite`, example checks) and the Python verification tests with pytest and coverage. |
| Repository standard | `scripts/check_compliance.py --root .` from the docxology public repository standard tooling |
| Manuscript sources | every section listed in `docs/manuscript/config.yaml` exists, is non-empty, and contains no unresolved placeholders |
| Versioning | version `0.2.0` is aligned across `pyproject.toml`, `CITATION.cff`, `CHANGELOG.md`, and package metadata where present |

## Expected results

All commands above pass from a clean checkout. Record exact command output when
changing results, figures, or manuscript claims.
