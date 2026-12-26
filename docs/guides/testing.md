# Testing

CI runs Lean (`lake --wfail build`, `lake exe test_suite`, example checks) and the Python verification tests with pytest and coverage.

Run the local test checks with:

```bash
python -m pytest -q
lake --wfail build && lake exe test_suite
```

Keep tests deterministic, offline, and based on real files or crafted temporary fixtures.
