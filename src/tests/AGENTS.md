# Test suites

Read [README.md](README.md) for the supported test entry points. Run the
[locked Lean and Python checks](../../docs/deployment.md) from the repository
root. Use `lake --wfail build` and `lake exe test_suite` for the public
library and its executable regression controls, and the documented pytest
commands for the Python compiler contract and the LaTeX converter.

Use the [evidence guide](../../docs/exact-models.md#runtime-evidence) when
interpreting compiler reports. Keep retained Lean test files and the separate
comprehensive smoke report scoped to the checks they actually run.
