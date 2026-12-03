# LeanNiche test suite

Run the checks from the repository root. The [setup guide](../../docs/deployment.md)
covers the pinned Lean compiler and locked Python 3.13 environment.

## Lean library and regression controls

```sh
lake --wfail build
lake exe test_suite
lake env lean FloatCounterexamples.lean
```

[`TestSuite.lean`](lean/TestSuite.lean) imports the public library, uses two
exact theorems as examples, and runs assertions for specific Float inputs.
[`FloatCounterexamples.lean`](../../FloatCounterexamples.lean) contains the
standalone rounding, overflow, and NaN witnesses. See the
[Lean test inventory](lean/README.md) for retained test files.

## Python and LaTeX tests

Run the Python compiler tests after building the Lean targets and preparing
the locked environment. The standalone converter tests need Python and pytest.

```sh
uv run --no-sync --python 3.13 python -m pytest src/tests/python/
uv run --no-sync --python 3.13 python -m pytest src/tests/latex/
```

The [Python test guide](python/README.md) explains the compiler contract and
its expected-value controls. The [LaTeX suite](latex/README.md) exercises
conversion to TeX. The [manuscript build guide](../../docs/manuscript-build.md)
covers the separate PDF and HTML reader checks.

## Additional runners

The [eight-case smoke runner](run_comprehensive_lean_tests.py) writes a separate
JSON report. Its algorithm case compiles the example definitions and counts
prepared inputs. The [focused pytest contract](python/test_runtime_compiler_contract.py)
executes and compares the expected values for its example.

[`run_tests.py`](run_tests.py) and [`simple_test_runner.py`](simple_test_runner.py)
are convenience wrappers. Run `lake exe test_suite` directly for the
executable regression assertions. The [demonstration executable](../lean/core/Main.lean)
prints a fixed list of modules, theorem counts, and verification messages. See
the [workflow history](../../docs/development.md#hosted-workflow-history) for
revision-specific hosted verification and live status checks.
