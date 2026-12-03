# Set up and verify LeanNiche

## Lean library and executables

Install Git and [Elan](https://github.com/leanprover/elan), the Lean toolchain
manager. Run the commands from the checkout root so Elan selects the version
in [`lean-toolchain`](../lean-toolchain). A standalone distribution of that
same Lean version also works when `lean` and `lake` are on `PATH`.

```sh
lean --version
lake --wfail build
lake exe lean_niche
lake exe test_suite
lake env lean FloatCounterexamples.lean
```

The strict build checks the public library and builds both executables.
`lean_niche` prints the command-line guide. `test_suite` runs regression
assertions and prints `LeanNiche: computation controls and exact proof
consumers passed` after they succeed. The separate Float witness file prints
the observed rounding, overflow, and NaN results. The [proof guide](ProofGuide.md)
shows how to inspect an exact declaration. The [source inventory](../src/lean/README.md#retained-drafts)
and [Lean test inventory](../src/tests/lean/README.md) identify drafts and
retained tests outside these targets.

## Python and compiler integration

Install [uv](https://docs.astral.sh/uv/). The project uses Python 3.13 from
[`.python-version`](../.python-version) and the committed [uv lockfile](../uv.lock)
for this local route. Keep the pinned Lean compiler on `PATH` and complete
the Lake build first so the compiler tests can import the built library.

```sh
uv sync --locked --python 3.13
uv run --no-sync --python 3.13 python -m pytest src/tests/python/
```

Run pytest as a module from the checkout root. To read the focused contract on
its own, run these tests against the real compiler:

```sh
uv run --no-sync --python 3.13 python -m pytest src/tests/python/test_runtime_compiler_contract.py
```

The focused test accepts a valid theorem and rejects a compiler error, an
admitted proof, and a theorem with an unapproved axiom. It also checks two
expected outcomes for `double 3`. The expected value `6` passes and the
expected value `7` fails.

The eight-case runner writes a separate smoke report. For its algorithm case,
`test_cases_prepared` counts the inputs defined in the code. That case checks
compilation of the example definitions. The focused pytest contract above
exercises execution and comparison with expected values.

```sh
mkdir -p outputs/verification
uv run --no-sync --python 3.13 python src/tests/run_comprehensive_lean_tests.py --output-file outputs/verification/comprehensive_test_report.json
```

Read the report alongside the [case implementations](../src/tests/run_comprehensive_lean_tests.py)
and the [historical CI context](development.md#hosted-workflow-history). The
[methods manuscript](manuscript-build.md) uses a separate renderer environment.
