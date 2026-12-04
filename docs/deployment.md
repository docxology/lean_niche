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

## Reproduce the stock Python 3.15.2 qualification

The hosted qualification used Ubuntu 24.04 on Linux x86-64, Lean 4.35.0, uv
0.13.12, and stock CPython 3.15.2 from Astral's `20261110` release. It tested
the tree merged in PR #31.
The 240-test Python suite, eight focused compiler tests, and eight smoke cases
passed. The commands below install the frozen wheel dependencies into a
temporary environment and run the tests from the checkout.
[Hosted qualification](https://github.com/docxology/template/actions/runs/47393238717/attempts/1)
· [CPython archive](https://github.com/astral-sh/python-build-standalone/releases/download/20261110/cpython-3.15.2%2B20261110-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz)
· [PR #31](https://github.com/docxology/lean_niche/pull/31)

Complete the strict Lake build above, then set `PY315` to the absolute path to
the stock CPython 3.15.2 executable. Run these commands from the repository root.

```sh
: "${PY315:?Set PY315 to the stock CPython 3.15.2 executable}"
"$PY315" -VV
run_dir="$(mktemp -d)"
uv lock --offline --check --no-python-downloads --python "$PY315"
UV_PROJECT_ENVIRONMENT="$run_dir/venv" uv sync --frozen --no-build --no-install-project \
  --no-python-downloads --default-index https://pypi.org/simple --python "$PY315"
uv pip check --offline --python "$run_dir/venv/bin/python"
"$run_dir/venv/bin/python" -m pytest -p no:cacheprovider \
  --junitxml="$run_dir/pytest.xml" src/tests/python/
"$run_dir/venv/bin/python" -m pytest -p no:cacheprovider \
  --junitxml="$run_dir/compiler-contract.xml" src/tests/python/test_runtime_compiler_contract.py
"$run_dir/venv/bin/python" src/tests/run_comprehensive_lean_tests.py \
  --output-file "$run_dir/smoke.json"
```

On Linux x86-64, the locked `orjson` 3.13.0 CPython 3.15 wheel is tagged
`manylinux_2_39`, so the wheel-only install stops on glibc 2.35. On Windows
x64 and ARM64, the locked `pywinpty` 3.0.5 release has no matching CPython
3.15 wheel.
[orjson wheels](https://pypi.org/project/orjson/3.13.0/#files)
· [pywinpty wheels](https://pypi.org/project/pywinpty/3.0.5/#files)
