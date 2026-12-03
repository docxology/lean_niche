# Python tests

Run the [locked Python setup](../../../docs/deployment.md#python-and-compiler-integration)
from the repository root. Tests with the real Lean compiler also need the
pinned toolchain on `PATH` and the default Lake targets built.

```sh
uv run --no-sync --python 3.13 python -m pytest src/tests/python/
```

The [runtime compiler contract](test_runtime_compiler_contract.py) tests proof
acceptance, failed compilation, admissions, custom axioms, source inventory,
built imports, and matching and mismatching expected algorithm values. The
other pytest modules cover the runner, orchestration, plotting, analysis,
logging, and artifact reporting. The [comprehensive smoke runner](../run_comprehensive_lean_tests.py)
writes a separate report. Its algorithm case compiles the example definitions.
