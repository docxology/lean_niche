# Runtime evidence

The Python runner records compiler diagnostics for the submitted source and
checks theorem dependencies against `propext`, `Classical.choice`, and
`Quot.sound`. Compiler errors, admissions, and dependencies outside that list
prevent verification. Discovered output files are inventoried by SHA-256 as
`unverified_source`.
[Runner source](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/src/python/core/lean_runner.py)

The focused Python compiler contract exercises a valid numeric theorem, failed
compilation, an admission, a custom axiom, and an import from the built
library. Its algorithm case compiles and evaluates `double 3`. The expected
value `6` passes and the expected value `7` fails. This comparison applies to
that input.
[Focused compiler contract](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/src/tests/python/test_runtime_compiler_contract.py)

The separate eight-case smoke runner records compiler and integration outcomes
in a JSON report. Its algorithm case compiles the search and sort definitions
and reports three prepared inputs under `test_cases_prepared`. Interpret that
case as evidence of compilation. The expected-value checks are exercised by
the focused compiler contract.
[Smoke runner source](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/src/tests/run_comprehensive_lean_tests.py)
