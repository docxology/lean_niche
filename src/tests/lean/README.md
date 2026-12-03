# Lean test modules

[`TestSuite.lean`](TestSuite.lean) is the root of the `test_suite` executable
in the [Lake configuration](../../../lakefile.toml). It imports `LeanNiche`,
uses exact theorems, and runs regression assertions for selected Float inputs.
Run it from the repository root after preparing the
[pinned compiler](../../../docs/deployment.md#lean-library-and-executables).

```sh
lake --wfail build
lake exe test_suite
```

[`test_basic.lean`](test_basic.lean), [`test_advanced.lean`](test_advanced.lean),
[`test_comprehensive.lean`](test_comprehensive.lean),
[`test_proof_export.lean`](test_proof_export.lean), and [`__init__.lean`](__init__.lean)
are retained sources outside that executable's import graph. The
[source inventory](../../lean/README.md#retained-drafts) explains the proof
draft boundary.
