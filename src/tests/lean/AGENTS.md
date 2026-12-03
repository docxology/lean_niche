# Lean Tests

**Layout**: TestSuite.lean, test_*.lean files, __init__.lean
**Test suite**: TestSuite.lean as main test orchestrator
**Individual tests**: test_advanced.lean, test_basic.lean, test_comprehensive.lean, test_proof_export.lean
**Initialization**: __init__.lean for test module setup

Run `lake --wfail build` to compile `TestSuite.lean` and
`lake exe test_suite` to execute its assertions. See the
[test inventory](README.md) for retained sources outside its import graph.
