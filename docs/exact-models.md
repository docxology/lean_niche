# Float computation and exact proofs

The `LeanNiche.LinearAlgebra`, `Statistics` and `Utils` computation functions
retain their Float types and definitions. IEEE arithmetic has rounding, signed
zero, infinity and NaN; it is not a field or total order.

The former admitted vector algebra, singleton-mean and interval-order claims
are removed from the Float namespaces. Their exact counterparts live in
`LeanNiche.ExactLinearAlgebra` and `LeanNiche.ExactStatistics` over `Rat`.
All seven exact theorems compile and their retained `#print axioms` commands
report only `propext`, `Classical.choice` and `Quot.sound`. No admitted proof
is used in the default library. This is a proof-API correction; computation
APIs are unchanged.

`Utils.safe_divide_some` now states the exact Bool guard used by the function,
`(b == 0.0) = false`, instead of assuming propositional inequality is the
same as IEEE comparison. It is proved by the actual branch condition.

Executable witnesses in `FloatCounterexamples.lean` demonstrate rounded
associativity (1 versus 0), distributivity with overflow (0 versus NaN), and
the failure of ordinary order trichotomy for NaN. Those observations are
computational counterexamples, not a theorem about all Float executions.

## Proof scope

The default build checks the public [`LeanNiche` import root](../src/lean/LeanNiche.lean)
and builds the command-line guide and regression executables. The
[`test_suite` source](../src/tests/lean/TestSuite.lean) uses two exact theorems
in Lean examples and runs assertions for selected Float inputs.

The [sorting and Euclidean GCD draft](../src/lean/computation/Computational.lean)
and the [Lyapunov stability draft](../src/lean/dynamics/Lyapunov.lean) contain
admitted statements outside the public import graph. Read
[retained outputs](../outputs/README.md) in the context of the source and
runtime that produced them. The [workflow history](development.md#hosted-workflow-history)
identifies the earlier hosted Lean run and explains how to review workflow status.

## Runtime evidence

The Python runner rejects compiler failures, admissions, and theorem dependencies
outside `propext`, `Classical.choice`, and `Quot.sound`. Proof reports are bound
to the submitted source and Lean's `#print axioms` output. Discovered output
files are SHA-256 inventoried as `unverified_source`; reporting never copies
them into the library or runs `lake update`. Algorithm test cases compile with
the algorithm and execute an assertion against each expected value. Failed
compilations retain their diagnostic reports and report zero verified proofs.

The [local verification guide](deployment.md) runs the strict build, native
controls, focused compiler tests, and comprehensive smoke report. The
[focused algorithm test](../src/tests/python/test_runtime_compiler_contract.py)
checks both matching and mismatching expected results. The comprehensive
runner's algorithm case compiles its example definitions and records how many
cases it prepared.
