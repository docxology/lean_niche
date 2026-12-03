# Lean source

The default [Lake targets](../../lakefile.toml) build the public
[`LeanNiche` import root](LeanNiche.lean), the [`lean_niche` executable](core/Main.lean),
and the [`test_suite` executable](../tests/lean/TestSuite.lean). Start with the
[setup guide](../../docs/deployment.md) to reproduce those checks.

## Retained drafts

Some Lean files are retained as research drafts outside the default import
root. For example, the [sorting and Euclidean GCD draft](computation/Computational.lean)
has admitted correctness statements, and the [Lyapunov theory draft](dynamics/Lyapunov.lean)
contains admitted stability proofs. Membership in this source tree establishes
where a definition or draft lives. A proof claim needs compiler evidence for
the exact declaration.

Use the [architecture guide](../../docs/architecture.md) for the current
build boundary and the [proof guide](../../docs/ProofGuide.md) for a checked
example.
