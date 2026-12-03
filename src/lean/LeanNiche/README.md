# LeanNiche modules

The [public import root](../LeanNiche.lean) and [Lake targets](../../../lakefile.toml)
identify the modules built by the default checks. They include
[`ExactLinearAlgebra.lean`](ExactLinearAlgebra.lean) and
[`ExactStatistics.lean`](ExactStatistics.lean) for the rational models, along
with the computation, statistics, and utility modules imported by the root.

This directory also retains research modules and
[generated artifacts](generated_artifacts/README.md) outside that import
root. See the [source inventory](../README.md#retained-drafts) for the proof
draft boundary and the [proof guide](../../../docs/ProofGuide.md) for an exact
example.
