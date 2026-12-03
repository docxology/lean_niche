# LeanNiche Core Library

**Layout**: Advanced.lean, Basic.lean, computational modules, domain-specific modules, generated_artifacts/
**Basic/Advanced**: Core mathematical foundations
**Computational**: ComputationalTests.lean, WorkingComputations.lean
**Domain modules**: ControlTheory.lean, DynamicalSystems.lean, Statistics.lean, etc.
**Generated**: generated_artifacts/ contains machine-generated proofs
**Main entry**: LeanNicheMain.lean, Main.lean for library coordination
**Utilities**: Setup.lean, Tactics.lean, Utils.lean, Visualization.lean

Follow the [public import root](../LeanNiche.lean) and the [module inventory](README.md)
to distinguish the library from retained research modules. Run
`lake --wfail build` from the repository root to compile the public library
and the default executables.
