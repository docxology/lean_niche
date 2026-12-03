# LeanNiche source code

The [Lake configuration](../lakefile.toml) defines the public library and the
`lean_niche` and `test_suite` executables. Use the [architecture guide](../docs/architecture.md)
for their entry points and the [local setup guide](../docs/deployment.md) to
reproduce the checks.

## Source layout

- [`lean/`](lean/README.md) holds the public import root, exact rational models,
  Float computation modules, and retained research drafts. The
  [sorting and GCD draft](lean/computation/README.md) and
  [Lyapunov draft](lean/dynamics/README.md) contain admitted statements and
  sit outside the default library's import graph.
- [`python/`](python/README.md) holds the Lean runner, example orchestration,
  numerical analysis, plotting, and command-line utilities.
- [`latex/`](latex/README.md) holds the standalone Lean-to-LaTeX converter.
- [`tests/`](tests/README.md) documents the executable regression controls,
  Python compiler contract, converter tests, and retained test files.
- [`src/`](src/README.md) records older generated Lean artifacts and their
  paths.

The [exact-model guide](../docs/exact-models.md) describes the rational proofs
and executable Float witnesses. See the [workflow history](../docs/development.md#hosted-workflow-history)
for the revisions and environments of hosted checks.
