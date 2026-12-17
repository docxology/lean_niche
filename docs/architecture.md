# LeanNiche architecture

| Component | Role |
| --- | --- |
| [Lake targets](../lakefile.toml) | The default build checks the library, the `lean_niche` executable, and the `test_suite` executable. |
| [Library imports](../src/lean/LeanNiche.lean) | The public root imports the supported exact-model and computation modules. |
| [Exact linear algebra](../src/lean/LeanNiche/ExactLinearAlgebra.lean) and [exact statistics](../src/lean/LeanNiche/ExactStatistics.lean) | Rational models with checked identities and printed axiom dependencies. |
| [Python Lean runner](../src/python/core/lean_runner.py) | Invokes Lean, checks compiler and axiom results, and writes proof-evidence reports. |
| [Python CLI](../src/python/cli.py) | Analysis and plotting entry points exposed through the Python package. |
| [Example outputs](../outputs/README.md) | Generated or retained reports and proof source with separate evidence status. |

The [Lake manifest](../lake-manifest.json) has no external packages. To determine
what the default build checks, follow the public imports and executable roots.
The [source inventory](../src/lean/README.md#retained-drafts) identifies the
separately scoped drafts. Verify an individual claim against the source, the
recorded toolchain, and the compiler output for that declaration.

See the [interface guide](api/README.md) for commands, public declarations,
and Python integration contracts.
