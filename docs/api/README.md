# LeanNiche interfaces

[Core verification](../deployment.md) prepares the Lean toolchain and locked
Python environment. The library, Lake executables, and Python commands run
locally. The [methods manuscript](../manuscript/README.md) describes the
evidence and links to its separate build.

## Lean library and executables

Import `LeanNiche` to load the modules listed in the
[root library module](../../src/lean/LeanNiche.lean). Declarations are defined
in the corresponding module namespaces.

| Area | Source and contract |
| --- | --- |
| Exact linear algebra | [`LeanNiche.ExactLinearAlgebra`](../../src/lean/LeanNiche/ExactLinearAlgebra.lean) defines rational vectors and matrices indexed by `Fin`. The module includes `vector_add`, `scalar_mult`, and checked identities for these rational operations. |
| Exact statistics | [`LeanNiche.ExactStatistics`](../../src/lean/LeanNiche/ExactStatistics.lean) defines `Sample`, `sample_mean`, and `ConfidenceInterval`, with checked singleton-mean and interval-order results. |
| Float linear algebra and statistics | [`LeanNiche.LinearAlgebra`](../../src/lean/LeanNiche/LinearAlgebra.lean) and [`LeanNiche.Statistics`](../../src/lean/LeanNiche/Statistics.lean) provide computational interfaces. The [exact-model guide](../exact-models.md) distinguishes their runtime behavior from the rational proofs and documents the proof API changes. |
| Computation and support | [Computational](../../src/lean/LeanNiche/Computational.lean) and [WorkingComputations](../../src/lean/LeanNiche/WorkingComputations.lean) include natural-number examples. [Basic](../../src/lean/LeanNiche/Basic.lean), [Utils](../../src/lean/LeanNiche/Utils.lean), and [Tactics](../../src/lean/LeanNiche/Tactics.lean) provide library support. |

[Lake](../../lakefile.toml) builds the library and two executables by default.
`lake exe lean_niche` prints the project's command guide.
`lake exe test_suite` runs the executable regression assertions.
See the [source inventory](../../src/lean/README.md) for the separate drafts.

## Python commands

The [package metadata](../../pyproject.toml) installs `lean-niche` and
`lean-niche-viz` from [`src.python.cli`](../../src/python/cli.py).

| Command | Behavior |
| --- | --- |
| `lean-niche analyze-data --data FILE [--output FILE]` | Reads a JSON dataset, prints analysis, or writes a statistical report to the requested path. The command exits with status 1 if `--data` is omitted. |
| `lean-niche plot-function --function EXPR [--domain MIN,MAX] [--title TEXT]` | Evaluates a bounded mathematical expression (`lambda x: x**2` or an expression in `x` using arithmetic and documented functions such as `sin`, `cos`, `exp`, `log`, and `sqrt`) and builds a plot over the given domain. Unsupported Python syntax is rejected with a nonzero exit status. The command has no file-output option. |
| `lean-niche gallery`, `lean-niche-viz` | Run the same gallery implementation and write sample visualizations. |
| `lean-niche info` | Prints a system-information heading. |

## Python integrations

[The package initializer](../../src/python/__init__.py) defines
`src.python.__all__`. It exports the five classes below and a
[utility Click group](../../src/python/utils/cli.py) with plotting,
analysis, network visualization, gallery, export, and information commands.
That group belongs to the Python import surface. The installed commands
above follow the package metadata.

| Export | Behavior |
| --- | --- |
| [`LeanRunner`](../../src/python/core/lean_runner.py) | `run_lean_code(code, imports=None)` compiles submitted source and returns parsed results, compiler output, success, and timing. `run_theorem_verification(theorem_code, imports=None)` also requires recorded acceptable kernel axiom evidence for at least one theorem or lemma. `run_algorithm_verification(algorithm_code, test_cases, imports=None)` runs the supplied `expression` and `expected` assertions and reports each outcome. |
| [`LeanNicheOrchestratorBase`](../../src/python/core/orchestrator_base.py) | Base for example pipelines that prepare Lean code, run domain analysis, and produce outputs. Subclasses supply domain analysis and visualizations. |
| [`ComprehensiveMathematicalAnalyzer`](../../src/python/analysis/comprehensive_analysis.py) | Numerical analysis of functions and datasets, with reporting helpers. |
| [`MathematicalDataGenerator`](../../src/python/analysis/data_generator.py) | Creates sample functions, statistical datasets, time series, and networks, with a seed option and save/load helpers. |
| [`MathematicalVisualizer`](../../src/python/visualization/visualization.py) | Builds figures for functions, trajectories, and other data. The [visualization package](../../src/python/visualization/__init__.py) also exports the statistical and dynamical helpers and gallery function. |

For implementation work, the [Python source guide](../../src/python/README.md)
maps the domain modules, [the Lean core guide](../../src/python/core/README.md)
maps runner internals, and the [script guide](../../scripts/README.md) lists
checkout-local support commands. Exercise the [compiler contract tests](../../src/tests/python/test_runtime_compiler_contract.py)
against the pinned Lean compiler when editing verification behavior.
