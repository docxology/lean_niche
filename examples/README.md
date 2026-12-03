# LeanNiche examples

Start with the [native examples](../docs/examples.md) for checked Lean
regressions and the Python CLI help. These runnable examples combine numerical
computations, plotting, and evidence collection:

| Example | Scope |
| --- | --- |
| [Statistical analysis](statistical_analysis_example.py) | Sample data, summary statistics, and visualizations. |
| [Dynamical systems](dynamical_systems_example.py) | Simulated dynamics and plotted trajectories. |
| [Control theory](control_theory_example.py) | Controller examples and numerical responses. |
| [Integration showcase](integration_showcase_example.py) | A workflow spanning multiple numerical examples. |

The [local setup](../docs/deployment.md) prepares the pinned compiler and
locked Python environment. Run an example with a private working directory
because it writes to a relative `outputs/` directory. The historical CI
shows the working-directory and import setup used for those examples.
[Historical CI example step](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/.github/workflows/ci.yml#L83-L93)

Read the evidence status alongside the [retained outputs](../outputs/README.md).
Use the [compiler contract](../docs/deployment.md#python-and-compiler-integration)
when a result depends on a checked theorem. The
[earlier examples guide](https://github.com/docxology/lean_niche/blob/cb45a6957b787ea01e7a257805aeaf976573701d/examples/README.md)
records the original examples documentation and planned demonstrations.
