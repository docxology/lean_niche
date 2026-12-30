# Examples

Start with `lake exe test_suite` and `lake env lean FloatCounterexamples.lean`
from the [setup guide](deployment.md). These run the repository's checked
regression executable and its separate Float counterexample controls.

Use the current Python CLI help to discover analysis and plotting commands.

```sh
uv run --no-sync --python 3.13 lean-niche --help
```

From the checkout root after the [locked Python setup](deployment.md#python-and-compiler-integration),
create a JSON sample in a temporary directory. The first run prints statistics.
The second saves a formatted report beside the sample.

```sh
run_dir="$(mktemp -d)"
printf '%s\n' '[1,2,3,4,5,6,7,8,9,10]' > "$run_dir/samples.json"
uv run --no-sync --python 3.13 lean-niche analyze-data --data "$run_dir/samples.json"
uv run --no-sync --python 3.13 lean-niche analyze-data --data "$run_dir/samples.json" --output "$run_dir/report.txt"
```

The Python example sources are in [examples/](../examples/README.md).
Run an example from a private output directory to keep its results separate
from the retained repository artifacts. Python numerical results and plots
illustrate the computations. A theorem claim requires its own compiler and
axiom report for the submitted source.

## Interpreting the numerical examples

The PID simulation uses forward Euler for `x″ + 2ζωₙx′ + ωₙ²x = ωₙ²u`,
which has unit steady-state gain. Settling starts at the first sample from
which the absolute error stays below 2% of the unit step through the last sample.
If the final error is outside the band, the JSON time is `null` and the
report and plot show “Not settled”. The separate continuous-time LQR
example uses state cost `10I` and input cost `I`. The statistical example
uses two-sided Student t intervals for means with at least two observations.
Saved datasets contain numeric arrays. The report uses the sample size from
each analysis, counting before-and-after pairs once.

The trajectory estimator fits the initial growth of log distances between
nearby states sampled at different times. For Lyapunov detection, supply one
finite timestamp per state on a strictly increasing, uniformly spaced grid
with at least two samples. Invalid grids raise `ValueError`.
The result is a finite-time estimate. A constant trajectory yields zero
measurable separation growth. For the nonlinear oscillator, mechanical energy
changes at rate `γy²` before integration error.

The vehicle simulation includes the initial state and ends at the requested
duration. It shortens the last interval when needed. For example, a 30 s run
at 0.1 s intervals has 301 states and 300 controls. The analysis requires
finite speed, tracking error and control effort samples, with one strictly
increasing timestamp per state. Invalid samples raise `ValueError`.
Settling time measures elapsed time from the start of the run until the
error stays within 10% of its mean through the last sample.

The vehicle analysis uses JSON `null` for undefined or unevaluated metrics,
including a settling time when the final error is outside the band.
Correlations pair each control with its resulting state. A constant series
has no defined correlation with any series, including itself. The dashboard
and report show measured RMS tracking error. A single run cannot certify
stability, safety, model accuracy or compliance with design limits.

The [retained example execution report](../outputs/examples_execution_report.md)
describes its original run. Re-run the relevant case to obtain a current result.
