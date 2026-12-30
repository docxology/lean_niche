"""Check rendered measurements in the console, text files and example reports."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.text import Text

from examples.run_all_examples import ExampleRunner
from src.python.analysis.analysis import MathematicalAnalyzer
from src.python.core.lean_runner import LeanRunner
from src.python.integration import IntegrationAnalyzer
from src.python.visualization import MathematicalVisualizer


def test_function_table_and_multiline_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    analyzer = MathematicalAnalyzer()
    analysis = {
        "domain": (-2, 3),
        "range": (-1.25, 2.75),
        "mean": 0.8125,
        "std": 0.5,
        "median": 1.125,
        "zeros": [-0.75, 1.5],
        "extrema": {"maxima": [(2, 2.75)], "minima": [(0, -1.25)]},
        "periodicity": 4.25,
    }
    analyzer._generate_analysis_report(analysis, "Sample", "sample.txt")
    rendered = capsys.readouterr().out
    for value in (
        "(-2.00, 3.00)", "(-1.25, 2.75)", "0.8125", "0.5000", "1.1250",
        "-0.75, 1.50", "(2.00, 2.75)", "(0.00, -1.25)", "4.2500",
    ):
        assert value in rendered
    lines = (analyzer.output_dir / "sample.txt").read_text().splitlines()
    assert lines[:2] == ["# Sample", ""]
    assert "Mean: 0.8125" in lines
    assert "Periodicity: 4.25" in lines


def test_verification_report_formats_counts_and_rate():
    metrics = {"total_tests": 4, "passed_tests": 3, "failed_tests": 1, "success_rate": 75}
    report = LeanRunner().create_mathematical_report("", {"performance_metrics": metrics})
    assert "Success Rate: 75.0%" in report
    assert "Passed: 3" in report
    assert ".1f.2f.3f" not in report


@pytest.mark.skipif(not shutil.which("lean"), reason="Requires real compiler output")
@pytest.mark.parametrize("proof", ["rfl", "by sorry", "by exact True.intro"])
def test_verification_report_uses_only_accepted_receipts(proof):
    runner = LeanRunner()
    source = (
        '#eval IO.println "theorem printedOnly : True := True.intro"\n'
        '#eval IO.println "def printedValue : Nat := 8"\n'
        'def checkedValue : Nat := 7\n'
        f'theorem checkedProof : checkedValue = 7 := {proof}\n'
    )
    result = runner.run_lean_code(source)
    assert "theorem printedOnly" in result["stdout"]
    assert "def printedValue" in result["stdout"]
    report = runner.create_mathematical_report(source, result)
    rendered = report.split("## Verification Results", 1)[1]
    assert "**printedOnly**" not in rendered
    assert "**printedValue**" not in rendered
    if proof == "rfl":
        assert result["success"], result
        assert "VERIFICATION SUCCESSFUL" in rendered
        assert "Theorems Proven (1)" in rendered and "**checkedProof**" in rendered
        assert "Definitions Created (1)" in rendered and "**checkedValue**" in rendered
    else:
        assert not result["success"]
        assert "VERIFICATION FAILED" in rendered
        assert "Theorems Proven" not in rendered
        assert "Definitions Created" not in rendered


def test_example_summary_prints_actual_success_rate(tmp_path, capsys):
    runner = ExampleRunner(str(tmp_path))
    runner.generate_summary_report(
        [
            {"example": runner.all_examples[0], "success": True},
            {"example": runner.all_examples[1], "success": False},
        ],
        total_time=2.5,
    )
    output = capsys.readouterr().out
    assert "Success Rate: 50.0%" in output
    assert "Total Execution Time: 2.50 seconds" in output
    report = (tmp_path / "examples_execution_report.md").read_text()
    assert "Execution success measures example completion" in report
    assert "Lean-verified" not in report


@pytest.mark.parametrize("times", [[None, 0.5, 0.0], [None, None, None]])
def test_settling_time_comparison_omits_and_labels_unobserved_times(times):
    axis = Figure().subplots()
    names = ["Off", "P", "PID"]
    MathematicalVisualizer._plot_settling_times(axis, names, times)
    assert [tick.get_text() for tick in axis.get_xticklabels()] == names
    assert [bar.get_height() for bar in axis.patches] == [t for t in times if t is not None]
    assert [(text.get_position()[0], text.get_text()) for text in axis.texts] == [
        (index, "Not settled") for index, t in enumerate(times) if t is None
    ]


@pytest.mark.skipif(not shutil.which("lean"), reason="Example setup requires Lean")
def test_control_report_includes_settling_status_and_both_complex_spectra(tmp_path):
    from examples.control_theory_example import ControlTheoryOrchestrator

    orch = ControlTheoryOrchestrator(output_dir=str(tmp_path))
    stability = orch.analyze_system_stability()
    pid = orch.design_pid_controller()
    report = orch.generate_comprehensive_report(pid, stability).read_text()
    assert "| Not settled |" in report
    measured = [row["settling_time"] for row in pid if row["settling_time"] is not None]
    assert measured
    for t in measured:
        assert f"| {t:.2f} |" in report
    orch.save_analysis_data(pid, stability)
    saved = json.loads((orch.data_dir / "pid_simulation_results.json").read_text())
    assert [row["settling_time"] for row in saved] == [row["settling_time"] for row in pid]
    assert "-1.0000+1.7321j" in report
    for pole in stability["closed_loop_eigenvalues"]:
        assert f"{pole:.4f}" in report


@pytest.mark.skipif(not shutil.which("lean"), reason="Example setup requires Lean")
def test_period_report_uses_reentry_time_after_departure(tmp_path):
    from examples.dynamical_systems_example import DynamicalSystemsOrchestrator

    orch = DynamicalSystemsOrchestrator(output_dir=str(tmp_path))
    times = np.array([0, 0.02, np.pi, 2 * np.pi])
    orbit = {
        "time": times,
        "trajectory": np.column_stack((np.cos(times), np.sin(times))),
        "initial_condition": (1.0, 0.0),
        "energy": np.full(len(times), 0.5),
    }
    report = orch.generate_comprehensive_report({}, {"trajectories": [orbit]}).read_text()
    assert "| 0.00 | 6.28 |" in report
    assert "draft contains admissions" in report
    assert "formal guarantees" not in report
    assert "Lean-Verified Methods" not in report


@pytest.mark.skipif(not shutil.which("lean"), reason="Example setup requires Lean")
@pytest.mark.parametrize(
    ("level", "bounds", "width"),
    [(0.95, "[1.04, 4.96]", "3.93"), (0.99, "[-0.26, 6.26]", "6.51")],
)
def test_statistical_report_shows_numerical_intervals_and_scope(tmp_path, level, bounds, width):
    from examples.statistical_analysis_example import StatisticalAnalysisOrchestrator

    orch = StatisticalAnalysisOrchestrator(output_dir=str(tmp_path))
    samples = np.arange(1, 6)
    data = {
        "sample": {"name": "Sample", "data": samples},
        "treatment": {"name": "Treatment", "data": {"before": samples, "after": 2 * samples}},
    }
    results = orch.stats_analyzer.perform_comprehensive_analysis(data)
    for result in results.values():
        result["confidence_interval"] = orch._compute_confidence_interval(samples, level)
    report = orch.generate_comprehensive_report(results).read_text()
    assert "| Sample | 5 |" in report
    assert "| Treatment | 5 |" in report
    assert f"{level:.0%} Confidence Interval**: {bounds}" in report
    assert f"{level:.0%} CI**: {bounds}" in report
    assert f"Confidence Interval Width**: {width}" in report
    assert "The statistical estimates and tests are numerical results" in report
    assert "All statistical formulas verified" not in report


@pytest.mark.skipif(not shutil.which("lean"), reason="Example setup requires Lean")
def test_statistical_sample_counts_survive_saving_and_reloading(tmp_path):
    from examples.statistical_analysis_example import StatisticalAnalysisOrchestrator

    orch = StatisticalAnalysisOrchestrator(output_dir=str(tmp_path))
    generated = orch.generate_sample_data()
    orch.perform_comprehensive_analysis(generated)
    saved = json.loads((orch.reports_dir / "analysis_results.json").read_text())
    counts = {"heights": 100, "scores": 80, "reaction_times": 60, "treatment": 50}
    reloaded = {
        key: json.loads((orch.data_dir / f"{key}_data.json").read_text()) for key in counts
    }
    for key, dataset in reloaded.items():
        assert saved[key]["dataset_info"] == dataset
        if key == "treatment":
            for group in ("before", "after"):
                assert dataset["data"][group] == generated[key]["data"][group].tolist()
        else:
            assert dataset["data"] == generated[key]["data"].tolist()

    replay = orch.stats_analyzer.perform_comprehensive_analysis(reloaded)
    # The report must still describe the analyzed observations if a raw file changes.
    (orch.data_dir / "scores_data.json").write_text(json.dumps({"data": [99]}))
    report = orch.generate_comprehensive_report({}).read_text()
    for key, count in counts.items():
        assert replay[key]["sample_size"] == saved[key]["sample_size"] == count
        assert replay[key]["confidence_interval"] == saved[key]["confidence_interval"]
        assert f"| {generated[key]['name']} | {count} |" in report


@pytest.fixture(scope="module")
def divergent_vehicle_dashboard(tmp_path_factory):
    output = tmp_path_factory.mktemp("vehicle_plots")
    data = {
        "time": [8, 8.25, 8.5, 8.75],
        "vehicle_state": {
            "x_position": [0, 1, 3, 7],
            "y_position": [0] * 4,
            "x_velocity": [2, 4, 8, 16],
            "y_velocity": [0] * 4,
            "heading": [0] * 4,
        },
        "reference_trajectory": {"x": [0, 0, 1, 3], "y": [0] * 4},
        "derived_metrics": {
            "speed": [2, 4, 8, 16],
            "tracking_error": [0, 1, 2, 4],
            "control_effort": [1, 1, 1],
        },
    }
    results = IntegrationAnalyzer().perform_integrated_analysis(data)

    # Keep the real figures for inspection after pyplot closes them. Save small PNGs.
    figures = {}
    savefig = Figure.savefig

    def save_and_record(figure, fname, **kwargs):
        kwargs["dpi"] = 40
        savefig(figure, fname, **kwargs)
        figures[Path(fname).name] = figure

    with pytest.MonkeyPatch.context() as patch, rc_context():
        patch.setattr(Figure, "savefig", save_and_record)
        visualizer = MathematicalVisualizer(output_dir=output)
        visualizer.create_integration_visualizations(data, results, output)
    return data, results, figures


def test_vehicle_dashboard_uses_measured_error_and_withholds_verdicts(divergent_vehicle_dashboard):
    data, _, figures = divergent_vehicle_dashboard
    dashboard = figures["statistical_dashboard.png"]
    text = "\n".join(artist.get_text() for artist in dashboard.findobj(Text))
    for line in (
        "RMS Tracking Error: 2.291 m", "Stability: Not evaluated",
        "Safety Properties: Not evaluated", "Design Specifications: Not evaluated",
    ):
        assert line in text
    for verdict in ("Stable Operation", "Controllable", "Good Tracking", "Safe Performance"):
        assert verdict not in text
    plots = figures["vehicle_simulation.png"]
    labels = [artist.get_text() for artist in plots.findobj(Text)]
    assert "Speed Limit" not in labels and "Error Threshold" not in labels
    effort = next(ax for ax in plots.axes if ax.get_title() == "Control Effort Over Time")
    np.testing.assert_array_equal(effort.lines[0].get_xdata(), data["time"][1:])


@pytest.mark.skipif(not shutil.which("lean"), reason="Example setup requires Lean")
def test_showcase_reports_only_observed_performance(tmp_path, divergent_vehicle_dashboard):
    from examples.integration_showcase_example import IntegrationShowcaseOrchestrator

    orch = IntegrationShowcaseOrchestrator(output_dir=str(tmp_path))
    data, plotted, figures = divergent_vehicle_dashboard
    results = orch.perform_integrated_analysis(data)
    assert results == plotted
    orch.save_comprehensive_data(data, results)
    assert json.loads((orch.data_dir / "analysis_results.json").read_text()) == results
    report = orch.generate_final_report(data, results).read_text()
    assert "Simulation Time**: 0.75 seconds" in report
    assert "Control-Error Correlation**: Not evaluated" in report
    dashboard = figures["statistical_dashboard.png"]
    summary = next(ax for ax in dashboard.axes if ax.get_title() == "Simulation Results")
    assert summary.texts
    for text in summary.texts:
        assert text.get_text() in report.replace("**", "")

    orch.create_execution_summary()
    metrics = json.loads((tmp_path / "execution_summary.json").read_text())["performance_metrics"]
    assert metrics["tracking_accuracy"] == pytest.approx(np.sqrt(21 / 4))
    assert metrics["stability"] is None
    assert metrics["time_steps"] == 4
    assert metrics["simulation_time"] == 0.75
    assert orch._compute_settling_time(data["derived_metrics"]["tracking_error"], data["time"]) is None
    assert orch._compute_settling_time([0, 2, 1], data["time"][:3]) == 0.5


@pytest.mark.skipif(not shutil.which("lean"), reason="Example setup requires Lean")
def test_showcase_marks_repeated_decimal_correlations_unavailable(tmp_path):
    from examples.integration_showcase_example import IntegrationShowcaseOrchestrator

    orch = IntegrationShowcaseOrchestrator(output_dir=str(tmp_path))
    metrics = {"speed": [0.1] * 4, "tracking_error": [0.1] * 4, "control_effort": [0.1] * 3}
    data = {"time": [0, 1, 2, 3], "derived_metrics": metrics}
    results = orch.perform_integrated_analysis(data)
    report = orch.generate_final_report(data, results).read_text()
    assert "Speed-Error Correlation**: Not evaluated" in report
    assert "Control-Error Correlation**: Not evaluated" in report
    assert orch._compute_correlations(list(metrics.values())) == [[None] * 3 for _ in range(3)]
