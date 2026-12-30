"""Regression tests for the vehicle simulation, analysis and cross-domain validation."""

import json

import numpy as np
import pytest

from src.python.integration import IntegrationAnalyzer, MultiDomainAnalyzer, VehicleSimulator


def _make_results(
    *,
    tracking_mean: float,
    speed_mean: float,
    correlations: list,
    steady_state_error: float,
    overshoot: float,
    max_speed: float,
    chaos: bool = False,
):
    return {
        'statistical_analysis': {
            'tracking_analysis': {'mean': tracking_mean},
            'speed_analysis': {'mean': speed_mean},
            'correlation_analysis': correlations,
        },
        'dynamical_analysis': {
            'bifurcation_analysis': {'chaos_detection': chaos},
        },
        'control_analysis': {
            'controller_performance': {
                'steady_state_error': steady_state_error,
                'overshoot': overshoot,
                'control_effort': 0.5,
            },
            'stability_margins': {
                'gain_margin': '6 dB',
                'phase_margin': '45 deg',
            },
        },
        'simulation_metadata': {'max_speed': max_speed},
    }


def test_empty_results_report_insufficient_data():
    validation = MultiDomainAnalyzer().cross_domain_validation({})

    assert validation['status'] == 'insufficient_data'
    consistency = validation['statistical_dynamical_consistency']
    assert consistency['status'] == 'insufficient_data'
    assert consistency['available'] is False
    assert consistency['consistency_score'] is None
    assert consistency['consistency_score'] != 0.85
    assert validation['control_stability_validation']['stability_verified'] is None
    assert validation['integration_quality_metrics']['overall_integration_score'] is None


def test_validation_depends_on_input_results():
    analyzer = MultiDomainAnalyzer()

    low_error = _make_results(
        tracking_mean=0.05,
        speed_mean=5.0,
        correlations=[[1.0, 0.1, 0.2], [0.1, 1.0, 0.3], [0.2, 0.3, 1.0]],
        steady_state_error=0.05,
        overshoot=0.1,
        max_speed=5.0,
    )
    high_error = _make_results(
        tracking_mean=2.0,
        speed_mean=4.0,
        correlations=[[1.0, 0.9, 0.8], [0.9, 1.0, 0.7], [0.8, 0.7, 1.0]],
        steady_state_error=1.5,
        overshoot=2.0,
        max_speed=4.0,
        chaos=True,
    )

    low_validation = analyzer.cross_domain_validation(low_error)
    high_validation = analyzer.cross_domain_validation(high_error)

    assert low_validation['status'] == 'validated'
    assert high_validation['status'] == 'validated'
    assert (
        low_validation['statistical_dynamical_consistency']['consistency_score']
        != high_validation['statistical_dynamical_consistency']['consistency_score']
    )
    assert (
        low_validation['integration_quality_metrics']['overall_integration_score']
        != high_validation['integration_quality_metrics']['overall_integration_score']
    )
    assert low_validation['control_stability_validation']['stability_verified'] is True
    assert high_validation['control_stability_validation']['stability_verified'] is False
    assert high_validation['statistical_dynamical_consistency']['issues_found']


def test_integrated_analysis_keeps_divergent_final_state_and_withholds_unmeasured_claims():
    data = {
        "time": [0, 0.5, 1, 1.5],
        "derived_metrics": {
            "speed": [2, 4, 8, 16],
            "tracking_error": [0, 1, 2, 4],
            "control_effort": [0.5, 1, 2],
        },
    }
    result = IntegrationAnalyzer().perform_integrated_analysis(data)
    metadata = result["simulation_metadata"]
    assert metadata["max_speed"] == 16
    assert metadata["avg_tracking_error"] == 1.75
    assert metadata["rms_tracking_error"] == pytest.approx((21 / 4) ** 0.5)
    dynamics = result["dynamical_analysis"]
    assert dynamics["stability_analysis"]["stability_type"] is None
    assert dynamics["stability_analysis"]["equilibria_found"] is None
    assert dynamics["bifurcation_analysis"]["bifurcations_found"] is None
    assert dynamics["bifurcation_analysis"]["chaos_detection"] is None
    control = result["control_analysis"]
    assert control["controller_performance"]["settling_time"] is None
    assert control["controller_performance"]["steady_state_error"] == 1.75
    assert all(value is None for value in control["stability_margins"].values())
    assert control["system_identification"]["model_accuracy"] is None
    assert control["system_identification"]["validation_error"] is None
    integration = result["integration_analysis"]
    correlations = integration["statistical_control"]
    assert correlations["correlation_control_error"] == pytest.approx(1)
    assert correlations["prediction_accuracy"] is None
    assert integration["overall_system"]["performance_metrics"] is None
    assert integration["overall_system"]["safety_properties"] is None
    validation = MultiDomainAnalyzer().cross_domain_validation(result)
    assert validation["control_stability_validation"]["margins_satisfied"] is None
    assert validation["status"] == "insufficient_data"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("field", ["time", "speed", "tracking_error", "control_effort"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_vehicle_samples_are_rejected_before_analysis(field, invalid):
    metrics = {"speed": [1, 2, 3], "tracking_error": [0, 1, 2], "control_effort": [1, 2]}
    data = {"time": [0, 1, 2], "derived_metrics": metrics}
    samples = data["time"] if field == "time" else metrics[field]
    samples[-1] = invalid
    with pytest.raises(ValueError, match=field):
        IntegrationAnalyzer().perform_integrated_analysis(data)


def test_vehicle_statistics_reject_overflow_instead_of_returning_infinity():
    metrics = {"speed": [1, 2, 3], "tracking_error": [0, 1, 1e200], "control_effort": [1, 2]}
    with pytest.raises(FloatingPointError):
        IntegrationAnalyzer().perform_integrated_analysis({"time": [0, 1, 2], "derived_metrics": metrics})


@pytest.mark.parametrize("time", [[0, 1], [0, 1, 1], [0, 2, 1]])
def test_vehicle_settling_requires_one_ordered_timestamp_per_error(time):
    with pytest.raises(ValueError, match="timestamp"):
        IntegrationAnalyzer()._compute_settling_time([0, 2, 1], time)


@pytest.mark.parametrize(("time", "elapsed"), [([0, 1, 2], 2.0), ([8, 8.25, 8.5], 0.5)])
def test_vehicle_enters_mean_band_at_final_sample(time, elapsed):
    result = IntegrationAnalyzer().perform_integrated_analysis({
        "time": time,
        "derived_metrics": {
            "speed": [1, 2, 3],
            "tracking_error": [0, 2, 1],
            "control_effort": [1, 2],
        },
    })
    assert result["control_analysis"]["controller_performance"]["settling_time"] == elapsed
    assert result["simulation_metadata"]["total_time"] == elapsed
    assert result["simulation_metadata"]["rms_tracking_error"] == pytest.approx(np.sqrt(5 / 3))
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("duration", "dt", "intervals"),
    [(30.0, 0.1, 300), (0.3, 0.1, 3), (0.7, 0.3, 3), (0.2, 0.5, 1)],
)
def test_vehicle_reference_and_state_share_the_reported_grid(duration, dt, intervals):
    data = VehicleSimulator().generate_vehicle_simulation_data({"simulation_time": duration, "dt": dt})
    time = np.asarray(data["time"])
    assert len(time) == intervals + 1
    assert time[0] == 0 and time[-1] == duration
    np.testing.assert_allclose(time[:-1], np.arange(intervals) * dt)
    np.testing.assert_allclose(data["reference_trajectory"]["x"], 10 * np.sin(time * 0.5))
    np.testing.assert_allclose(data["reference_trajectory"]["y"], 5 * np.sin(time))
    steps = np.diff(time)
    assert np.all(steps > 0)
    state = data["vehicle_state"]
    controls = data["control_inputs"]
    assert len(data["derived_metrics"]["control_effort"]) == intervals
    np.testing.assert_allclose(np.diff(state["heading"]), steps * controls["steering"], atol=1e-12)
    for axis, direction in (("x", np.cos), ("y", np.sin)):
        velocity = np.asarray(state[f"{axis}_velocity"])
        increments = steps * controls["throttle"] * 5 * direction(state["heading"][:-1])
        np.testing.assert_allclose(np.diff(velocity), increments, atol=1e-12)
        np.testing.assert_allclose(np.diff(state[f"{axis}_position"]), steps * velocity[1:], atol=1e-12)
    result = IntegrationAnalyzer().perform_integrated_analysis(data)
    assert result["simulation_metadata"]["total_time"] == duration
    assert result["simulation_metadata"]["time_steps"] == intervals + 1
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "params", [{"dt": 0}, {"dt": np.nan}, {"simulation_time": -1}, {"simulation_time": np.inf}]
)
def test_vehicle_simulation_requires_a_finite_positive_duration_and_step(params):
    with pytest.raises(ValueError, match="finite and positive"):
        VehicleSimulator().generate_vehicle_simulation_data(params)


def test_constant_series_has_no_correlation_or_relative_overshoot():
    result = IntegrationAnalyzer().perform_integrated_analysis({
        "time": [0, 1, 2],
        "derived_metrics": {
            "speed": [1, 1, 1],
            "tracking_error": [0, 0, 0],
            "control_effort": [0, 0],
        },
    })
    assert result["integration_analysis"]["statistical_control"]["correlation_speed_error"] is None
    performance = result["control_analysis"]["controller_performance"]
    assert performance["overshoot"] is None
    assert performance["settling_time"] == 0
    json.dumps(result, allow_nan=False)


def test_constant_decimal_samples_do_not_create_correlation_evidence():
    result = IntegrationAnalyzer().perform_integrated_analysis({
        "time": [0, 1, 2, 3],
        "derived_metrics": {
            "speed": [0.1] * 4,
            "tracking_error": [0.1] * 4,
            "control_effort": [0.1] * 3,
        },
    })
    # The mean of three binary64 copies of 0.1 can differ from each sample.
    matrix = result["statistical_analysis"]["correlation_analysis"]
    assert matrix == [[None] * 3 for _ in range(3)]
    associations = result["integration_analysis"]["statistical_control"]
    assert associations["correlation_speed_error"] is None
    assert associations["correlation_control_error"] is None
    validation = MultiDomainAnalyzer().cross_domain_validation(result)
    evidence = validation["statistical_dynamical_consistency"]["evidence"]
    assert evidence["off_diagonal_correlation_count"] == 0
    json.dumps(result, allow_nan=False)


def test_aligned_constant_masks_only_its_own_row_and_column():
    result = IntegrationAnalyzer().perform_integrated_analysis({
        "time": [0, 1, 2, 3],
        "derived_metrics": {
            # Only the initial speed differs, before a control was applied.
            "speed": [9.0, 0.1, 0.1, 0.1],
            "tracking_error": [0, 1, 2, 3],
            "control_effort": [3, 2, 1],
        },
    })
    matrix = result["statistical_analysis"]["correlation_analysis"]
    assert matrix[0] == [None] * 3
    assert [row[0] for row in matrix] == [None] * 3
    assert matrix[1][1:] == pytest.approx([1, -1])
    assert matrix[2][1:] == pytest.approx([-1, 1])
    associations = result["integration_analysis"]["statistical_control"]
    assert associations["correlation_speed_error"] is None
    assert associations["correlation_control_error"] == pytest.approx(-1)
    json.dumps(result, allow_nan=False)
