"""Numerical checks against known gains, trajectories and sampling distributions."""

import numpy as np
import pytest
from scipy.signal import dstep

from src.python.control.control_theory import ControlTheoryAnalyzer, _discrete_plant
from src.python.dynamical.dynamical_systems import (
    ChaosDetector,
    DynamicalSystemsAnalyzer,
    NonlinearOscillatorAnalyzer,
)
from src.python.statistical.statistical_analysis import StatisticalAnalyzer


@pytest.mark.parametrize("dt", [0.01, 0.025])
def test_second_order_plant_has_unit_dc_gain(dt):
    a1, a2, b0 = _discrete_plant(2.0, 0.3, dt)
    _, (response,) = dstep(([b0], [1, -a1, -a2], dt), n=int(30 / dt))
    assert response[-1, 0] == pytest.approx(1.0, abs=1e-6)


def test_proportional_feedback_uses_current_sample_and_correct_steady_state():
    dt = 0.01
    (result,) = ControlTheoryAnalyzer().design_pid_controller(
        {"dt": dt, "simulation_time": 30},
        [{"name": "P", "kp": 2.0, "ki": 0.0, "kd": 0.0}],
    )
    # Euler steps from rest: the first input changes velocity, then position.
    np.testing.assert_allclose(result["output"][:3], [0, 0, 8 * dt**2])
    np.testing.assert_allclose(result["control_signal"], 2 * (1 - result["output"]))
    # y = u = 2(1-y) at equilibrium.
    assert result["output"][-1] == pytest.approx(2 / 3, abs=1e-5)
    assert result["steady_state_error"] == pytest.approx(1 / 3, abs=1e-5)
    assert result["settling_time"] is None


def test_final_sample_entry_and_never_settled_are_distinct():
    stopped, entered = ControlTheoryAnalyzer().design_pid_controller(
        {"dt": 0.25, "simulation_time": 0.75},
        [
            {"name": "Off", "kp": 0, "ki": 0, "kd": 0},
            {"name": "P", "kp": 4, "ki": 0, "kd": 0},
        ],
    )
    # At t = 0.5 the first nonzero position is (omega_n * dt)^2 * kp.
    np.testing.assert_array_equal(stopped["output"], [0, 0, 0])
    np.testing.assert_array_equal(entered["output"], [0, 0, 1])
    assert stopped["settling_time"] is None
    assert entered["settling_time"] == entered["time"][-1] == 0.5


def test_settling_time_requires_every_remaining_sample_in_band():
    analyzer = ControlTheoryAnalyzer()
    time = np.arange(5) * 0.25
    target = np.ones(5)
    assert analyzer._compute_settling_time(target, target, time) == 0.0
    output = np.array([0.0, 1.0, 1.1, 1.01, 1.0])
    assert analyzer._compute_settling_time(output, target, time) == 0.75
    output[-1] = np.nan
    assert analyzer._compute_settling_time(output, target, time) is None


def test_lqr_solves_scalar_riccati_equation_and_stabilizes_unstable_plant():
    matrices = {"A": np.array([[1.0]]), "B": np.eye(1), "C": np.eye(1)}
    result = ControlTheoryAnalyzer().analyze_system_stability(matrices)
    # 2P - P² + 10 = 0. Only the positive solution gives a stable pole.
    assert not result["is_stable"]
    assert result["lqr_gain"][0][0] == pytest.approx(1 + np.sqrt(11))
    assert result["closed_loop_eigenvalues"] == pytest.approx([-np.sqrt(11)])
    assert result["is_cl_stable"]


def test_lqr_handles_independent_input_channels():
    matrices = {"A": np.diag([0.0, 1.0]), "B": np.eye(2), "C": np.eye(2)}
    result = ControlTheoryAnalyzer().analyze_system_stability(matrices)
    assert result["controllability_rank"] == 2
    np.testing.assert_allclose(
        result["lqr_gain"], np.diag([np.sqrt(10), 1 + np.sqrt(11)]), atol=1e-10
    )
    assert result["is_cl_stable"]


def test_unstabilizable_plant_has_no_lqr_solution():
    matrices = {"A": np.eye(1), "B": np.zeros((1, 1)), "C": np.eye(1)}
    result = ControlTheoryAnalyzer().analyze_system_stability(matrices)
    assert result["lqr_gain"] is None
    assert result["closed_loop_eigenvalues"] is None
    assert not result["is_cl_stable"]


@pytest.mark.parametrize(("level", "critical"), [(0.95, 2.7764451), (0.99, 4.6040949)])
def test_small_sample_interval_uses_two_sided_student_quantile(level, critical):
    # Sample variance is 2.5, standard error is sqrt(0.5), df = 4.
    interval = StatisticalAnalyzer()._compute_confidence_interval([1, 2, 3, 4, 5], level)
    margin = critical * np.sqrt(0.5)
    assert interval["confidence_level"] == level
    assert interval["margin"] == pytest.approx(margin)
    assert interval["lower"] == pytest.approx(3 - margin)
    assert interval["upper"] == pytest.approx(3 + margin)


@pytest.mark.parametrize(("data", "level"), [([1], 0.95), ([1, 2], 0), ([1, 2], 1)])
def test_undefined_student_intervals_are_rejected(data, level):
    with pytest.raises(ValueError):
        StatisticalAnalyzer()._compute_confidence_interval(data, level)


def test_rotation_has_zero_exponent_and_contraction_recovers_decay_rate():
    time = np.linspace(0, 10 * np.pi, 1001)
    circle = np.column_stack((np.cos(2 * time), np.sin(2 * time)))
    detector = ChaosDetector()
    periodic = detector.detect_chaos(circle, time)
    assert periodic["lyapunov_exponent"] == pytest.approx(0, abs=1e-8)
    assert not periodic["chaos_detected"]

    spiral = np.exp(-0.2 * time[:, None]) * circle
    contracting = detector.detect_chaos(spiral, time)
    assert contracting["lyapunov_exponent"] == pytest.approx(-0.2, abs=1e-8)
    assert not contracting["chaos_detected"]


def test_fixed_point_and_chaotic_logistic_map():
    detector = ChaosDetector()
    fixed = detector.detect_chaos(np.ones((100, 2)), np.arange(100))
    assert fixed["lyapunov_exponent"] == 0.0
    assert not fixed["chaos_detected"]

    # The r = 4 logistic map has largest exponent log(2) for typical orbits.
    orbit = np.empty(2000)
    x = 0.184
    for i in range(len(orbit)):
        x = 4 * x * (1 - x)
        orbit[i] = x
    result = detector.detect_chaos(orbit, np.arange(len(orbit)))
    assert result["chaos_detected"]
    assert result["lyapunov_exponent"] == pytest.approx(np.log(2), abs=0.12)


def test_exponent_requires_positive_sample_spacing():
    with pytest.raises(ValueError, match="dt"):
        DynamicalSystemsAnalyzer().lyapunov_exponent(np.arange(20), dt=0)


@pytest.mark.parametrize(
    "times",
    [
        None,
        [],
        [0],
        np.arange(11),
        np.arange(12).reshape(12, 1),
        np.arange(12)[::-1],
        [*range(11), 10],
        [*range(11), 12],
        [*range(11), np.nan],
        [*range(11), np.inf],
        np.array([*range(11), 12]) * 1e-12,
    ],
)
def test_chaos_detector_requires_matching_finite_increasing_uniform_time(times):
    with pytest.raises(ValueError, match="time"):
        ChaosDetector().detect_chaos(np.ones((12, 2)), times)


def test_short_trajectories_do_not_bypass_time_validation():
    with pytest.raises(ValueError, match="time"):
        ChaosDetector().detect_chaos(np.ones((3, 2)), [1.0, 2.0, 4.0])


def test_undamped_oscillator_energy_is_nearly_conserved():
    result = NonlinearOscillatorAnalyzer().analyze_nonlinear_oscillator(
        {"t_span": (0, 2), "dt": 0.0001, "gamma": 0}, [(1.0, 0.0)]
    )
    energy = result["trajectories"][0]["energy"]
    assert energy[0] == pytest.approx(0.75)
    # Allow first-order Euler drift over the two-second integration.
    np.testing.assert_allclose(energy, 0.75, atol=5e-4, rtol=0)
