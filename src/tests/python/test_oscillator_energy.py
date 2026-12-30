"""Energy accounting for the simulated nonlinear oscillator."""

import numpy as np
import pytest

from src.python.dynamical import NonlinearOscillatorAnalyzer


def test_oscillator_energy_uses_the_negative_integral_of_the_force():
    analyzer = NonlinearOscillatorAnalyzer()
    params = {"alpha": -2.0, "beta": 0.5, "t_span": (0, 0.01)}
    result = analyzer.analyze_nonlinear_oscillator(params, [(2.0, 3.0)])
    # K = 4.5, V = 4 - 2. Both terms of the potential matter.
    assert result["trajectories"][0]["energy"][0] == pytest.approx(6.5)


def test_undamped_oscillator_nearly_conserves_energy():
    analyzer = NonlinearOscillatorAnalyzer()
    params = {"gamma": 0.0, "dt": 0.0001, "t_span": (0.0, 1.0)}
    result = analyzer.analyze_nonlinear_oscillator(params, [(1.0, 0.0)])
    energy = result["trajectories"][0]["energy"]
    # Allow for the first-order error of the existing Euler integrator.
    np.testing.assert_allclose(energy, 0.75, atol=0.001, rtol=0)
