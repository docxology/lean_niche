#!/usr/bin/env python3
"""
Integration Analysis Module for LeanNiche

This module provides comprehensive multi-domain analysis integrating:
- Statistical analysis of system data
- Dynamical systems modeling and analysis
- Control theory for system optimization
- Cross-domain validation and synthesis
"""

import numpy as np
import matplotlib.pyplot as plt
import math
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
from dataclasses import dataclass


def _finite_float(value: Any) -> Optional[float]:
    """Return ``value`` as a finite float, or ``None`` when unavailable."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _finite_samples(name: str, values: Union[List, np.ndarray]) -> np.ndarray:
    """Require actual observations before calculating a statistic."""
    samples = np.asarray(values, dtype=float)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"{name} must be a nonempty sequence of finite samples")
    return samples


def _off_diagonal_correlations(matrix: Any) -> List[float]:
    """Extract finite off-diagonal entries from a square correlation matrix."""
    if not isinstance(matrix, (list, tuple)) or not matrix:
        return []
    values: List[float] = []
    for row_index, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)):
            continue
        for column_index, entry in enumerate(row):
            if row_index == column_index:
                continue
            number = _finite_float(entry)
            if number is not None:
                values.append(number)
    return values


@dataclass
class VehicleState:
    """State representation for autonomous vehicle."""
    position: Tuple[float, float]  # (x, y) position
    velocity: Tuple[float, float]  # (vx, vy) velocity
    heading: float                 # Orientation angle
    sensor_data: Optional[List[float]] = None


@dataclass
class SimulationResult:
    """Container for simulation results."""
    final_state: VehicleState
    state_history: List[VehicleState]
    control_history: List[Tuple[float, float]]
    reference_trajectory: List[Tuple[float, float]]


class VehicleSimulator:
    """Autonomous vehicle simulation tools."""

    def __init__(self):
        """Initialize vehicle simulator."""
        pass

    def generate_vehicle_simulation_data(self, sim_params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate realistic autonomous vehicle simulation data."""
        print("🚗 Generating autonomous vehicle simulation data...")

        # Simulation parameters
        simulation_time = sim_params.get('simulation_time', 30.0)
        dt = sim_params.get('dt', 0.1)
        if not (0 < dt < math.inf and 0 < simulation_time < math.inf):
            raise ValueError("dt and simulation_time must be finite and positive")

        # Vehicle parameters
        max_speed = sim_params.get('max_speed', 15.0)
        max_acceleration = sim_params.get('max_acceleration', 5.0)
        max_steering = sim_params.get('max_steering', 0.5)

        # Include both endpoints. A partial final interval ends at the requested duration.
        t = np.arange(int(simulation_time / dt) + 1, dtype=float) * dt
        if math.isclose(t[-1], simulation_time, rel_tol=1e-12):
            t[-1] = simulation_time
        else:
            t = np.append(t, simulation_time)

        # Generate reference trajectory (figure-8 pattern)
        x_ref = 10 * np.sin(t * 0.5)
        y_ref = 5 * np.sin(t)

        # Simulate vehicle dynamics with realistic noise
        np.random.seed(42)

        # Vehicle state initialization
        x_pos = [0.0]
        y_pos = [0.0]
        vx = [1.0]
        vy = [0.0]
        heading = [0.0]

        # Control inputs
        throttle = []
        steering = []

        # Sensor data with realistic noise
        speed_sensor = []
        position_gps = []

        print("  📈 Simulating vehicle dynamics...")
        for i, step in enumerate(np.diff(t), start=1):
            # Simple PID-style control to follow reference
            current_pos = np.array([x_pos[-1], y_pos[-1]])
            target_pos = np.array([x_ref[i], y_ref[i]])
            error = target_pos - current_pos

            # Throttle control (longitudinal)
            speed = np.sqrt(vx[-1]**2 + vy[-1]**2)
            target_speed = min(max_speed, np.linalg.norm(error) * 0.5)
            throttle_error = target_speed - speed
            throttle_cmd = np.clip(throttle_error * 0.5, -1, 1)
            throttle.append(throttle_cmd)

            # Steering control (lateral)
            heading_error = np.arctan2(error[1], error[0]) - heading[-1]
            heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi  # Normalize to [-pi, pi]
            steering_cmd = np.clip(heading_error * 0.8, -max_steering, max_steering)
            steering.append(steering_cmd)

            # Update vehicle dynamics (simplified bicycle model)
            acceleration = throttle_cmd * max_acceleration
            angular_velocity = steering_cmd

            # Velocity update
            new_vx = vx[-1] + acceleration * step * np.cos(heading[-1])
            new_vy = vy[-1] + acceleration * step * np.sin(heading[-1])

            # Position update
            new_x = x_pos[-1] + new_vx * step
            new_y = y_pos[-1] + new_vy * step

            # Heading update
            new_heading = heading[-1] + angular_velocity * step

            # Add realistic noise to sensors
            speed_noise = np.random.normal(0, 0.1)
            position_noise = np.random.normal(0, 0.5, 2)

            # Store data
            x_pos.append(new_x)
            y_pos.append(new_y)
            vx.append(new_vx)
            vy.append(new_vy)
            heading.append(new_heading)

            # Sensor readings with noise
            actual_speed = np.sqrt(new_vx**2 + new_vy**2)
            speed_sensor.append(actual_speed + speed_noise)
            position_gps.append([new_x + position_noise[0], new_y + position_noise[1]])

        # Create comprehensive dataset
        simulation_data = {
            'time': t.tolist(),
            'reference_trajectory': {
                'x': x_ref.tolist(),
                'y': y_ref.tolist()
            },
            'vehicle_state': {
                'x_position': x_pos,
                'y_position': y_pos,
                'x_velocity': vx,
                'y_velocity': vy,
                'heading': heading
            },
            'control_inputs': {
                'throttle': throttle,
                'steering': steering
            },
            'sensor_data': {
                'speed_sensor': speed_sensor,
                'position_gps': position_gps
            }
        }

        # Compute derived metrics
        simulation_data['derived_metrics'] = {
            'speed': [np.sqrt(vx[i]**2 + vy[i]**2) for i in range(len(vx))],
            'tracking_error': [np.sqrt((x_pos[i] - x_ref[i])**2 + (y_pos[i] - y_ref[i])**2)
                             for i in range(len(x_pos))],
            'control_effort': [np.sqrt(throttle[i]**2 + steering[i]**2) for i in range(len(throttle))]
        }

        print(f"✅ Vehicle simulation data generated: {len(t)} time points")
        return simulation_data


class IntegrationAnalyzer:
    """Multi-domain integration analysis tools."""

    def __init__(self):
        """Initialize integration analyzer."""
        pass

    @np.errstate(over="raise", invalid="raise")
    def perform_integrated_analysis(self, simulation_data: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize the observed run. None denotes a metric not evaluated.

        A single run provides no equilibrium search, parameter sweep, loop
        transfer function, fitted model, or design specifications.
        Nonfinite samples raise ValueError. Arithmetic overflow raises
        FloatingPointError before a nonfinite statistic can be reported.
        """
        print("🔬 Performing integrated multi-domain analysis...")

        # 1. Statistical Analysis of Vehicle Data
        print("  📊 Statistical analysis of vehicle performance...")
        metrics = simulation_data['derived_metrics']
        speed_data = _finite_samples("speed", metrics['speed'])
        control_effort = _finite_samples("control_effort", metrics['control_effort'])
        tracking_error = np.asarray(metrics['tracking_error'], dtype=float)
        time = np.asarray(simulation_data['time'], dtype=float)
        if speed_data.shape != time.shape:
            raise ValueError("Expected one speed sample per timestamp")
        settling_time = self._compute_settling_time(tracking_error, time)

        # State samples include the initial condition. Only correlations need
        # alignment with the shorter series of applied controls.
        correlations = self._compute_correlations([speed_data, tracking_error, control_effort])
        mean_error = float(np.mean(tracking_error))
        statistical_analysis = {
            'speed_analysis': self._compute_basic_stats(speed_data),
            'tracking_analysis': self._compute_basic_stats(tracking_error),
            'control_analysis': self._compute_basic_stats(control_effort),
            'correlation_analysis': correlations
        }

        dynamical_analysis = {
            'stability_analysis': {
                'system_type': None,
                'equilibria_found': None,
                'stability_type': None,
                'basin_of_attraction': None
            },
            'bifurcation_analysis': {
                'parameters_analyzed': [],
                'bifurcations_found': None,
                'chaos_detection': None,
                'operating_regime': None
            }
        }

        control_analysis = {
            'controller_performance': {
                'settling_time': settling_time,
                'steady_state_error': float(np.mean(tracking_error[-100:])),
                'overshoot': float(np.max(tracking_error) / mean_error - 1) if mean_error else None,
                'control_effort': float(np.mean(np.abs(control_effort)))
            },
            'stability_margins': {
                'gain_margin': None,
                'phase_margin': None,
                'robustness': None,
                'disturbance_rejection': None
            },
            'system_identification': {
                'model_type': None,
                'parameters_identified': [],
                'model_accuracy': None,
                'validation_error': None
            }
        }

        integration_analysis = {
            'statistical_control': {
                'correlation_speed_error': correlations[0][1],
                'correlation_control_error': correlations[2][1],
                'prediction_accuracy': None,
                'learning_performance': None
            },
            'dynamical_control': {
                'phase_portrait': None,
                'energy_analysis': None,
                'stability_region': None,
                'bifurcation_boundaries': None
            },
            'overall_system': {
                'integration_quality': None,
                'emergent_behavior': None,
                'safety_properties': None,
                'performance_metrics': None
            }
        }

        comprehensive_analysis = {
            'statistical_analysis': statistical_analysis,
            'dynamical_analysis': dynamical_analysis,
            'control_analysis': control_analysis,
            'integration_analysis': integration_analysis,
            'simulation_metadata': {
                'total_time': float(time[-1] - time[0]),
                'time_steps': len(time),
                'max_speed': float(np.max(speed_data)),
                'avg_tracking_error': mean_error,
                'rms_tracking_error': float(np.sqrt(np.mean(np.square(tracking_error)))),
                'total_control_effort': float(np.sum(np.abs(control_effort)))
            }
        }

        print("✅ Integrated analysis complete")
        return comprehensive_analysis

    def _compute_basic_stats(self, data: Union[List, np.ndarray]) -> Dict[str, Any]:
        """Compute basic statistical measures."""
        data = np.array(data)
        return {
            'mean': float(np.mean(data)),
            'std': float(np.std(data)),
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'median': float(np.median(data)),
            'q25': float(np.percentile(data, 25)),
            'q75': float(np.percentile(data, 75))
        }

    def _compute_correlations(
        self, data_list: List[Union[List, np.ndarray]]
    ) -> List[List[Optional[float]]]:
        """Pair each control with the resulting state. Constant data has no correlation."""
        count = min(len(data) for data in data_list)
        if count < 2:
            return [[None for _ in data_list] for _ in data_list]
        aligned = np.asarray([data[-count:] for data in data_list])
        # Centering repeated decimals can leave a nonzero rounding residual.
        # Test equality on the aligned samples before computing their means.
        constant = np.all(aligned == aligned[:, :1], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            correlations = np.atleast_2d(np.corrcoef(aligned))
        correlations[constant, :] = np.nan
        correlations[:, constant] = np.nan
        return [[_finite_float(value) for value in row] for row in correlations]

    def _compute_settling_time(
        self, error_data: Union[List, np.ndarray], time: Union[List, np.ndarray],
        threshold: float = 0.1
    ) -> Optional[float]:
        """First elapsed time after which error stays within the mean's relative band."""
        errors = _finite_samples("tracking_error", error_data)
        time = _finite_samples("time", time)
        if errors.shape != time.shape or np.any(np.diff(time) <= 0):
            raise ValueError("Expected one strictly increasing timestamp per tracking error")
        mean_error = np.mean(errors)
        outside = np.flatnonzero(np.abs(errors - mean_error) > threshold * abs(mean_error))
        first = outside[-1] + 1 if outside.size else 0
        if first == len(errors):
            return None
        return float(time[first] - time[0])


class MultiDomainAnalyzer:
    """Advanced multi-domain analysis tools."""

    def __init__(self):
        """Initialize multi-domain analyzer."""
        pass

    def cross_domain_validation(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Perform cross-domain validation of analysis results.

        Every metric is derived from the supplied analysis payload.  When the
        required fields are absent the helpers return an explicit
        ``insufficient_data`` result instead of a placeholder score.
        """
        validation_results = {
            'statistical_dynamical_consistency': self._validate_statistical_dynamical_consistency(analysis_results),
            'control_stability_validation': self._validate_control_stability(analysis_results),
            'integration_quality_metrics': self._compute_integration_quality_metrics(analysis_results)
        }
        all_available = all(section.get('available', False) for section in validation_results.values())
        validation_results['status'] = 'validated' if all_available else 'insufficient_data'
        return validation_results

    @staticmethod
    def _insufficient_result(**fields: Any) -> Dict[str, Any]:
        return {
            'status': 'insufficient_data',
            'available': False,
            **fields
        }

    def _validate_statistical_dynamical_consistency(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Validate consistency between statistical and dynamical analysis."""
        if not isinstance(results, dict):
            return self._insufficient_result(
                consistency_score=None,
                issues_found=['Analysis results are not a mapping'],
                recommendations=['Provide statistical_analysis and dynamical_analysis results']
            )

        statistical = results.get('statistical_analysis')
        dynamical = results.get('dynamical_analysis')
        if not isinstance(statistical, dict) or not isinstance(dynamical, dict):
            return self._insufficient_result(
                consistency_score=None,
                issues_found=['Missing statistical_analysis or dynamical_analysis results'],
                recommendations=['Run statistical and dynamical analyses before validation']
            )

        tracking = statistical.get('tracking_analysis') or {}
        speed = statistical.get('speed_analysis') or {}
        tracking_mean = _finite_float(tracking.get('mean'))
        speed_mean = _finite_float(speed.get('mean'))
        if tracking_mean is None or speed_mean is None or speed_mean <= 0:
            return self._insufficient_result(
                consistency_score=None,
                issues_found=['Missing finite tracking or speed statistics'],
                recommendations=['Provide tracking_analysis.mean and positive speed_analysis.mean']
            )

        tracking_ratio = abs(tracking_mean) / abs(speed_mean)
        score = max(0.0, min(1.0, 1.0 - tracking_ratio))
        issues_found: List[str] = []
        recommendations: List[str] = []

        if tracking_ratio > 0.25:
            issues_found.append(
                f"Mean tracking error is {tracking_ratio:.2f} of mean speed"
            )
            recommendations.append('Improve trajectory tracking to reduce steady-state error')

        bifurcation = dynamical.get('bifurcation_analysis') or {}
        if isinstance(bifurcation, dict) and bifurcation.get('chaos_detection'):
            score *= 0.8
            issues_found.append('Dynamical analysis detected a chaotic operating regime')
            recommendations.append('Narrow the operating range or strengthen feedback control')

        correlations = _off_diagonal_correlations(statistical.get('correlation_analysis'))
        if correlations:
            strongest = min(1.0, max(abs(value) for value in correlations))
            score *= 1.0 - 0.25 * strongest
            if strongest > 0.8:
                issues_found.append(
                    f"Strong cross-metric correlation detected ({strongest:.2f})"
                )
                recommendations.append('Check whether speed and tracking error share a common driver')

        if not recommendations:
            recommendations.append('Statistical and dynamical results are mutually consistent')

        return {
            'status': 'validated',
            'available': True,
            'consistency_score': round(max(0.0, min(1.0, score)), 4),
            'issues_found': issues_found,
            'recommendations': recommendations,
            'evidence': {
                'tracking_error_mean': tracking_mean,
                'speed_mean': speed_mean,
                'tracking_error_ratio': round(tracking_ratio, 4),
                'off_diagonal_correlation_count': len(correlations)
            }
        }

    def _validate_control_stability(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Validate control system stability properties."""
        if not isinstance(results, dict):
            return self._insufficient_result(
                stability_verified=None,
                margins_satisfied=None,
                robustness_assessment='Unavailable',
                performance_metrics='Unavailable'
            )

        control = results.get('control_analysis')
        if not isinstance(control, dict):
            return self._insufficient_result(
                stability_verified=None,
                margins_satisfied=None,
                robustness_assessment='Unavailable',
                performance_metrics='Unavailable'
            )

        performance = control.get('controller_performance')
        if not isinstance(performance, dict):
            return self._insufficient_result(
                stability_verified=None,
                margins_satisfied=None,
                robustness_assessment='Unavailable',
                performance_metrics='Unavailable'
            )

        steady_state_error = _finite_float(performance.get('steady_state_error'))
        overshoot = _finite_float(performance.get('overshoot'))
        control_effort = _finite_float(performance.get('control_effort'))
        margins = control.get('stability_margins')
        if (steady_state_error is None or overshoot is None
                or not isinstance(margins, dict)
                or margins.get('gain_margin') is None or margins.get('phase_margin') is None):
            return self._insufficient_result(
                stability_verified=None,
                margins_satisfied=None,
                robustness_assessment='Unavailable',
                performance_metrics='Unavailable'
            )

        simulation_metadata = results.get('simulation_metadata') or {}
        max_speed = _finite_float(simulation_metadata.get('max_speed')) if isinstance(simulation_metadata, dict) else None
        error_threshold = 0.1 * max_speed if max_speed and max_speed > 0 else 0.5

        stability_verified = (
            steady_state_error <= error_threshold
            and overshoot <= 1.0
            and (control_effort is None or control_effort >= 0)
        )

        margins_satisfied = not any(
            'unstable' in str(value).lower() or 'negative' in str(value).lower()
            for value in margins.values()
        )

        if stability_verified and margins_satisfied:
            robustness = 'High'
        elif stability_verified or margins_satisfied:
            robustness = 'Moderate'
        else:
            robustness = 'Low'

        return {
            'status': 'validated',
            'available': True,
            'stability_verified': stability_verified,
            'margins_satisfied': margins_satisfied,
            'robustness_assessment': robustness,
            'performance_metrics': 'Within specifications' if stability_verified else 'Outside specifications',
            'evidence': {
                'steady_state_error': steady_state_error,
                'error_threshold': round(error_threshold, 4),
                'overshoot': overshoot,
                'control_effort': control_effort,
                'stability_margin_fields': len(margins) if isinstance(margins, dict) else 0
            }
        }

    def _compute_integration_quality_metrics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Compute metrics assessing integration quality."""
        required_domains = (
            'statistical_analysis',
            'dynamical_analysis',
            'control_analysis',
            'integration_analysis',
        )
        if not isinstance(results, dict):
            results = {}

        present_domains = [
            name for name in required_domains if isinstance(results.get(name), dict)
        ]
        if len(present_domains) < 2:
            return self._insufficient_result(
                coupling_strength=None,
                information_flow=None,
                domain_interaction=None,
                overall_integration_score=None
            )

        correlation_values: List[float] = []
        statistical = results.get('statistical_analysis')
        if isinstance(statistical, dict):
            correlation_values.extend(
                _off_diagonal_correlations(statistical.get('correlation_analysis'))
            )

        integration = results.get('integration_analysis')
        if isinstance(integration, dict):
            statistical_control = integration.get('statistical_control')
            if isinstance(statistical_control, dict):
                for key, value in statistical_control.items():
                    if key.startswith('correlation'):
                        number = _finite_float(value)
                        if number is not None:
                            correlation_values.append(number)

        if correlation_values:
            coupling_strength = round(
                sum(abs(value) for value in correlation_values) / len(correlation_values),
                4,
            )
            information_flow = round(
                sum(1 for value in correlation_values if abs(value) > 0.1)
                / len(correlation_values),
                4,
            )
        else:
            coupling_strength = 0.0
            information_flow = 0.0

        domain_interaction = round(len(present_domains) / len(required_domains), 4)
        overall = round(
            0.5 * domain_interaction + 0.3 * information_flow + 0.2 * coupling_strength,
            4,
        )

        return {
            'status': 'validated',
            'available': True,
            'coupling_strength': coupling_strength,
            'information_flow': information_flow,
            'domain_interaction': domain_interaction,
            'overall_integration_score': overall,
            'evidence': {
                'present_domains': present_domains,
                'correlation_samples': len(correlation_values)
            }
        }

    def generate_integration_report(self, analysis_results: Dict[str, Any],
                                  simulation_data: Dict[str, Any]) -> str:
        """Generate comprehensive integration report."""
        # This would generate a detailed markdown report
        # For now, return a summary
        return "Integration analysis report generated successfully"
