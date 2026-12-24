"""Regression tests for MultiDomainAnalyzer cross-domain validation."""

from src.python.integration.integration_analysis import MultiDomainAnalyzer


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
