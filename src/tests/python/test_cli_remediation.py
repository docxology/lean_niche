"""Regression tests for CLI expression safety and failure exit status."""

import json
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from src.python.analysis import comprehensive_analysis
from src.python.cli import plot_function as packaged_plot_function
from src.python.utils.cli import cli as utils_cli
from src.python.utils.safe_math import UnsafeExpressionError

UNSAFE_EXPRESSION = "().__class__.__base__.__subclasses__()"


def test_packaged_plot_rejects_unsafe_expression():
    runner = CliRunner()
    with patch('src.python.cli.MathematicalVisualizer') as mock_viz:
        result = runner.invoke(
            packaged_plot_function,
            ['--function', UNSAFE_EXPRESSION, '--domain', '-1,1'],
        )
    assert result.exit_code != 0
    mock_viz.return_value.plot_function.assert_not_called()


def test_packaged_plot_supports_vectorised_function():
    result = CliRunner().invoke(
        packaged_plot_function,
        ['--function', 'sin(x)', '--domain', '0,3'],
    )
    assert result.exit_code == 0, result.output
    assert 'Function plot created' in result.output


def test_utils_plot_success_returns_zero():
    runner = CliRunner()
    with patch('src.python.utils.cli.MathematicalVisualizer') as mock_viz:
        result = runner.invoke(
            utils_cli,
            ['plot-function', '--function', 'lambda x: x**2'],
        )
    assert result.exit_code == 0, result.output
    mock_viz.return_value.plot_function.assert_called_once()


def test_utils_plot_rejects_unsafe_expression():
    runner = CliRunner()
    with patch('src.python.utils.cli.MathematicalVisualizer') as mock_viz:
        result = runner.invoke(
            utils_cli,
            ['plot-function', '--function', UNSAFE_EXPRESSION],
        )
    assert result.exit_code != 0
    assert 'Error plotting function' in result.output
    mock_viz.return_value.plot_function.assert_not_called()


def test_utils_plot_missing_domain_pair_fails():
    runner = CliRunner()
    with patch('src.python.utils.cli.MathematicalVisualizer'):
        result = runner.invoke(
            utils_cli,
            ['plot-function', '--function', 'x', '--domain', '5'],
        )
    assert result.exit_code != 0


def test_utils_analyze_data_missing_input_fails():
    runner = CliRunner()
    result = runner.invoke(utils_cli, ['analyze-data'])
    assert result.exit_code != 0
    assert 'Please provide data file' in result.output


def test_utils_analyze_data_success(tmp_path):
    data_file = tmp_path / 'data.json'
    data_file.write_text(json.dumps([1.0, 2.0, 3.0, 4.0]))
    output_file = tmp_path / 'report.txt'
    result = CliRunner().invoke(
        utils_cli,
        ['analyze-data', '--data', str(data_file), '--output', str(output_file)],
    )
    assert result.exit_code == 0, result.output
    assert output_file.exists()


def test_utils_analyze_data_relative_output_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_file = tmp_path / 'data.json'
    data_file.write_text(json.dumps([1.0, 2.0, 3.0, 4.0]))
    result = CliRunner().invoke(
        utils_cli,
        ['analyze-data', '--data', str(data_file), '--output', 'reports/relative.txt'],
    )
    assert result.exit_code == 0, result.output
    report = tmp_path / 'reports' / 'relative.txt'
    assert report.exists()
    assert str(report.resolve()) in result.output


def test_utils_plot_function_respects_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        utils_cli,
        [
            '--output-dir', 'custom_out',
            'plot-function',
            '--function', 'sin(x)',
            '--domain', '0,3',
            '--output', 'sine.png',
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / 'custom_out' / 'sine.png').exists()
    assert 'custom_out/sine.png' in result.output


def test_utils_visualize_network_respects_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    matrix_file = tmp_path / 'matrix.json'
    matrix_file.write_text(json.dumps([[0, 1], [1, 0]]))
    result = CliRunner().invoke(
        utils_cli,
        [
            '--output-dir', 'network_out',
            'visualize-network',
            '--matrix-file', str(matrix_file),
            '--output', 'graph.png',
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / 'network_out' / 'graph.png').exists()


def test_utils_gallery_respects_output_dir():
    with patch('src.python.utils.cli.create_visualization_gallery') as mock_gallery:
        result = CliRunner().invoke(utils_cli, ['--output-dir', 'gallery_out', 'gallery'])
    assert result.exit_code == 0, result.output
    mock_gallery.assert_called_once()
    assert mock_gallery.call_args.kwargs['output_dir'].name == 'gallery_out'


def test_utils_analyze_data_invalid_file_fails(tmp_path):
    data_file = tmp_path / 'broken.json'
    data_file.write_text('{not json')
    result = CliRunner().invoke(
        utils_cli, ['analyze-data', '--data', str(data_file)]
    )
    assert result.exit_code != 0
    assert 'Error analyzing data' in result.output


def test_utils_visualize_network_missing_input_fails():
    result = CliRunner().invoke(utils_cli, ['visualize-network'])
    assert result.exit_code != 0
    assert 'Please provide matrix file' in result.output


def test_utils_gallery_failure_returns_nonzero():
    with patch(
        'src.python.utils.cli.create_visualization_gallery',
        side_effect=RuntimeError('gallery exploded'),
    ):
        result = CliRunner().invoke(utils_cli, ['gallery'])
    assert result.exit_code != 0
    assert 'Error creating gallery' in result.output


def test_utils_gallery_success_returns_zero():
    with patch('src.python.utils.cli.create_visualization_gallery'):
        result = CliRunner().invoke(utils_cli, ['gallery'])
    assert result.exit_code == 0


def test_utils_export_examples_success(tmp_path):
    output_file = tmp_path / 'examples.json'
    result = CliRunner().invoke(
        utils_cli, ['export-examples', '--format', 'json', '--output', str(output_file)]
    )
    assert result.exit_code == 0, result.output
    assert output_file.exists()


def test_utils_export_examples_failure_returns_nonzero(tmp_path):
    missing_directory = tmp_path / 'missing' / 'examples.json'
    result = CliRunner().invoke(
        utils_cli,
        ['export-examples', '--format', 'json', '--output', str(missing_directory)],
    )
    assert result.exit_code != 0
    assert 'Error exporting examples' in result.output


def test_comprehensive_analysis_rejects_unsafe_expression(monkeypatch):
    monkeypatch.setattr(
        'sys.argv', ['comprehensive_analysis', '--function', UNSAFE_EXPRESSION]
    )
    with pytest.raises(UnsafeExpressionError):
        comprehensive_analysis.main()


def test_comprehensive_analysis_accepts_supported_expression(monkeypatch, tmp_path):
    fake_analyzer = MagicMock()
    fake_analyzer.output_dir = tmp_path
    with patch.object(
        comprehensive_analysis,
        'ComprehensiveMathematicalAnalyzer',
        return_value=fake_analyzer,
    ):
        monkeypatch.setattr(
            'sys.argv',
            [
                'comprehensive_analysis',
                '--function',
                'lambda x: x**2',
                '--output',
                str(tmp_path),
            ],
        )
        assert comprehensive_analysis.main() == 0
    fake_analyzer.comprehensive_function_analysis.assert_called_once()
