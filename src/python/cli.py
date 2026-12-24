import click
from pathlib import Path
import json

from src.python.visualization import (
    MathematicalVisualizer,
    StatisticalAnalyzer,
    DynamicalSystemsVisualizer,
    create_visualization_gallery,
    console as viz_console,
)
from src.python.utils.safe_math import compile_function

# Re-export for tests
console = viz_console


@click.group(help='LeanNiche Mathematical Visualization')
def cli():
    """LeanNiche CLI"""
    pass


@cli.command(name='plot-function')
@click.option('--function', required=True)
@click.option('--domain', default='-5,5')
@click.option('--title', default='Function Plot')
def plot_function(function, domain, title):
    # Use real visualizer
    try:
        viz = MathematicalVisualizer()
        parts = domain.split(',')
        domain_tuple = (float(parts[0]), float(parts[1])) if len(parts) == 2 else (-5.0, 5.0)
        # build callable from expression
        f = compile_function(function)
        viz.plot_function(f, domain_tuple, title)
        print('✅ Function plot created')
    except Exception as e:
        print(f"❌ Error creating function plot: {e}")
        raise click.ClickException(f"Error creating function plot: {e}") from e


@cli.command(name='analyze-data')
@click.option('--data', default=None)
@click.option('--output', type=click.Path(dir_okay=False, path_type=Path), help='Write the statistical report to this file.')
def analyze_data(data, output):
    # Use real analyzer
    if not data:
        print('Please provide data file with --data option')
        raise SystemExit(1)

    try:
        with open(data, 'r') as f:
            d = json.load(f)
        analyzer = StatisticalAnalyzer()
        if output is not None:
            analyzer.create_analysis_report(d, save_path=str(output.resolve()))
            click.echo(f"Report written to {output}")
        else:
            analysis = analyzer.analyze_dataset(d)
            click.echo('📊 Statistical Analysis Results:')
            for key, value in analysis.items():
                click.echo(f"{key}: {value}")
    except Exception as e:
        print(f"❌ Error analyzing data: {e}")
        raise


@cli.command()
def gallery():
    create_visualization_gallery()
    print('🎨 Visualization gallery created')


@cli.command()
def info():
    print('🔍 LeanNiche System Information:')


def main():
    cli()


if __name__ == '__main__':
    main()


