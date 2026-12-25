"""Import-boundary regression tests for consolidated Python modules."""

import importlib.util
import inspect
from pathlib import Path

from src.python import lean_runner as compatibility_runner
from src.python.core import lean_runner as canonical_runner
from src.python import visualization as visualization_package

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_top_level_lean_runner_reexports_canonical_implementation():
    assert compatibility_runner.LeanRunner is canonical_runner.LeanRunner
    assert inspect.getsourcefile(compatibility_runner.LeanRunner) == inspect.getsourcefile(
        canonical_runner.LeanRunner
    )


def test_visualization_import_resolves_to_the_package():
    assert getattr(visualization_package, "__path__", None) is not None
    assert hasattr(visualization_package, "MathematicalVisualizer")


def test_visualization_is_not_shadowed_by_a_module_file():
    spec = importlib.util.find_spec("src.python.visualization")
    assert spec is not None
    assert spec.submodule_search_locations is not None
    assert not (REPO_ROOT / "src" / "python" / "visualization.py").exists()


def test_nested_src_duplicate_is_removed():
    assert not (REPO_ROOT / "src" / "src").exists()
