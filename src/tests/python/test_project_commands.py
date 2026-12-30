"""Check effective test discovery and the commands expanded by Make."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_pytest_config_covers_both_suites(request):
    assert set(request.config.getini("testpaths")) == {"src/tests", "tests"}
    assert "-x" in request.config.getini("addopts")


@pytest.mark.skipif(not shutil.which("make"), reason="Make is required for dry runs")
def test_build_profile_and_notebook_dry_run():
    root = Path(__file__).resolve().parents[3]
    commands = subprocess.check_output(
        ["make", "-n", "prod", "profile", "notebook"], cwd=root, text=True
    ).splitlines()
    assert "lake build" in commands
    assert "time lake build" in commands
    assert not any(
        "clean" in line or "--release" in line or "--profile" in line
        for line in commands
    )
    assert any("cProfile" in line and "-m src.python.cli" in line for line in commands)
    launch = next(line for line in commands if "jupyter notebook notebooks/" in line)
    assert commands.index("mkdir -p notebooks") < commands.index(launch)

    for target in ("docker-build", "docker-run"):
        unsupported = subprocess.run(
            ["make", "-n", target], cwd=root, capture_output=True, text=True
        )
        assert unsupported.returncode != 0, unsupported.stdout
