"""Regression tests for scripts/verify_lean_proofs.py."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts" / "verify_lean_proofs.py"

pytestmark = pytest.mark.skipif(
    shutil.which("lean") is None or shutil.which("lake") is None,
    reason="Lean toolchain and Lake are required for proof verification tests",
)


def _load_module():
    spec = importlib.util.spec_from_file_location("verify_lean_proofs", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def verifier():
    return _load_module()


def test_admitted_proof_is_not_reported_as_verified(verifier, tmp_path):
    lean_file = tmp_path / "admitted.lean"
    lean_file.write_text("theorem admitted : 1 = 1 := by sorry\n")

    result = verifier.run_lean_verification(str(lean_file))

    assert result["success"] is False
    assert result["has_admissions"] is True
    assert result["verification_status"]["has_admissions"] is True
    assert result["verification_status"]["verification_complete"] is False
    assert result["theorems_proven"] == []


def test_checked_proof_still_succeeds(verifier, tmp_path):
    lean_file = tmp_path / "checked.lean"
    lean_file.write_text("theorem checked : 1 = 1 := by rfl\n")

    result = verifier.run_lean_verification(str(lean_file))

    assert result["success"] is True
    assert result["has_admissions"] is False
    assert [theorem["name"] for theorem in result["theorems_proven"]] == ["checked"]


def test_project_import_resolves_through_lake_environment(verifier, tmp_path):
    lean_file = tmp_path / "uses_library.lean"
    lean_file.write_text(
        "import LeanNiche.Basic\n"
        "\n"
        "theorem uses_basic (m n : Nat) : m + n = n + m :=\n"
        "  LeanNiche.Basic.add_comm m n\n"
    )

    result = verifier.run_lean_verification(str(lean_file))

    assert result["success"] is True, result.get("stderr") or result.get("error")
    assert result["has_admissions"] is False
    assert [theorem["name"] for theorem in result["theorems_proven"]] == ["uses_basic"]


@pytest.mark.parametrize(
    ("proof", "exit_code", "compiled", "admitted"),
    [
        ("rfl", 0, True, False),
        ("by sorry", 1, True, True),
        ("by exact False", 1, False, False),
    ],
)
def test_cli_exit_matches_written_receipt(tmp_path, proof, exit_code, compiled, admitted):
    source = tmp_path / "witness.lean"
    source.write_text(f"theorem witness : (1 : Nat) = 1 := {proof}\n")
    process = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(source), "case"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == exit_code, process.stdout + process.stderr
    (report,) = tmp_path.glob("case_theorems_*.json")
    result = json.loads(report.read_text())
    assert result["success"] is (exit_code == 0)
    assert result["verification_status"]["compilation_successful"] is compiled
    assert result["has_admissions"] is admitted
    assert [t["name"] for t in result["theorems_proven"]] == (
        ["witness"] if exit_code == 0 else []
    )
