"""Compiler receipts are the only source of categorized proof outcomes."""

import hashlib
import importlib
import json
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not shutil.which("lean"), reason="Real Lean is required for proof artifacts"
)


def _assert_receipts(proofs_dir):
    summaries = list(proofs_dir.glob("*_complete_summary_*.json"))
    assert summaries
    verified_names = set()
    categorized = set()
    for path in summaries:
        summary = json.loads(path.read_text())
        saved = summary["saved_files"]
        receipt = summary["complete_results"]
        outcomes = receipt["result"]
        status = outcomes["verification_status"]
        assert json.loads(Path(saved["verification"]).read_text())["verification_status"] == status
        for category, key in (
            ("theorems", "theorems_proven"),
            ("definitions", "definitions_created"),
        ):
            artifact = Path(saved[category])
            categorized.add(artifact)
            entries = json.loads(artifact.read_text())[key]
            assert entries == outcomes[key]
            if entries:
                assert receipt["success"] is True
                assert status["compilation_successful"] is True
                assert status["has_admissions"] is False
                assert status["kernel_policy_successful"] is True
        for theorem in outcomes["theorems_proven"]:
            assert theorem["method"] == "kernel_axiom_report"
            assert theorem["name"] in status["kernel_axiom_reports"]
            assert set(theorem["axioms"]) <= {"propext", "Classical.choice", "Quot.sound"}
            verified_names.add(theorem["name"])

    assert categorized == set(proofs_dir.glob("*_theorems_*.json")) | set(
        proofs_dir.glob("*_definitions_*.json")
    )
    return verified_names


@pytest.mark.parametrize(
    ("module", "orchestrator"),
    [
        ("control_theory", "ControlTheoryOrchestrator"),
        ("dynamical_systems", "DynamicalSystemsOrchestrator"),
        ("integration_showcase", "IntegrationShowcaseOrchestrator"),
        ("statistical_analysis", "StatisticalAnalysisOrchestrator"),
    ],
)
def test_example_artifacts_match_their_own_compiler_receipts(tmp_path, module, orchestrator):
    example = importlib.import_module(f"examples.{module}_example")
    orch = getattr(example, orchestrator)(output_dir=str(tmp_path))
    unrelated = orch.proofs_dir / "unsubmitted.lean"
    unrelated.write_text("def unchecked : Nat := 7\ntheorem admitted : False := by sorry\n")
    broken = orch.proofs_dir / "broken.lean"
    broken.write_text("theorem invalid : False := by trivial\n")

    result = orch.run_comprehensive_orchestration()

    names = _assert_receipts(orch.proofs_dir)
    assert any(name.endswith(".comprehensive_fibonacci_zero") for name in names)
    inventory = json.loads(result["source_inventory"].read_text())
    for source in (unrelated, broken):
        assert {
            "path": source.name,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "verification_status": "unverified_source",
        } in inventory["artifacts"]


def test_control_example_keeps_separate_submissions_separate(tmp_path):
    from examples.control_theory_example import ControlTheoryOrchestrator

    orch = ControlTheoryOrchestrator(output_dir=str(tmp_path))
    orch.setup_control_theory_environment()
    names = _assert_receipts(orch.proofs_dir)
    assert "ControlTheoryArtifacts.num_pid_controllers_eq" in names
    (main,) = orch.proofs_dir.glob("control_theory_theorems_*.json")
    assert all(
        "num_pid_controllers_eq" not in theorem["name"]
        for theorem in json.loads(main.read_text())["theorems_proven"]
    )
