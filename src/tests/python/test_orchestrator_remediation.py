"""Regression tests for orchestration verification gating (issue 36)."""

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.python.core.orchestrator_base import (
    LeanNicheOrchestratorBase,
    LeanVerificationError,
)


class DummyOrchestrator(LeanNicheOrchestratorBase):
    def run_domain_specific_analysis(self):
        return {}

    def create_domain_visualizations(self, analysis_results):
        return None


def _require_lean():
    if not shutil.which('lean'):
        pytest.skip("Real Lean not found in PATH; skipping integration test")


def test_generated_lean_source_has_no_admitted_or_suggestion_tactics(tmp_path):
    orchestrator = DummyOrchestrator("TestDomain", str(tmp_path))
    code = orchestrator._generate_comprehensive_lean_code(
        ["Statistics", "DynamicalSystems", "ControlTheory"]
    )

    assert "sorry" not in code
    assert "apply?" not in code
    assert "exact?" not in code


def test_generated_lean_source_compiles_with_real_lean(tmp_path):
    _require_lean()
    orchestrator = DummyOrchestrator("TestDomain", str(tmp_path))

    lean_file = orchestrator.setup_comprehensive_lean_environment(
        ["Statistics", "DynamicalSystems", "ControlTheory"]
    )

    assert Path(lean_file).exists()
    verification = orchestrator.proof_outcomes.get('verification_status', {})
    assert verification.get('compilation_successful') is True
    assert verification.get('has_admissions') is False


def test_setup_raises_when_compilation_fails(tmp_path):
    orchestrator = DummyOrchestrator("TestDomain", str(tmp_path))
    orchestrator.lean_runner.run_lean_code = MagicMock(
        return_value={
            'success': False,
            'error': 'compile error',
            'result': {
                'verification_status': {
                    'compilation_successful': False,
                    'has_admissions': False,
                }
            },
        }
    )

    with pytest.raises(LeanVerificationError):
        orchestrator.setup_comprehensive_lean_environment([])


def test_setup_raises_when_admissions_are_detected(tmp_path):
    orchestrator = DummyOrchestrator("TestDomain", str(tmp_path))
    orchestrator.lean_runner.run_lean_code = MagicMock(
        return_value={
            'success': True,
            'result': {
                'verification_status': {
                    'compilation_successful': True,
                    'has_admissions': True,
                }
            },
        }
    )

    with pytest.raises(LeanVerificationError):
        orchestrator.setup_comprehensive_lean_environment([])


def test_legacy_orchestrator_module_exposes_canonical_class():
    from src.python.orchestrator_base import LeanNicheOrchestratorBase as Legacy
    from src.python.core.orchestrator_base import LeanNicheOrchestratorBase as Canonical

    assert Legacy is Canonical
