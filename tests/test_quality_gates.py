"""Unit and failure-scenario tests for MLOps quality gates and governance rules."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from config import BASE_DIR, EXPECTED_ASTORE_SHA256, SAS_MAS_MODULE_ID
from services.model_registry import ModelRegistryService
from services.sas_api import SASAuthError, SASModelClient, SASResponseError
from utils.preprocessing import InputValidationError, preprocess_inspection_input
from utils.quality_gates import (
    GateResult,
    QualityGateReport,
    check_champion_metric_gate,
    check_credential_leakage,
    check_project_structure,
    check_pytest_report_gate,
    evaluate_deployment_gate,
    verify_astore_artifact,
)
from utils.validation import RawInspectionInput


def test_project_structure_gate_passes_on_workspace() -> None:
    result = check_project_structure(BASE_DIR)
    assert result.passed, result.details


def test_champion_metric_gate_passes() -> None:
    result = check_champion_metric_gate()
    assert result.passed
    assert result.metadata["threshold"] == 0.39


def test_credential_leakage_scan_passes_on_clean_dir(tmp_path: Path) -> None:
    (tmp_path / "clean.py").write_text(
        "TOKEN = os.getenv('SAS_ACCESS_TOKEN')\n", encoding="utf-8"
    )
    res = check_credential_leakage(tmp_path)
    assert res.passed


def test_credential_leakage_scan_blocks_hardcoded_secret(tmp_path: Path) -> None:
    fake_header = "-----BEGIN " + "PRIVATE KEY-----"
    (tmp_path / "leaked.py").write_text(f'KEY = "{fake_header}"\n', encoding="utf-8")
    res = check_credential_leakage(tmp_path)
    assert not res.passed
    assert res.status == "FAILED"


def test_deployment_gate_blocks_when_tests_or_gates_fail() -> None:
    passing_report = QualityGateReport(
        gates=[GateResult("Structure", True, "PASSED", "ok")]
    )
    failing_report = QualityGateReport(
        gates=[GateResult("Integrity", False, "FAILED", "bad hash")]
    )

    assert not evaluate_deployment_gate(
        passing_report, unit_tests_passed=False, authorized_target_configured=True
    ).passed

    assert not evaluate_deployment_gate(
        failing_report, unit_tests_passed=True, authorized_target_configured=True
    ).passed

    pending = evaluate_deployment_gate(
        passing_report, unit_tests_passed=True, authorized_target_configured=False
    )
    assert not pending.passed
    assert pending.status == "SKIPPED"

    ready = evaluate_deployment_gate(
        passing_report, unit_tests_passed=True, authorized_target_configured=True
    )
    assert ready.passed
    assert ready.status == "PASSED"


def test_failure_scenarios_block_prediction_and_deployment(
    monkeypatch, tmp_path: Path
) -> None:
    """Task 10: Verify end-to-end failure blockers across inputs, API, artifacts, and governance."""
    # 1. Invalid inputs block preprocessing/prediction before any API call
    invalid_raw = RawInspectionInput(
        borough="Brooklyn",
        zip_code="11201",
        latitude=0.0,
        longitude=0.0,
        inspection_date=date(2016, 3, 15),
        property_prev_count=2,
        property_prev_rat_cases=5,
        previous_result=1,
        days_since_last_inspection=-10.0,
    )
    with pytest.raises(InputValidationError):
        preprocess_inspection_input(invalid_raw, zip_mapping={"11201": 0.0086})

    # 2. Invalid model response blocks successful prediction display
    mock_session = MagicMock(spec=requests.Session)
    bad_resp = MagicMock(spec=requests.Response)
    bad_resp.status_code = 200
    bad_resp.json.return_value = {
        "outputs": [
            {"name": "p_rodent_risk1", "value": 1.8},
            {"name": "p_rodent_risk0", "value": -0.8},
        ]
    }
    mock_session.post.return_value = bad_resp
    client = SASModelClient(access_token="unit-test-token", session=mock_session)
    with pytest.raises(SASResponseError):
        client.predict(
            {
                "borough_brooklyn": 1.0,
                "borough_manhattan": 0.0,
                "days_since_last_inspection": 30.0,
                "latitude_norm": 0.5,
                "longitude_norm": 0.5,
                "month_cos": 0.5,
                "previous_result": 0.0,
                "property_hist_risk": 0.0,
                "property_prev_count": 5.0,
                "property_prev_rat_cases": 0.0,
                "year_norm": 1.0,
                "zip_freq_enc": 0.0086,
            }
        )

    # 3. Missing credentials produce clear SASAuthError
    monkeypatch.delenv("SAS_ACCESS_TOKEN", raising=False)
    unauth_client = SASModelClient(access_token=None, session=mock_session)
    with pytest.raises(SASAuthError):
        unauth_client.predict(
            {
                "borough_brooklyn": 1.0,
                "borough_manhattan": 0.0,
                "days_since_last_inspection": 30.0,
                "latitude_norm": 0.5,
                "longitude_norm": 0.5,
                "month_cos": 0.5,
                "previous_result": 0.0,
                "property_hist_risk": 0.0,
                "property_prev_count": 5.0,
                "property_prev_rat_cases": 0.0,
                "year_norm": 1.0,
                "zip_freq_enc": 0.0086,
            }
        )

    # 4. Failed artifact integrity blocks deployment
    corrupted = tmp_path / "RodentSense_GB_V1.astore"
    corrupted.write_bytes(b"corrupted-model-bytes")
    art_gate = verify_astore_artifact(astore_path=corrupted, allow_missing=False)
    assert not art_gate.passed
    assert not evaluate_deployment_gate(
        QualityGateReport(gates=[art_gate]),
        unit_tests_passed=True,
        authorized_target_configured=True,
    ).passed

    # 5. Missing/invalid test report blocks deployment
    rep_gate = check_pytest_report_gate(tmp_path / "missing_report.json")
    assert not rep_gate.passed
    assert not evaluate_deployment_gate(
        QualityGateReport(gates=[rep_gate]),
        unit_tests_passed=False,
        authorized_target_configured=True,
    ).passed

    # 6. Registry alias change to v2 does NOT falsely change deployed SAS MAS scoring identity
    mock_mlflow = MagicMock()
    mock_mlflow.get_registered_model.return_value = SimpleNamespace(
        name="RodentSense_GradientBoosting", aliases={"champion": "2"}, tags={}
    )
    mv2 = SimpleNamespace(
        version="2",
        run_id="demo-run-v2",
        status="READY",
        creation_timestamp=1733220000000,
        last_updated_timestamp=1733220000000,
        source="mlflow-artifacts:/1/demo-run-v2/artifacts/sas_model",
        description="Governance demo v2",
        tags={"sas_version": "1.1", "sha256": EXPECTED_ASTORE_SHA256},
    )
    mock_mlflow.search_model_versions.return_value = [mv2]
    mock_mlflow.get_model_version_by_alias.return_value = mv2
    mock_mlflow.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(experiment_id="1", run_id="demo-run-v2"),
        data=SimpleNamespace(metrics={"validation_auc": 0.7817}, params={}, tags={}),
    )
    mock_mlflow.get_experiment.return_value = SimpleNamespace(
        experiment_id="1", name="RodentSense_AI"
    )

    snap = ModelRegistryService(astore_path=corrupted, client=mock_mlflow).get_registry_snapshot()
    assert snap.champion_version is not None
    assert snap.champion_version.version == "2"

    # Independently check SAS MAS module metadata — identity stays rodentsense_ai_gb_v1 (MAS 2.0)
    mas_get_resp = MagicMock(spec=requests.Response)
    mas_get_resp.status_code = 200
    mas_get_resp.json.return_value = {
        "id": SAS_MAS_MODULE_ID,
        "name": "RodentSense_AI_GB_V1",
        "version": 2,
        "revision": 0,
        "stepIds": ["score"],
        "properties": [{"name": "sourceURI", "value": "/modelRepository/models/07abc018"}],
    }
    mock_session.get.return_value = mas_get_resp
    mas_meta = SASModelClient(access_token="unit-test-token", session=mock_session).get_module_metadata()
    assert mas_meta.module_id == SAS_MAS_MODULE_ID
    assert mas_meta.mas_version == 2
    assert mas_meta.mas_revision == 0
