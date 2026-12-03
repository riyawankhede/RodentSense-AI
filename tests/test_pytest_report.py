"""Regression tests for Pytest JSON report loading, validation, and gating."""

from __future__ import annotations

import json
from pathlib import Path

from services.cicd_status import load_local_pytest_report
from utils.quality_gates import (
    GateResult,
    QualityGateReport,
    check_pytest_report_gate,
    evaluate_deployment_gate,
)


def _write_report(tmp_path: Path, payload: object, name: str = "report.json") -> Path:
    path = tmp_path / name
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _valid_nested_report(
    *,
    passed: int = 83,
    failed: int = 0,
    skipped: int = 0,
    error: int = 0,
    total: int = 83,
    collected: int = 83,
    exitcode: int = 0,
    collectors: list | None = None,
    tests: list | None = None,
) -> dict:
    summary: dict[str, int] = {
        "passed": passed,
        "total": total,
        "collected": collected,
    }
    if failed:
        summary["failed"] = failed
    if skipped:
        summary["skipped"] = skipped
    if error:
        summary["error"] = error

    body: dict = {
        "created": 1796326691.5,
        "duration": 2.4,
        "exitcode": exitcode,
        "summary": summary,
    }
    if collectors is not None:
        body["collectors"] = collectors
    if tests is not None:
        body["tests"] = tests
    return body


def test_valid_nested_complete_report_succeeds(tmp_path: Path) -> None:
    report_path = _write_report(
        tmp_path,
        _valid_nested_report(
            passed=84,
            total=84,
            collected=84,
            tests=[
                {"nodeid": "tests/test_validation.py::test_ok", "outcome": "passed"},
                {
                    "nodeid": "tests/test_sas_integration.py::test_live_sas_mas_auth_schema_and_controlled_scoring",
                    "outcome": "passed",
                },
            ],
        ),
    )
    loaded = load_local_pytest_report(report_path)
    assert loaded is not None
    assert loaded["passed"] == 84
    assert loaded["failed"] == 0
    assert loaded["skipped"] == 0
    assert loaded["errors"] == 0
    assert loaded["total"] == 84
    assert loaded["collected"] == 84
    assert loaded["exitcode"] == 0
    assert loaded["counts_consistent"] is True
    assert loaded["success"] is True
    assert loaded["execution_scope"] == "local_full_with_live_sas"
    assert loaded["live_integration_passed"] == 1


def test_missing_report_returns_none_and_blocks_gate(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    assert load_local_pytest_report(missing_path) is None
    gate = check_pytest_report_gate(missing_path)
    assert not gate.passed
    assert gate.status == "FAILED"


def test_invalid_json_returns_none_and_blocks_gate(tmp_path: Path) -> None:
    bad_path = _write_report(tmp_path, "{broken-json")
    assert load_local_pytest_report(bad_path) is None
    assert not check_pytest_report_gate(bad_path).passed


def test_empty_summary_returns_none_and_blocks_gate(tmp_path: Path) -> None:
    empty_path = _write_report(tmp_path, {"exitcode": 0, "summary": {}})
    assert load_local_pytest_report(empty_path) is None
    assert not check_pytest_report_gate(empty_path).passed


def test_failed_tests_mark_report_unsuccessful_and_block_deployment(tmp_path: Path) -> None:
    report_path = _write_report(
        tmp_path,
        _valid_nested_report(passed=82, failed=1, total=83, collected=83, exitcode=1),
    )
    loaded = load_local_pytest_report(report_path)
    assert loaded is not None
    assert loaded["failed"] == 1
    assert loaded["success"] is False
    assert loaded["offline_unit_success"] is False

    gate = check_pytest_report_gate(report_path)
    assert not gate.passed
    dep = evaluate_deployment_gate(
        QualityGateReport(gates=[gate]),
        unit_tests_passed=loaded["success"],
        authorized_target_configured=True,
    )
    assert not dep.passed


def test_nonzero_exitcode_fails_even_if_counts_pass(tmp_path: Path) -> None:
    report_path = _write_report(
        tmp_path,
        _valid_nested_report(passed=83, total=83, collected=83, exitcode=2),
    )
    loaded = load_local_pytest_report(report_path)
    assert loaded is not None
    assert loaded["success"] is False
    assert loaded["offline_unit_success"] is False
    assert not check_pytest_report_gate(report_path).passed


def test_collection_errors_fail_report_gate(tmp_path: Path) -> None:
    report_path = _write_report(
        tmp_path,
        _valid_nested_report(
            passed=80,
            error=0,
            total=80,
            collected=80,
            exitcode=0,
            collectors=[{"nodeid": "tests/test_broken.py", "outcome": "failed"}],
        ),
    )
    loaded = load_local_pytest_report(report_path)
    assert loaded is not None
    assert loaded["collection_errors"] == 1
    assert loaded["success"] is False
    assert loaded["offline_unit_success"] is False


def test_skipped_integration_test_distinguished_from_live_full_pass(tmp_path: Path) -> None:
    report_path = _write_report(
        tmp_path,
        _valid_nested_report(
            passed=82,
            skipped=1,
            total=83,
            collected=83,
            exitcode=0,
            tests=[
                {"nodeid": "tests/test_validation.py::test_ok", "outcome": "passed"},
                {
                    "nodeid": "tests/test_sas_integration.py::test_live_sas_mas_auth_schema_and_controlled_scoring",
                    "outcome": "skipped",
                },
            ],
        ),
    )
    loaded = load_local_pytest_report(report_path)
    assert loaded is not None
    # Strict full report requires zero skipped tests (cannot claim live SAS passed!)
    assert loaded["success"] is False
    assert loaded["live_integration_passed"] == 0
    assert loaded["live_integration_skipped"] == 1
    assert loaded["execution_scope"] == "offline_unit_only"
    # Offline CI mode recognizes that only live integration was skipped
    assert loaded["offline_unit_success"] is True
    assert not check_pytest_report_gate(report_path, allow_offline_ci=False).passed
    assert check_pytest_report_gate(report_path, allow_offline_ci=True).passed


def test_inconsistent_test_counts_blocked(tmp_path: Path) -> None:
    # passed (50) != total (83) with no failed/skipped/errors
    inconsistent_1 = _write_report(
        tmp_path,
        _valid_nested_report(passed=50, total=83, collected=83, exitcode=0),
        name="inconsistent1.json",
    )
    r1 = load_local_pytest_report(inconsistent_1)
    assert r1 is not None
    assert r1["counts_consistent"] is False
    assert r1["success"] is False
    assert not check_pytest_report_gate(inconsistent_1).passed

    # total (80) != collected (83)
    inconsistent_2 = _write_report(
        tmp_path,
        _valid_nested_report(passed=80, total=80, collected=83, exitcode=0),
        name="inconsistent2.json",
    )
    r2 = load_local_pytest_report(inconsistent_2)
    assert r2 is not None
    assert r2["counts_consistent"] is False
    assert r2["success"] is False

    # Boolean count rejected as invalid payload
    bool_report = _write_report(
        tmp_path,
        {"exitcode": 0, "summary": {"passed": True, "total": 1, "collected": 1}},
        name="bool_counts.json",
    )
    assert load_local_pytest_report(bool_report) is None
    assert not check_pytest_report_gate(bool_report).passed


def test_complete_report_passes_quality_gate(tmp_path: Path) -> None:
    report_path = _write_report(
        tmp_path,
        _valid_nested_report(passed=95, total=95, collected=95, exitcode=0),
    )
    gate = check_pytest_report_gate(report_path, allow_offline_ci=False)
    assert gate.passed
    assert gate.status == "PASSED"
    # Still cannot deploy without an authorized target
    dep = evaluate_deployment_gate(
        QualityGateReport(gates=[GateResult("Structure", True, "PASSED", "ok"), gate]),
        unit_tests_passed=True,
        authorized_target_configured=False,
    )
    assert not dep.passed
    assert dep.status == "SKIPPED"


def test_offline_ci_deselected_integration_report_passes_ci_gate_only(
    tmp_path: Path,
) -> None:
    report_path = _write_report(
        tmp_path,
        {
            "created": 1796326691.5,
            "duration": 1.9,
            "exitcode": 0,
            "summary": {
                "passed": 98,
                "deselected": 1,
                "total": 98,
                "collected": 99,
            },
            "tests": [
                {"nodeid": "tests/test_validation.py::test_valid", "outcome": "passed"}
            ],
        },
        name="ci_deselected.json",
    )
    loaded = load_local_pytest_report(report_path)
    assert loaded is not None
    assert loaded["counts_consistent"] is True
    assert loaded["deselected"] == 1
    assert loaded["execution_scope"] == "offline_unit_only"
    assert loaded["success"] is False  # Not a full live integration pass
    assert loaded["offline_unit_success"] is True
    assert not check_pytest_report_gate(report_path, allow_offline_ci=False).passed
    assert check_pytest_report_gate(report_path, allow_offline_ci=True).passed
