"""Automated MLOps quality gates for RodentSense AI.

Can be imported by tests/UI or executed directly via:
    python -m utils.quality_gates [--ci]
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import (
    ASTORE_PATH,
    BASE_DIR,
    EXPECTED_ASTORE_SHA256,
    EXPECTED_ASTORE_SIZE,
    OPERATIONAL_THRESHOLD,
    VALIDATION_BENCHMARK_MODELS,
)

REQUIRED_PROJECT_PATHS = [
    "app.py",
    "config.py",
    "requirements.txt",
    "services/sas_api.py",
    "services/model_registry.py",
    "services/monitoring.py",
    "utils/preprocessing.py",
    "utils/validation.py",
    "utils/quality_gates.py",
    "views/overview.py",
    "views/prediction.py",
    "views/performance.py",
    "views/registry.py",
    "views/monitoring.py",
    "views/cicd.py",
    ".streamlit/config.toml",
    ".github/workflows/python-ci.yml",
]

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("JWT / Bearer token", re.compile(r"Bearer\s+eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+")),
    ("Raw JWT token", re.compile(r"\beyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}\b")),
    ("Private key header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("GitHub personal access token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    (
        "Hardcoded SAS access token",
        re.compile(r"SAS_ACCESS_TOKEN\s*=\s*['\"][A-Za-z0-9._\-]{16,}['\"]"),
    ),
    (
        "Hardcoded password assignment",
        re.compile(r"(?i)\b(?:sas_password|api_secret|refresh_token)\s*=\s*['\"][^'\"]{8,}['\"]"),
    ),
]

_SCAN_EXTENSIONS = {".py", ".yml", ".yaml", ".toml", ".json", ".md", ".txt", ".ini"}
_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "mlruns",
    "mlartifacts",
    ".pytest_cache",
    "htmlcov",
    "Leave it at the default setting",
    "Leave it at the default setting.",
}


@dataclass
class GateResult:
    """Outcome of an individual quality gate check."""

    name: str
    passed: bool
    status: str  # "PASSED", "FAILED", "SKIPPED"
    details: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityGateReport:
    """Aggregated outcome across all MLOps quality gates."""

    gates: list[GateResult]

    @property
    def all_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "gates": [
                {
                    "name": g.name,
                    "passed": g.passed,
                    "status": g.status,
                    "details": g.details,
                    "metadata": g.metadata,
                }
                for g in self.gates
            ],
        }


def check_project_structure(base_dir: Path = BASE_DIR) -> GateResult:
    """Verify all required project modules and configuration files exist."""
    missing = [rel for rel in REQUIRED_PROJECT_PATHS if not (base_dir / rel).is_file()]
    if missing:
        return GateResult(
            name="Project Structure Validation",
            passed=False,
            status="FAILED",
            details=f"Missing required files: {', '.join(missing)}",
            metadata={"missing": missing},
        )
    return GateResult(
        name="Project Structure Validation",
        passed=True,
        status="PASSED",
        details=f"All {len(REQUIRED_PROJECT_PATHS)} required application files verified.",
        metadata={"checked_count": len(REQUIRED_PROJECT_PATHS)},
    )


def verify_astore_artifact(
    astore_path: Path = ASTORE_PATH,
    expected_size: int = EXPECTED_ASTORE_SIZE,
    expected_sha256: str = EXPECTED_ASTORE_SHA256,
    allow_missing: bool = False,
) -> GateResult:
    """Verify SAS ASTORE binary artifact byte size and SHA-256 checksum."""
    if not astore_path.is_file():
        if allow_missing:
            return GateResult(
                name="Model Artifact SHA-256 Integrity",
                passed=True,
                status="SKIPPED",
                details=(
                    "ASTORE binary not present in CI workspace (confidential model "
                    "artifacts are intentionally excluded from Git)."
                ),
                metadata={"present": False, "expected_sha256": expected_sha256},
            )
        return GateResult(
            name="Model Artifact SHA-256 Integrity",
            passed=False,
            status="FAILED",
            details=f"SAS ASTORE artifact not found at {astore_path}.",
            metadata={"present": False},
        )

    raw_bytes = astore_path.read_bytes()
    actual_size = len(raw_bytes)
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    size_ok = actual_size == expected_size
    hash_ok = actual_sha256.lower() == expected_sha256.lower()

    if size_ok and hash_ok:
        return GateResult(
            name="Model Artifact SHA-256 Integrity",
            passed=True,
            status="PASSED",
            details=(
                f"Verified {astore_path.name}: {actual_size:,} bytes, "
                f"SHA-256 matches champion signature."
            ),
            metadata={
                "present": True,
                "actual_size": actual_size,
                "expected_size": expected_size,
                "actual_sha256": actual_sha256,
                "expected_sha256": expected_sha256,
            },
        )

    return GateResult(
        name="Model Artifact SHA-256 Integrity",
        passed=False,
        status="FAILED",
        details=(
            f"Integrity mismatch for {astore_path.name}: "
            f"size={actual_size} (expected {expected_size}), "
            f"sha256={actual_sha256[:16]}... (expected {expected_sha256[:16]}...)."
        ),
        metadata={
            "present": True,
            "actual_size": actual_size,
            "expected_size": expected_size,
            "actual_sha256": actual_sha256,
            "expected_sha256": expected_sha256,
        },
    )


def check_credential_leakage(base_dir: Path = BASE_DIR) -> GateResult:
    """Scan repository source files for accidentally committed secrets."""
    findings: list[str] = []

    for path in base_dir.rglob("*"):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in _SCAN_EXTENSIONS:
            continue
        if path.name == ".env":
            findings.append(f"{path.relative_to(base_dir)}: local .env file present")
            continue
        if path.name == "test_quality_gates.py":
            # Skip synthetic secret fixture test file
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel_path = str(path.relative_to(base_dir))
        for label, pattern in _SECRET_PATTERNS:
            if pattern.search(content):
                findings.append(f"{rel_path}: matched {label}")

    if findings:
        return GateResult(
            name="Credential & Secret Leakage Scan",
            passed=False,
            status="FAILED",
            details=f"Potential secret(s) detected: {'; '.join(findings)}",
            metadata={"findings": findings},
        )

    return GateResult(
        name="Credential & Secret Leakage Scan",
        passed=True,
        status="PASSED",
        details="No hardcoded tokens, private keys, or credentials detected in source files.",
        metadata={"findings": []},
    )


def check_champion_metric_gate(
    min_auc: float = 0.75, min_ks: float = 0.40
) -> GateResult:
    """Verify champion model benchmark metrics meet minimum operational thresholds."""
    champ = next(
        (m for m in VALIDATION_BENCHMARK_MODELS if m["status"] == "Champion"),
        None,
    )
    if champ is None:
        return GateResult(
            name="Champion Performance Threshold Gate",
            passed=False,
            status="FAILED",
            details="Champion model configuration missing.",
        )

    auc = float(champ["validation_auc"])
    ks = float(champ["validation_ks"])
    threshold_ok = abs(OPERATIONAL_THRESHOLD - 0.39) < 1e-9

    if auc >= min_auc and ks >= min_ks and threshold_ok:
        return GateResult(
            name="Champion Performance Threshold Gate",
            passed=True,
            status="PASSED",
            details=(
                f"Champion ({champ['model']}) passes thresholds: "
                f"Validation AUC={auc:.4f} (>={min_auc:.2f}), "
                f"KS={ks:.4f} (>={min_ks:.2f}), Operational Threshold={OPERATIONAL_THRESHOLD:.2f}."
            ),
            metadata={"auc": auc, "ks": ks, "threshold": OPERATIONAL_THRESHOLD},
        )

    return GateResult(
        name="Champion Performance Threshold Gate",
        passed=False,
        status="FAILED",
        details=(
            f"Champion metric gate failed: AUC={auc:.4f}, KS={ks:.4f}, "
            f"threshold={OPERATIONAL_THRESHOLD:.2f}."
        ),
        metadata={"auc": auc, "ks": ks, "threshold": OPERATIONAL_THRESHOLD},
    )


def check_pytest_report_gate(
    report_path: Path,
    allow_offline_ci: bool = False,
) -> GateResult:
    """Validate an automated Pytest JSON report as a quality gate."""
    from services.cicd_status import load_local_pytest_report

    report = load_local_pytest_report(report_path=report_path)
    if report is None:
        return GateResult(
            name="Automated Test Report Gate",
            passed=False,
            status="FAILED",
            details=(
                f"Missing, unreadable, or malformed Pytest JSON report at {report_path}."
            ),
            metadata={"report_present": report_path.is_file()},
        )

    is_ok = (
        bool(report.get("offline_unit_success"))
        if allow_offline_ci
        else bool(report.get("success"))
    )
    if is_ok:
        return GateResult(
            name="Automated Test Report Gate",
            passed=True,
            status="PASSED",
            details=(
                f"Verified Pytest report ({report['execution_scope_label']}): "
                f"{report['passed']}/{report['total']} passed, "
                f"{report['failed']} failed, {report['skipped']} skipped, "
                f"exitcode={report['exitcode']}."
            ),
            metadata=report,
        )

    return GateResult(
        name="Automated Test Report Gate",
        passed=False,
        status="FAILED",
        details=(
            f"Pytest report failed gate: passed={report['passed']}, "
            f"failed={report['failed']}, errors={report['errors']}, "
            f"skipped={report['skipped']}, exitcode={report['exitcode']}, "
            f"consistent={report['counts_consistent']}."
        ),
        metadata=report,
    )


def evaluate_deployment_gate(
    gate_report: QualityGateReport,
    unit_tests_passed: bool,
    authorized_target_configured: bool = False,
) -> GateResult:
    """Prevent deployment unless all gates pass, tests pass, and target is authorized."""
    if not unit_tests_passed:
        return GateResult(
            name="Deployment Readiness Gate",
            passed=False,
            status="FAILED",
            details="Deployment blocked: automated unit tests have not passed.",
        )
    if not gate_report.all_passed:
        failed = [g.name for g in gate_report.gates if not g.passed]
        return GateResult(
            name="Deployment Readiness Gate",
            passed=False,
            status="FAILED",
            details=f"Deployment blocked: failed quality gate(s): {', '.join(failed)}.",
        )
    if not authorized_target_configured:
        return GateResult(
            name="Deployment Readiness Gate",
            passed=False,
            status="SKIPPED",
            details=(
                "CI quality gates passed, but automated remote deployment is pending: "
                "no authorized remote Streamlit/SAS/MLflow deployment target is configured."
            ),
        )
    return GateResult(
        name="Deployment Readiness Gate",
        passed=True,
        status="PASSED",
        details="All quality gates and unit tests passed for an authorized deployment target.",
    )


def run_all_quality_gates(
    base_dir: Path = BASE_DIR,
    allow_missing_artifact: bool = False,
    pytest_report_path: Path | None = None,
) -> QualityGateReport:
    """Execute all repository and artifact quality gates."""
    gates = [
        check_project_structure(base_dir=base_dir),
        verify_astore_artifact(
            astore_path=base_dir / "sas_model" / "RodentSense_GB_V1.astore",
            allow_missing=allow_missing_artifact,
        ),
        check_credential_leakage(base_dir=base_dir),
        check_champion_metric_gate(),
    ]
    if pytest_report_path is not None:
        gates.append(
            check_pytest_report_gate(
                report_path=pytest_report_path,
                allow_offline_ci=allow_missing_artifact,
            )
        )
    return QualityGateReport(gates=gates)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RodentSense AI MLOps quality gates.")
    parser.add_argument(
        "--ci",
        action="store_true",
        help="CI mode: allow confidential .astore binary to be absent from Git checkout.",
    )
    parser.add_argument(
        "--pytest-report",
        type=Path,
        default=None,
        help="Optional path to a Pytest JSON report to enforce as a quality gate.",
    )
    args = parser.parse_args(argv)

    report = run_all_quality_gates(
        allow_missing_artifact=args.ci,
        pytest_report_path=args.pytest_report,
    )
    for gate in report.gates:
        print(f"[{gate.status}] {gate.name}: {gate.details}")

    if not report.all_passed:
        print("\nQUALITY GATES FAILED — deployment blocked.")
        return 1

    print("\nALL REQUIRED QUALITY GATES PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
