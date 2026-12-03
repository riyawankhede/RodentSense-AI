"""Unit tests for dynamic MLflow model registry service and ASTORE integrity."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from config import EXPECTED_ASTORE_SHA256, EXPECTED_ASTORE_SIZE
from services.model_registry import ModelRegistryService
from utils.quality_gates import verify_astore_artifact


def _make_mock_mlflow_client(champion_version: str = "1") -> MagicMock:
    client = MagicMock()
    reg_model = SimpleNamespace(
        name="RodentSense_GradientBoosting",
        aliases={"champion": champion_version},
        tags={"project": "RodentSense AI"},
    )
    mv1 = SimpleNamespace(
        version="1",
        run_id="952e4ffc72174fff820b5d2e62052f8d",
        status="READY",
        creation_timestamp=1733140000000,
        last_updated_timestamp=1733140000000,
        source="mlflow-artifacts:/1/952e4ffc72174fff820b5d2e62052f8d/artifacts/sas_model",
        description="Champion v1",
        tags={"sas_version": "1.1", "sha256": EXPECTED_ASTORE_SHA256},
    )
    mv2 = SimpleNamespace(
        version="2",
        run_id="second-run-id-0002",
        status="READY",
        creation_timestamp=1733220000000,
        last_updated_timestamp=1733220000000,
        source="mlflow-artifacts:/1/second-run-id-0002/artifacts/sas_model",
        description="Promoted v2",
        tags={"sas_version": "1.2", "sha256": EXPECTED_ASTORE_SHA256},
    )
    versions = [mv1] if champion_version == "1" else [mv1, mv2]
    champ_mv = mv1 if champion_version == "1" else mv2

    run_obj = SimpleNamespace(
        info=SimpleNamespace(experiment_id="1", run_id=champ_mv.run_id),
        data=SimpleNamespace(
            metrics={"validation_auc": 0.7817, "validation_ks": 0.4356},
            params={"algorithm": "Gradient Boosting"},
            tags={"model_status": "Champion"},
        ),
    )
    exp_obj = SimpleNamespace(experiment_id="1", name="RodentSense_AI")

    client.get_registered_model.return_value = reg_model
    client.search_model_versions.return_value = versions
    client.get_model_version_by_alias.return_value = champ_mv
    client.get_run.return_value = run_obj
    client.get_experiment.return_value = exp_obj
    return client


def test_dynamic_champion_alias_updates_without_hardcoding(tmp_path: Path) -> None:
    fake_astore = tmp_path / "RodentSense_GB_V1.astore"
    fake_astore.write_bytes(b"x" * 10)

    svc_v1 = ModelRegistryService(
        astore_path=fake_astore, client=_make_mock_mlflow_client("1")
    )
    snap_v1 = svc_v1.get_registry_snapshot()
    assert snap_v1.mlflow_reachable
    assert snap_v1.champion_version is not None
    assert snap_v1.champion_version.version == "1"
    assert snap_v1.champion_version.tags["sas_version"] == "1.1"

    # Simulate champion alias dynamically promoted to version 2
    svc_v2 = ModelRegistryService(
        astore_path=fake_astore, client=_make_mock_mlflow_client("2")
    )
    snap_v2 = svc_v2.get_registry_snapshot()
    assert snap_v2.champion_version is not None
    assert snap_v2.champion_version.version == "2"
    assert snap_v2.champion_version.tags["sas_version"] == "1.2"


def test_mlflow_offline_handled_gracefully(monkeypatch, tmp_path: Path) -> None:
    svc = ModelRegistryService(
        tracking_uri="http://127.0.0.1:59999",
        astore_path=tmp_path / "missing.astore",
    )
    monkeypatch.setattr(svc, "is_mlflow_reachable", lambda timeout=2.0: False)

    snap = svc.get_registry_snapshot()
    assert not snap.mlflow_reachable
    assert snap.champion_version is None
    assert snap.error_message is not None


def test_astore_sha256_integrity_verification(tmp_path: Path) -> None:
    sample_bytes = b"synthetic-astore-binary-payload"
    sample_sha = hashlib.sha256(sample_bytes).hexdigest()
    artifact = tmp_path / "RodentSense_GB_V1.astore"
    artifact.write_bytes(sample_bytes)

    passed = verify_astore_artifact(
        astore_path=artifact,
        expected_size=len(sample_bytes),
        expected_sha256=sample_sha,
    )
    assert passed.passed
    assert passed.status == "PASSED"

    # Tampered SHA-256 fails
    tampered = verify_astore_artifact(
        astore_path=artifact,
        expected_size=len(sample_bytes),
        expected_sha256="0" * 64,
    )
    assert not tampered.passed
    assert tampered.status == "FAILED"

    # Wrong size fails
    wrong_size = verify_astore_artifact(
        astore_path=artifact,
        expected_size=len(sample_bytes) + 1,
        expected_sha256=sample_sha,
    )
    assert not wrong_size.passed

    # Missing file fails in strict mode, skips in CI mode
    missing = tmp_path / "does_not_exist.astore"
    assert not verify_astore_artifact(
        astore_path=missing,
        expected_size=EXPECTED_ASTORE_SIZE,
        expected_sha256=EXPECTED_ASTORE_SHA256,
        allow_missing=False,
    ).passed
    ci_skip = verify_astore_artifact(
        astore_path=missing,
        expected_size=EXPECTED_ASTORE_SIZE,
        expected_sha256=EXPECTED_ASTORE_SHA256,
        allow_missing=True,
    )
    assert ci_skip.passed
    assert ci_skip.status == "SKIPPED"
