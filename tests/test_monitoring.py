"""Unit tests for privacy-preserving live production monitoring and historical monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from services.monitoring import (
    ALLOWED_LIVE_LOG_FIELDS,
    load_live_monitoring_summary,
    load_monitoring_state,
    record_live_prediction_event,
)


def test_live_monitoring_unavailable_when_no_log_exists(tmp_path: Path) -> None:
    summary = load_live_monitoring_summary(log_path=tmp_path / "missing.jsonl")
    assert summary.available is False
    assert summary.total_requests == 0
    assert summary.drift_computable is False
    assert "insufficient" in summary.drift_status_message.lower()
    assert "ground-truth" in summary.ground_truth_message.lower()


def test_live_prediction_logging_enforces_privacy_and_aggregates(tmp_path: Path) -> None:
    log_path = tmp_path / "live_prediction_log.jsonl"

    e1 = record_live_prediction_event(
        request_success=True,
        latency_ms=142.345,
        risk_score=0.33041657,
        operational_classification="Low Risk",
        sas_default_classification="0",
        sas_warning=None,
        log_path=log_path,
    )
    e2 = record_live_prediction_event(
        request_success=True,
        latency_ms=188.91,
        risk_score=0.52842397,
        operational_classification="High Risk",
        sas_default_classification="1",
        sas_warning="W1",
        log_path=log_path,
    )
    e3 = record_live_prediction_event(
        request_success=False,
        latency_ms=95.0,
        error_type="SASAuthError",
        log_path=log_path,
    )

    # Confirm strict privacy allowlist (no tokens, coordinates, ZIPs, or property IDs)
    for entry in (e1, e2, e3):
        assert set(entry.keys()).issubset(ALLOWED_LIVE_LOG_FIELDS)
        for forbidden in ("access_token", "zip_code", "latitude", "longitude", "property_id"):
            assert forbidden not in entry

    raw_text = log_path.read_text(encoding="utf-8")
    assert "Bearer" not in raw_text

    summary = load_live_monitoring_summary(log_path=log_path, min_drift_obs=30)
    assert summary.available is True
    assert summary.total_requests == 3
    assert summary.successful_predictions == 2
    assert summary.failed_requests == 1
    assert summary.success_rate_pct == pytest.approx(66.67, abs=0.01)
    assert summary.high_risk_count == 1
    assert summary.low_risk_count == 1
    assert summary.high_risk_pct == pytest.approx(50.0)
    assert summary.warning_count == 1
    assert summary.mean_risk_score == pytest.approx((0.330417 + 0.528424) / 2, abs=1e-4)
    # Insufficient data for drift with only 2 observations (< 30)
    assert summary.drift_computable is False
    assert "2 of 30" in summary.drift_status_message


def test_drift_becomes_computable_only_at_minimum_threshold(tmp_path: Path) -> None:
    log_path = tmp_path / "live_30.jsonl"
    for idx in range(30):
        record_live_prediction_event(
            request_success=True,
            latency_ms=100.0 + idx,
            risk_score=0.25 + (idx % 5) * 0.1,
            operational_classification="High Risk" if (0.25 + (idx % 5) * 0.1) >= 0.39 else "Low Risk",
            sas_default_classification="0",
            log_path=log_path,
        )

    summary = load_live_monitoring_summary(log_path=log_path, min_drift_obs=30)
    assert summary.available is True
    assert summary.successful_predictions == 30
    assert summary.drift_computable is True


def test_historical_and_live_monitoring_remain_separate(tmp_path: Path) -> None:
    missing_hist = tmp_path / "no_hist.json"
    live_log = tmp_path / "live.jsonl"
    live_log.write_text(
        json.dumps(
            {
                "timestamp_utc": "2026-12-04 00:00:00 UTC",
                "deployed_model_id": "rodentsense_ai_gb_v1",
                "deployed_model_name": "RodentSense_AI_GB_V1",
                "deployed_sas_version": "1.1",
                "deployed_mas_version": "2.0",
                "risk_score": 0.41,
                "operational_threshold": 0.39,
                "operational_classification": "High Risk",
                "sas_default_classification": "0",
                "request_success": True,
                "latency_ms": 120.0,
                "warning_present": False,
                "sas_warning": None,
                "error_type": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    state = load_monitoring_state(snapshot_path=missing_hist, live_log_path=live_log)
    assert state.historical_available is False
    assert state.live_available is True
    assert state.live_summary.total_requests == 1
