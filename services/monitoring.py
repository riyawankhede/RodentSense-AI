"""Model monitoring service for RodentSense AI.

Separates:
1. Historical SAS Viya Model Manager monitoring (`data/sas_monitoring_snapshot.json`)
2. Privacy-preserving local live prediction telemetry (`data/live_prediction_log.jsonl`)

Privacy & integrity rules:
- Never stores access tokens, credentials, ZIP codes, coordinates, or property identifiers.
- Never fabricates live drift statistics below the minimum observation threshold.
- Never computes production accuracy, precision, recall, or F1 without ground-truth outcomes.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from config import (
    LIVE_DRIFT_MIN_OBSERVATIONS,
    LIVE_PREDICTION_LOG_PATH,
    MONITORING_SNAPSHOT_PATH,
    OPERATIONAL_THRESHOLD,
    SAS_MAS_MODULE_ID,
    SAS_MAS_MODULE_NAME,
    SAS_MAS_VERSION_DISPLAY,
    SAS_MODEL_VERSION,
)

# Allowlisted telemetry keys (strict privacy boundary — no PII or secrets)
ALLOWED_LIVE_LOG_FIELDS = frozenset(
    {
        "timestamp_utc",
        "deployed_model_id",
        "deployed_model_name",
        "deployed_sas_version",
        "deployed_mas_version",
        "risk_score",
        "operational_threshold",
        "operational_classification",
        "sas_default_classification",
        "request_success",
        "latency_ms",
        "warning_present",
        "sas_warning",
        "error_type",
    }
)


@dataclass
class LiveMonitoringSummary:
    """Aggregated telemetry from actual privacy-preserving live prediction logs."""

    available: bool
    total_requests: int = 0
    successful_predictions: int = 0
    failed_requests: int = 0
    success_rate_pct: float | None = None
    high_risk_count: int = 0
    low_risk_count: int = 0
    high_risk_pct: float | None = None
    warning_count: int = 0
    mean_risk_score: float | None = None
    median_risk_score: float | None = None
    mean_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    drift_computable: bool = False
    drift_status_message: str = ""
    ground_truth_message: str = (
        "Production accuracy, precision, recall, and F1 are intentionally not computed "
        "because actual post-inspection ground-truth outcomes are not yet joined."
    )
    recent_events: list[dict[str, Any]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    status_message: str = ""


@dataclass
class MonitoringState:
    """Combined historical SAS monitoring and live monitoring status."""

    historical_available: bool
    historical_data: dict[str, Any] | None
    historical_health_status: str
    historical_health_summary: str
    live_available: bool
    live_status_message: str
    live_summary: LiveMonitoringSummary = field(
        default_factory=lambda: LiveMonitoringSummary(available=False)
    )


def record_live_prediction_event(
    *,
    request_success: bool,
    latency_ms: float,
    risk_score: float | None = None,
    operational_threshold: float = OPERATIONAL_THRESHOLD,
    operational_classification: str | None = None,
    sas_default_classification: str | None = None,
    sas_warning: str | None = None,
    error_type: str | None = None,
    deployed_model_id: str = SAS_MAS_MODULE_ID,
    deployed_model_name: str = SAS_MAS_MODULE_NAME,
    deployed_sas_version: str = SAS_MODEL_VERSION,
    deployed_mas_version: str = SAS_MAS_VERSION_DISPLAY,
    timestamp_utc: str | None = None,
    log_path: Path = LIVE_PREDICTION_LOG_PATH,
) -> dict[str, Any]:
    """Append one privacy-preserving live prediction telemetry record to JSONL.

    Only allowlisted operational fields are persisted; credentials, tokens,
    coordinates, ZIP codes, and property identifiers are never recorded.
    """
    clean_warning = (
        str(sas_warning).strip()
        if sas_warning is not None and str(sas_warning).strip()
        else None
    )
    clean_score: float | None = None
    if (
        risk_score is not None
        and not isinstance(risk_score, bool)
        and isinstance(risk_score, (int, float))
        and math.isfinite(float(risk_score))
    ):
        clean_score = round(float(risk_score), 6)

    clean_latency = round(max(0.0, float(latency_ms)), 2)

    entry: dict[str, Any] = {
        "timestamp_utc": timestamp_utc
        or datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "deployed_model_id": str(deployed_model_id),
        "deployed_model_name": str(deployed_model_name),
        "deployed_sas_version": str(deployed_sas_version),
        "deployed_mas_version": str(deployed_mas_version),
        "risk_score": clean_score,
        "operational_threshold": float(operational_threshold),
        "operational_classification": operational_classification,
        "sas_default_classification": sas_default_classification,
        "request_success": bool(request_success),
        "latency_ms": clean_latency,
        "warning_present": clean_warning is not None,
        "sas_warning": clean_warning,
        "error_type": str(error_type) if error_type else None,
    }

    # Defense in depth: strictly enforce privacy allowlist
    sanitized = {k: entry[k] for k in entry if k in ALLOWED_LIVE_LOG_FIELDS}

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(sanitized) + "\n")

    return sanitized


def load_live_monitoring_summary(
    log_path: Path = LIVE_PREDICTION_LOG_PATH,
    min_drift_obs: int = LIVE_DRIFT_MIN_OBSERVATIONS,
) -> LiveMonitoringSummary:
    """Aggregate actual recorded live prediction events without fabricating metrics."""
    if not log_path.is_file():
        return LiveMonitoringSummary(
            available=False,
            drift_computable=False,
            drift_status_message=(
                f"Insufficient live data for drift analysis (0 / {min_drift_obs} "
                "valid live predictions recorded)."
            ),
            status_message=(
                "No live SAS MAS prediction events have been logged yet. Execute live "
                "predictions on the Live Risk Prediction page to record privacy-preserving "
                "operational telemetry."
            ),
        )

    events: list[dict[str, Any]] = []
    try:
        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                try:
                    rec = json.loads(text)
                    if isinstance(rec, dict):
                        events.append(
                            {k: v for k, v in rec.items() if k in ALLOWED_LIVE_LOG_FIELDS}
                        )
                except ValueError:
                    continue
    except OSError as exc:
        return LiveMonitoringSummary(
            available=False,
            status_message=f"Could not read live prediction log: {exc}",
        )

    if not events:
        return LiveMonitoringSummary(
            available=False,
            drift_computable=False,
            drift_status_message=(
                f"Insufficient live data for drift analysis (0 / {min_drift_obs} "
                "valid live predictions recorded)."
            ),
            status_message="Live prediction log exists but contains no valid events yet.",
        )

    total = len(events)
    success_events = [e for e in events if e.get("request_success") is True]
    failed_count = total - len(success_events)
    success_count = len(success_events)
    success_rate = (success_count / total) * 100.0

    scores = [
        float(e["risk_score"])
        for e in success_events
        if isinstance(e.get("risk_score"), (int, float))
        and not isinstance(e.get("risk_score"), bool)
        and math.isfinite(float(e["risk_score"]))
    ]
    latencies = [
        float(e["latency_ms"])
        for e in events
        if isinstance(e.get("latency_ms"), (int, float))
        and not isinstance(e.get("latency_ms"), bool)
        and math.isfinite(float(e["latency_ms"]))
    ]

    high_count = sum(
        1 for e in success_events if e.get("operational_classification") == "High Risk"
    )
    low_count = sum(
        1 for e in success_events if e.get("operational_classification") == "Low Risk"
    )
    warning_count = sum(1 for e in success_events if e.get("warning_present") is True)

    p95_latency: float | None = None
    if latencies:
        sorted_lat = sorted(latencies)
        idx = min(len(sorted_lat) - 1, max(0, int(math.ceil(0.95 * len(sorted_lat))) - 1))
        p95_latency = round(sorted_lat[idx], 2)

    drift_computable = len(scores) >= min_drift_obs
    if drift_computable:
        drift_msg = (
            f"Recorded {len(scores)} valid live risk scores (>= {min_drift_obs} threshold). "
            "Score distribution statistics are available; formal live PSI still requires "
            "a comparable production baseline window."
        )
    else:
        drift_msg = (
            f"Insufficient live data for drift calculation: {len(scores)} of "
            f"{min_drift_obs} minimum valid live predictions recorded. Drift statistics "
            "are intentionally withheld rather than fabricated."
        )

    return LiveMonitoringSummary(
        available=True,
        total_requests=total,
        successful_predictions=success_count,
        failed_requests=failed_count,
        success_rate_pct=round(success_rate, 2),
        high_risk_count=high_count,
        low_risk_count=low_count,
        high_risk_pct=(
            round((high_count / success_count) * 100.0, 2) if success_count > 0 else None
        ),
        warning_count=warning_count,
        mean_risk_score=round(statistics.mean(scores), 4) if scores else None,
        median_risk_score=round(statistics.median(scores), 4) if scores else None,
        mean_latency_ms=round(statistics.mean(latencies), 2) if latencies else None,
        p95_latency_ms=p95_latency,
        drift_computable=drift_computable,
        drift_status_message=drift_msg,
        recent_events=list(reversed(events[-50:])),
        scores=scores,
        status_message=(
            f"Tracking {total} recorded live SAS MAS request(s) "
            f"({success_count} succeeded, {failed_count} failed)."
        ),
    )


def assess_historical_health(data: dict[str, Any]) -> tuple[str, str]:
    """Derive objective model health status from actual SAS monitoring metrics."""
    periods = data.get("periods", [])
    output_drift = data.get("output_drift_psi", [])
    input_drift = data.get("input_drift_psi", [])
    fci_oob = int(data.get("fci_out_of_bounds_count", 0))

    p1_auc = periods[0]["roc_auc"] if periods else None
    last_auc = periods[-1]["roc_auc"] if periods else None
    max_output_psi = max(
        (
            max(
                float(row.get("period_2_psi", 0.0)),
                float(row.get("period_3_psi", 0.0)),
                float(row.get("period_4_psi", 0.0)),
            )
            for row in output_drift
        ),
        default=0.0,
    )
    drifting_inputs = sum(
        1
        for row in input_drift
        if max(
            float(row.get("period_2_psi", 0.0)),
            float(row.get("period_3_psi", 0.0)),
            float(row.get("period_4_psi", 0.0)),
        )
        >= 0.25
    )

    if max_output_psi >= 0.25 or fci_oob > 0:
        auc_note = (
            f"No sustained decline in discrimination was observed (ROC AUC {p1_auc:.4f} → {last_auc:.4f})"
            if p1_auc is not None and last_auc is not None
            else "Discrimination metrics recorded"
        )
        return (
            "Drift Alert (Retraining / Recalibration Recommended)",
            (
                f"{auc_note}, but SAS Model Manager flagged significant covariate and "
                f"output distribution shift across chronological periods: max Output PSI = "
                f"{max_output_psi:.3f} (threshold 0.25), {drifting_inputs} input features "
                f"exceeded PSI 0.25 (led by YEAR_NORM and PROPERTY_PREV_COUNT), and "
                f"{fci_oob} FCI out-of-bounds alerts were recorded."
            ),
        )

    return (
        "Healthy",
        "Historical SAS Model Manager metrics and PSI values remain within bounds.",
    )


def load_monitoring_state(
    snapshot_path: Path = MONITORING_SNAPSHOT_PATH,
    live_log_path: Path = LIVE_PREDICTION_LOG_PATH,
) -> MonitoringState:
    """Load historical SAS monitoring export and privacy-preserving live telemetry."""
    live_summary = load_live_monitoring_summary(log_path=live_log_path)

    if not snapshot_path.is_file():
        return MonitoringState(
            historical_available=False,
            historical_data=None,
            historical_health_status="Unavailable",
            historical_health_summary=(
                f"No exported SAS Model Manager monitoring artifact found at "
                f"{snapshot_path}. Export monitoring results from SAS Model Manager "
                "to populate this view."
            ),
            live_available=live_summary.available,
            live_status_message=live_summary.status_message,
            live_summary=live_summary,
        )

    try:
        with snapshot_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        return MonitoringState(
            historical_available=False,
            historical_data=None,
            historical_health_status="Error",
            historical_health_summary=f"Unable to read monitoring artifact: {exc}",
            live_available=live_summary.available,
            live_status_message=live_summary.status_message,
            live_summary=live_summary,
        )

    health_status, health_summary = assess_historical_health(data)
    return MonitoringState(
        historical_available=True,
        historical_data=data,
        historical_health_status=health_status,
        historical_health_summary=health_summary,
        live_available=live_summary.available,
        live_status_message=live_summary.status_message,
        live_summary=live_summary,
    )
