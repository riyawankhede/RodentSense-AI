"""Dynamic MLflow experiment & model registry service for RodentSense AI.

Connects dynamically to the configured MLflow tracking server without modifying
experiments, duplicating runs, or hardcoding active model versions.
Never loads SAS ASTORE binaries with pickle, joblib, scikit-learn, or pyfunc.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from config import (
    ASTORE_PATH,
    EXPECTED_ASTORE_SHA256,
    EXPECTED_ASTORE_SIZE,
    MLFLOW_CHAMPION_ALIAS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_REGISTERED_MODEL,
    MLFLOW_TRACKING_URI,
    VALIDATION_BENCHMARK_MODELS,
)
from utils.quality_gates import GateResult, verify_astore_artifact


@dataclass
class ModelVersionDetails:
    """Dynamic metadata for a registered MLflow model version."""

    version: str
    run_id: str
    experiment_id: str | None
    experiment_name: str | None
    status: str
    creation_timestamp_utc: str
    last_updated_utc: str
    source: str
    description: str
    aliases: list[str] = field(default_factory=list)
    tags: dict[str, str] = field(default_factory=dict)
    run_metrics: dict[str, float] = field(default_factory=dict)
    run_params: dict[str, str] = field(default_factory=dict)


@dataclass
class RegistrySnapshot:
    """Live snapshot of the MLflow Model Registry and local artifact integrity."""

    mlflow_reachable: bool
    tracking_uri: str
    registered_model_name: str
    champion_alias: str
    champion_version: ModelVersionDetails | None = None
    all_versions: list[ModelVersionDetails] = field(default_factory=list)
    model_tags: dict[str, str] = field(default_factory=dict)
    model_aliases: dict[str, str] = field(default_factory=dict)
    artifact_integrity: GateResult | None = None
    sha256_matches_registry_tag: bool | None = None
    error_message: str | None = None
    fetched_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    )


def _ms_to_utc_str(ms: int | None) -> str:
    if not ms:
        return "N/A"
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


class ModelRegistryService:
    """Read-only dynamic client for MLflow experiments and model registry."""

    def __init__(
        self,
        tracking_uri: str = MLFLOW_TRACKING_URI,
        experiment_name: str = MLFLOW_EXPERIMENT_NAME,
        registered_model_name: str = MLFLOW_REGISTERED_MODEL,
        champion_alias: str = MLFLOW_CHAMPION_ALIAS,
        astore_path: Path = ASTORE_PATH,
        client: Any | None = None,
    ) -> None:
        self.tracking_uri = tracking_uri.rstrip("/")
        self.experiment_name = experiment_name
        self.registered_model_name = registered_model_name
        self.champion_alias = champion_alias
        self.astore_path = astore_path
        self._injected_client = client

    def is_mlflow_reachable(self, timeout: float = 2.0) -> bool:
        """Fast HTTP health probe so UI pages never stall if MLflow is offline."""
        if self._injected_client is not None:
            return True
        parsed = urlparse(self.tracking_uri)
        if parsed.scheme not in ("http", "https"):
            return True
        try:
            resp = requests.get(
                f"{self.tracking_uri}/health",
                timeout=timeout,
                verify=True,
            )
            return resp.status_code < 500
        except requests.RequestException:
            try:
                resp = requests.get(
                    self.tracking_uri,
                    timeout=timeout,
                    verify=True,
                )
                return resp.status_code < 500
            except requests.RequestException:
                return False

    def _get_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        from mlflow.tracking import MlflowClient

        return MlflowClient(tracking_uri=self.tracking_uri)

    def get_experiment_runs(self) -> tuple[list[dict[str, Any]], bool, str]:
        """Fetch validation comparison runs dynamically from MLflow.

        Returns `(rows, from_live_mlflow, status_message)`. If MLflow is offline,
        returns the verified SAS benchmark table with `from_live_mlflow=False` so
        the UI clearly labels the source.
        """
        if not self.is_mlflow_reachable():
            return (
                [dict(row) for row in VALIDATION_BENCHMARK_MODELS],
                False,
                (
                    f"MLflow server at {self.tracking_uri} is unreachable. "
                    "Displaying verified SAS Viya validation benchmark values."
                ),
            )

        try:
            client = self._get_client()
            experiment = client.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                return (
                    [dict(row) for row in VALIDATION_BENCHMARK_MODELS],
                    False,
                    f"Experiment '{self.experiment_name}' was not found on MLflow.",
                )

            runs = client.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=["metrics.validation_ks DESC"],
            )
            if not runs:
                return (
                    [dict(row) for row in VALIDATION_BENCHMARK_MODELS],
                    False,
                    f"No runs found in MLflow experiment '{self.experiment_name}'.",
                )

            seen_algorithms: set[str] = set()
            records: list[dict[str, Any]] = []
            for run in runs:
                algo = run.data.params.get("algorithm") or run.info.run_name or "Unknown"
                display_name = "Random Forest" if algo == "Forest" else algo
                if display_name in seen_algorithms:
                    continue
                seen_algorithms.add(display_name)
                metrics = run.data.metrics
                records.append(
                    {
                        "model": display_name,
                        "mlflow_run_name": run.info.run_name,
                        "run_id": run.info.run_id,
                        "validation_accuracy": metrics.get("validation_accuracy"),
                        "validation_auc": metrics.get("validation_auc"),
                        "validation_ks": metrics.get("validation_ks"),
                        "validation_ase": metrics.get("validation_ase"),
                        "validation_lift_10": metrics.get("validation_lift_10"),
                        "status": run.data.tags.get("model_status", "Challenger"),
                    }
                )

            return (
                records,
                True,
                (
                    f"Loaded {len(records)} model runs live from MLflow experiment "
                    f"'{self.experiment_name}' ({self.tracking_uri})."
                ),
            )
        except Exception as exc:
            return (
                [dict(row) for row in VALIDATION_BENCHMARK_MODELS],
                False,
                f"Error querying MLflow ({exc}). Showing verified SAS benchmark values.",
            )

    def get_registry_snapshot(self) -> RegistrySnapshot:
        """Dynamically fetch registered model versions, aliases, tags, and artifact checks."""
        artifact_gate = verify_astore_artifact(
            astore_path=self.astore_path,
            expected_size=EXPECTED_ASTORE_SIZE,
            expected_sha256=EXPECTED_ASTORE_SHA256,
            allow_missing=False,
        )

        if not self.is_mlflow_reachable():
            return RegistrySnapshot(
                mlflow_reachable=False,
                tracking_uri=self.tracking_uri,
                registered_model_name=self.registered_model_name,
                champion_alias=self.champion_alias,
                artifact_integrity=artifact_gate,
                error_message=(
                    f"MLflow tracking server at {self.tracking_uri} is currently "
                    "unreachable. Start the local MLflow server to view live "
                    "registered versions and aliases."
                ),
            )

        try:
            client = self._get_client()
            reg_model = client.get_registered_model(self.registered_model_name)
            model_aliases: dict[str, str] = dict(getattr(reg_model, "aliases", {}) or {})
            model_tags: dict[str, str] = dict(getattr(reg_model, "tags", {}) or {})

            raw_versions = client.search_model_versions(
                f"name='{self.registered_model_name}'"
            )

            version_to_aliases: dict[str, list[str]] = {}
            for alias_name, ver_num in model_aliases.items():
                version_to_aliases.setdefault(str(ver_num), []).append(alias_name)

            versions_list: list[ModelVersionDetails] = []
            for mv in sorted(
                raw_versions,
                key=lambda x: int(x.version) if str(x.version).isdigit() else 0,
                reverse=True,
            ):
                ver_str = str(mv.version)
                run_metrics: dict[str, float] = {}
                run_params: dict[str, str] = {}
                exp_id: str | None = None
                exp_name: str | None = None

                if mv.run_id:
                    try:
                        run = client.get_run(mv.run_id)
                        run_metrics = dict(run.data.metrics)
                        run_params = dict(run.data.params)
                        exp_id = run.info.experiment_id
                        exp = client.get_experiment(exp_id)
                        exp_name = exp.name if exp else None
                    except Exception:
                        pass

                mv_aliases = list(
                    getattr(mv, "aliases", None)
                    or version_to_aliases.get(ver_str, [])
                )
                versions_list.append(
                    ModelVersionDetails(
                        version=ver_str,
                        run_id=mv.run_id or "",
                        experiment_id=exp_id,
                        experiment_name=exp_name,
                        status=str(getattr(mv, "status", "UNKNOWN")),
                        creation_timestamp_utc=_ms_to_utc_str(
                            getattr(mv, "creation_timestamp", None)
                        ),
                        last_updated_utc=_ms_to_utc_str(
                            getattr(mv, "last_updated_timestamp", None)
                        ),
                        source=str(getattr(mv, "source", "")),
                        description=str(getattr(mv, "description", "") or ""),
                        aliases=mv_aliases,
                        tags=dict(getattr(mv, "tags", {}) or {}),
                        run_metrics=run_metrics,
                        run_params=run_params,
                    )
                )

            champion_ver: ModelVersionDetails | None = None
            try:
                champ_mv = client.get_model_version_by_alias(
                    self.registered_model_name, self.champion_alias
                )
                champ_num = str(champ_mv.version)
                champion_ver = next(
                    (v for v in versions_list if v.version == champ_num), None
                )
            except Exception:
                champ_num = model_aliases.get(self.champion_alias)
                if champ_num:
                    champion_ver = next(
                        (v for v in versions_list if v.version == str(champ_num)),
                        None,
                    )

            sha_match: bool | None = None
            if (
                champion_ver is not None
                and "sha256" in champion_ver.tags
                and artifact_gate.metadata.get("actual_sha256")
            ):
                sha_match = (
                    champion_ver.tags["sha256"].lower()
                    == str(artifact_gate.metadata["actual_sha256"]).lower()
                )

            return RegistrySnapshot(
                mlflow_reachable=True,
                tracking_uri=self.tracking_uri,
                registered_model_name=self.registered_model_name,
                champion_alias=self.champion_alias,
                champion_version=champion_ver,
                all_versions=versions_list,
                model_tags=model_tags,
                model_aliases=model_aliases,
                artifact_integrity=artifact_gate,
                sha256_matches_registry_tag=sha_match,
            )

        except Exception as exc:
            return RegistrySnapshot(
                mlflow_reachable=True,
                tracking_uri=self.tracking_uri,
                registered_model_name=self.registered_model_name,
                champion_alias=self.champion_alias,
                artifact_integrity=artifact_gate,
                error_message=f"Failed to query MLflow Model Registry: {exc}",
            )
