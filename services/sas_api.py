"""SAS Viya Micro Analytic Service (MAS) REST API integration client.

Executes real authenticated scoring against the published SAS MAS module:
    POST /microanalyticScore/modules/rodentsense_ai_gb_v1/steps/score

Security guarantees:
- TLS verification (`verify=True`) is always enforced.
- Access tokens are read exclusively from environment variables or Streamlit
  secrets (`SAS_ACCESS_TOKEN`) and are never printed, logged, or serialized.
- Never generates simulated, random, or fallback model predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import requests

from config import (
    OPERATIONAL_THRESHOLD,
    SAS_API_TIMEOUT_SECONDS,
    SAS_BASE_URL,
    SAS_INPUT_FEATURES,
    SAS_MAS_MODULE_ID,
    SAS_MAS_MODULE_NAME,
    SAS_MAS_MODULE_PATH,
    SAS_MAS_SCORE_PATH,
    SAS_MAS_STEPS_PATH,
    SAS_MODEL_VERSION,
    SAS_VERIFY_TLS,
    get_secret,
)
from utils.preprocessing import build_mas_payload, classify_operational_risk
from utils.validation import validate_mas_outputs


class SASAPIError(RuntimeError):
    """Base exception for SAS MAS API failures."""


class SASAuthError(SASAPIError):
    """Raised when SAS OAuth authentication is missing, invalid, or expired."""


class SASTimeoutError(SASAPIError):
    """Raised when a SAS MAS request exceeds the configured timeout."""


class SASConnectionError(SASAPIError):
    """Raised when the SAS Viya host cannot be reached."""


class SASResponseError(SASAPIError):
    """Raised when the SAS MAS response is malformed or fails output validation."""


@dataclass
class MASModuleStatus:
    """Live metadata retrieved from SAS MAS module inspection."""

    connected: bool
    authenticated: bool
    module_id: str = SAS_MAS_MODULE_ID
    module_name: str = SAS_MAS_MODULE_NAME
    mas_version: int | None = None
    mas_revision: int | None = None
    source_uri: str | None = None
    modified_timestamp: str | None = None
    step_ids: list[str] = field(default_factory=list)
    verified_inputs: list[str] = field(default_factory=list)
    message: str = ""


@dataclass
class MASPredictionResult:
    """Validated result from a live SAS MAS `score` step invocation."""

    risk_score: float
    complementary_score: float
    operational_threshold: float
    operational_class: int
    operational_label: str
    sas_default_classification: str
    sas_i_rodent_risk: str
    em_eventprobability: float | None
    em_probability: float | None
    sas_warning: str | None
    validation_warnings: list[str]
    score_interpretation_note: str
    model_name: str
    model_version: str
    mas_module_id: str
    timestamp_utc: str
    raw_outputs: dict[str, Any]


class SASModelClient:
    """REST client for the published RodentSense AI SAS MAS model."""

    def __init__(
        self,
        base_url: str = SAS_BASE_URL,
        access_token: str | None = None,
        timeout: int = SAS_API_TIMEOUT_SECONDS,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._explicit_token = access_token
        self.timeout = int(timeout)
        self._session = session or requests.Session()

    def _resolve_token(self) -> str:
        token = self._explicit_token or get_secret("SAS_ACCESS_TOKEN")
        if not token:
            raise SASAuthError(
                "SAS_ACCESS_TOKEN is not configured. Authenticate with the official "
                "SAS CLI (`sas-viya auth loginCode`) and set SAS_ACCESS_TOKEN via "
                "environment variable or Streamlit secrets."
            )
        return token

    def _headers(self, include_content_type: bool = False) -> dict[str, str]:
        token = self._resolve_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }
        if include_content_type:
            headers["Content-Type"] = "application/json"
        return headers

    def _handle_http_errors(self, response: requests.Response) -> None:
        if response.status_code in (401, 403):
            raise SASAuthError(
                f"SAS MAS authentication failed (HTTP {response.status_code}). "
                "Your SAS OAuth token may be missing, expired, or unauthorized."
            )
        if response.status_code >= 400:
            raise SASResponseError(
                f"SAS MAS returned HTTP {response.status_code}."
            )

    def get_module_metadata(self) -> MASModuleStatus:
        """Fetch live module metadata from SAS MAS to verify deployment status."""
        url = f"{self.base_url}{SAS_MAS_MODULE_PATH}"
        try:
            headers = self._headers(include_content_type=False)
        except SASAuthError as exc:
            return MASModuleStatus(
                connected=False,
                authenticated=False,
                message=str(exc),
            )

        try:
            response = self._session.get(
                url,
                headers=headers,
                timeout=self.timeout,
                verify=SAS_VERIFY_TLS,
            )
            self._handle_http_errors(response)
            data = response.json()
        except SASAuthError as exc:
            return MASModuleStatus(
                connected=True,
                authenticated=False,
                message=str(exc),
            )
        except requests.Timeout:
            return MASModuleStatus(
                connected=False,
                authenticated=False,
                message=f"Connection to SAS MAS timed out after {self.timeout}s.",
            )
        except requests.ConnectionError:
            return MASModuleStatus(
                connected=False,
                authenticated=False,
                message=f"Could not connect to SAS Viya host at {self.base_url}.",
            )
        except (ValueError, SASResponseError) as exc:
            return MASModuleStatus(
                connected=True,
                authenticated=True,
                message=f"Unable to parse SAS MAS module metadata: {exc}",
            )

        source_uri = None
        for prop in data.get("properties", []) or []:
            if isinstance(prop, dict) and prop.get("name") == "sourceURI":
                source_uri = prop.get("value")
                break

        return MASModuleStatus(
            connected=True,
            authenticated=True,
            module_id=str(data.get("id", SAS_MAS_MODULE_ID)),
            module_name=str(data.get("name", SAS_MAS_MODULE_NAME)),
            mas_version=data.get("version"),
            mas_revision=data.get("revision"),
            source_uri=source_uri,
            modified_timestamp=data.get("modifiedTimeStamp"),
            step_ids=list(data.get("stepIds", []) or []),
            message="Authenticated connection to SAS MAS verified.",
        )

    def get_score_step_schema(self) -> dict[str, Any]:
        """Retrieve and verify the live `score` step schema from SAS MAS."""
        url = f"{self.base_url}{SAS_MAS_STEPS_PATH}"
        try:
            response = self._session.get(
                url,
                headers=self._headers(include_content_type=False),
                timeout=self.timeout,
                verify=SAS_VERIFY_TLS,
            )
            self._handle_http_errors(response)
            data = response.json()
        except SASAPIError:
            raise
        except requests.Timeout as exc:
            raise SASTimeoutError(
                f"SAS MAS schema request timed out after {self.timeout}s."
            ) from exc
        except requests.ConnectionError as exc:
            raise SASConnectionError(
                f"Unable to connect to SAS MAS host {self.base_url}."
            ) from exc
        except ValueError as exc:
            raise SASResponseError(
                "SAS MAS steps endpoint returned invalid JSON."
            ) from exc

        items = data.get("items", []) if isinstance(data, dict) else []
        score_step = next(
            (s for s in items if isinstance(s, dict) and s.get("id") == "score"),
            None,
        )
        if score_step is None:
            raise SASResponseError("SAS MAS module does not expose a 'score' step.")

        input_names = [p.get("name") for p in score_step.get("inputs", [])]
        output_names = [p.get("name") for p in score_step.get("outputs", [])]
        return {
            "step_id": "score",
            "inputs": input_names,
            "outputs": output_names,
            "matches_expected_inputs": input_names == SAS_INPUT_FEATURES,
        }

    def predict(
        self,
        features: dict[str, float],
        threshold: float = OPERATIONAL_THRESHOLD,
        model_version: str = SAS_MODEL_VERSION,
    ) -> MASPredictionResult:
        """Invoke the live SAS MAS `/steps/score` endpoint and validate outputs."""
        payload = build_mas_payload(features)
        url = f"{self.base_url}{SAS_MAS_SCORE_PATH}"

        try:
            response = self._session.post(
                url,
                json=payload,
                headers=self._headers(include_content_type=True),
                timeout=self.timeout,
                verify=SAS_VERIFY_TLS,
            )
            self._handle_http_errors(response)
            try:
                body = response.json()
            except ValueError as exc:
                raise SASResponseError(
                    "SAS MAS scoring endpoint returned non-JSON content."
                ) from exc
        except SASAPIError:
            raise
        except requests.Timeout as exc:
            raise SASTimeoutError(
                f"SAS MAS scoring request timed out after {self.timeout}s."
            ) from exc
        except requests.ConnectionError as exc:
            raise SASConnectionError(
                f"Could not reach SAS MAS scoring endpoint at {self.base_url}."
            ) from exc
        except requests.RequestException as exc:
            raise SASConnectionError(
                f"Unexpected network error calling SAS MAS: {exc}"
            ) from exc

        outputs_map = self._parse_outputs(body)
        output_validation = validate_mas_outputs(outputs_map)
        if not output_validation.is_valid:
            details = "; ".join(e.message for e in output_validation.errors)
            raise SASResponseError(f"Invalid SAS MAS prediction response: {details}")

        p1 = float(outputs_map["p_rodent_risk1"])
        p0 = float(outputs_map["p_rodent_risk0"])
        classification = classify_operational_risk(p1, threshold=threshold)

        warn_raw = outputs_map.get("_warn_")
        sas_warning = str(warn_raw).strip() if warn_raw is not None and str(warn_raw).strip() else None

        em_class = str(outputs_map.get("em_classification", "")).strip()
        i_risk = str(outputs_map.get("i_rodent_risk", "")).strip()

        em_event_prob = outputs_map.get("em_eventprobability")
        em_prob = outputs_map.get("em_probability")

        return MASPredictionResult(
            risk_score=classification["risk_score"],
            complementary_score=p0,
            operational_threshold=classification["operational_threshold"],
            operational_class=classification["operational_class"],
            operational_label=classification["operational_label"],
            sas_default_classification=em_class or i_risk or "N/A",
            sas_i_rodent_risk=i_risk or "N/A",
            em_eventprobability=float(em_event_prob) if em_event_prob is not None else None,
            em_probability=float(em_prob) if em_prob is not None else None,
            sas_warning=sas_warning,
            validation_warnings=[w.message for w in output_validation.warnings],
            score_interpretation_note=classification["score_interpretation_note"],
            model_name=SAS_MAS_MODULE_NAME,
            model_version=model_version,
            mas_module_id=SAS_MAS_MODULE_ID,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
            raw_outputs=outputs_map,
        )

    @staticmethod
    def _parse_outputs(body: Any) -> dict[str, Any]:
        """Parse SAS MAS `{"outputs": [{"name": ..., "value": ...}]}` structure."""
        if not isinstance(body, dict):
            raise SASResponseError("SAS MAS response body must be a JSON object.")

        outputs_list = body.get("outputs")
        if not isinstance(outputs_list, list):
            raise SASResponseError(
                "SAS MAS response body is missing the 'outputs' list."
            )

        parsed: dict[str, Any] = {}
        for item in outputs_list:
            if not isinstance(item, dict) or "name" not in item:
                raise SASResponseError(
                    "Malformed output entry in SAS MAS response 'outputs'."
                )
            key = str(item["name"]).strip().lower()
            parsed[key] = item.get("value")

        return parsed
