"""Unit tests for SAS MAS prediction client, threshold logic, and error handling.

All HTTP calls are mocked inside these unit tests. Real SAS integration tests
live separately in `tests/test_sas_integration.py`.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest
import requests

from config import OPERATIONAL_THRESHOLD, SAS_INPUT_FEATURES
from services.sas_api import (
    SASAuthError,
    SASConnectionError,
    SASModelClient,
    SASResponseError,
    SASTimeoutError,
)
from utils.preprocessing import classify_operational_risk


def _sample_features() -> dict[str, float]:
    return {name: 0.5 for name in SAS_INPUT_FEATURES}


def _mock_response(status_code: int = 200, json_body=None, json_raises: bool = False):
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    if json_raises:
        resp.json.side_effect = ValueError("Invalid JSON")
    else:
        resp.json.return_value = json_body
    return resp


def _valid_mas_body(p1: float = 0.42, p0: float = 0.58, warn: str = "") -> dict:
    return {
        "outputs": [
            {"name": "em_classification", "value": "0" if p1 < 0.50 else "1"},
            {"name": "em_eventprobability", "value": p1},
            {"name": "em_probability", "value": max(p1, p0)},
            {"name": "i_rodent_risk", "value": "0" if p1 < 0.50 else "1"},
            {"name": "p_rodent_risk0", "value": p0},
            {"name": "p_rodent_risk1", "value": p1},
            {"name": "_warn_", "value": warn},
        ]
    }


@pytest.mark.parametrize(
    "score,expected_label,expected_class",
    [
        (0.0, "Low Risk", 0),
        (0.3899, "Low Risk", 0),
        (0.39, "High Risk", 1),
        (0.3901, "High Risk", 1),
        (1.0, "High Risk", 1),
    ],
)
def test_operational_threshold_boundary_at_039(
    score: float, expected_label: str, expected_class: int
) -> None:
    res = classify_operational_risk(score, threshold=OPERATIONAL_THRESHOLD)
    assert res["operational_label"] == expected_label
    assert res["operational_class"] == expected_class


def test_valid_mas_prediction_separates_operational_and_sas_classification() -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = _mock_response(
        200, _valid_mas_body(p1=0.42, p0=0.58, warn="")
    )
    client = SASModelClient(access_token="dummy-unit-test-token", session=mock_session)

    result = client.predict(_sample_features())

    assert result.risk_score == pytest.approx(0.42)
    assert result.operational_label == "High Risk"
    assert result.operational_class == 1
    assert result.sas_default_classification == "0"
    assert result.sas_warning is None
    assert "not a calibrated" in result.score_interpretation_note.lower()

    # Confirm TLS verification is always enforced
    _, kwargs = mock_session.post.call_args
    assert kwargs["verify"] is True


def test_mas_model_warning_is_captured() -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = _mock_response(
        200, _valid_mas_body(p1=0.25, p0=0.75, warn="M")
    )
    client = SASModelClient(access_token="dummy-unit-test-token", session=mock_session)

    result = client.predict(_sample_features())
    assert result.sas_warning == "M"
    assert any("M" in w for w in result.validation_warnings)


@pytest.mark.parametrize(
    "bad_body,json_raises",
    [
        (None, True),
        ("not-a-dict", False),
        ({"no_outputs": []}, False),
        ({"outputs": [{"missing_name": 1}]}, False),
    ],
)
def test_invalid_model_responses_raise_error(bad_body, json_raises: bool) -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = _mock_response(
        200, json_body=bad_body, json_raises=json_raises
    )
    client = SASModelClient(access_token="dummy-unit-test-token", session=mock_session)

    with pytest.raises(SASResponseError):
        client.predict(_sample_features())


def test_missing_prediction_score_raises_error() -> None:
    body = {"outputs": [{"name": "p_rodent_risk0", "value": 0.7}]}
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = _mock_response(200, body)
    client = SASModelClient(access_token="dummy-unit-test-token", session=mock_session)

    with pytest.raises(SASResponseError, match="p_rodent_risk1"):
        client.predict(_sample_features())


@pytest.mark.parametrize("bad_p1,bad_p0", [(-0.05, 1.05), (1.2, -0.2), (math.nan, 0.5)])
def test_scores_outside_0_1_raise_error(bad_p1: float, bad_p0: float) -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = _mock_response(
        200, _valid_mas_body(p1=bad_p1, p0=bad_p0)
    )
    client = SASModelClient(access_token="dummy-unit-test-token", session=mock_session)

    with pytest.raises(SASResponseError):
        client.predict(_sample_features())


def test_probability_sum_mismatch_raises_error() -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = _mock_response(
        200, _valid_mas_body(p1=0.60, p0=0.60)
    )
    client = SASModelClient(access_token="dummy-unit-test-token", session=mock_session)

    with pytest.raises(SASResponseError, match="sum"):
        client.predict(_sample_features())


def test_missing_token_raises_auth_error(monkeypatch) -> None:
    monkeypatch.delenv("SAS_ACCESS_TOKEN", raising=False)
    client = SASModelClient(access_token=None, session=MagicMock(spec=requests.Session))
    with pytest.raises(SASAuthError):
        client.predict(_sample_features())


@pytest.mark.parametrize("status_code", [401, 403])
def test_api_auth_failure_raises_auth_error(status_code: int) -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.return_value = _mock_response(status_code, {"message": "Unauthorized"})
    client = SASModelClient(access_token="expired-token", session=mock_session)

    with pytest.raises(SASAuthError):
        client.predict(_sample_features())


def test_api_timeout_raises_timeout_error() -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.side_effect = requests.Timeout("Read timed out")
    client = SASModelClient(access_token="dummy-unit-test-token", session=mock_session)

    with pytest.raises(SASTimeoutError):
        client.predict(_sample_features())


def test_api_connection_failure_raises_connection_error() -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.side_effect = requests.ConnectionError("DNS failure")
    client = SASModelClient(access_token="dummy-unit-test-token", session=mock_session)

    with pytest.raises(SASConnectionError):
        client.predict(_sample_features())
