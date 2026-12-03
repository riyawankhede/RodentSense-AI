"""Unit tests for CI-gated Render deployment controller, health checks, rollback, and hosted mode."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from config import get_runtime_deployment_info, is_hosted_cloud_mode
from scripts.render_deploy import RenderDeployClient, RenderDeployError
from services.cicd_status import probe_deployment_health


def _mock_resp(status_code: int = 200, json_body=None, text: str = "ok") -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_body
    return resp


def test_render_deploy_succeeds_and_verifies_commit_and_health() -> None:
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        # 1. list_deploys (previous live deploy)
        _mock_resp(200, [{"deploy": {"id": "dep-prev-001", "status": "live"}}]),
        # 2. get_deploy (in progress)
        _mock_resp(
            200,
            {"id": "dep-new-002", "status": "build_in_progress", "commit": {"id": "abcdef123456"}},
        ),
        # 3. get_deploy (live)
        _mock_resp(
            200,
            {"id": "dep-new-002", "status": "live", "commit": {"id": "abcdef123456"}},
        ),
        # 4. health check
        _mock_resp(200, None, text="ok"),
    ]
    session.post.return_value = _mock_resp(
        201, {"id": "dep-new-002", "status": "created"}
    )

    client = RenderDeployClient(
        api_key="rnd-unit-test-key",
        service_id="srv-unit-test",
        service_url="https://rodentsense-ai.onrender.com",
        session=session,
    )

    outcome = client.deploy_and_verify(
        expected_commit="abcdef123456",
        poll_interval_seconds=0,
        health_retries=1,
        health_retry_delay_seconds=0,
    )

    assert outcome.status == "live"
    assert outcome.deploy_id == "dep-new-002"
    assert outcome.deployed_commit == "abcdef123456"
    assert outcome.previous_live_deploy_id == "dep-prev-001"
    assert outcome.health_ok is True
    assert outcome.rolled_back is False

    # Confirm TLS verify=True and commitId sent
    _, post_kwargs = session.post.call_args
    assert post_kwargs["verify"] is True
    assert post_kwargs["json"]["commitId"] == "abcdef123456"


def test_render_deploy_rolls_back_automatically_on_health_failure() -> None:
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        # 1. list_deploys
        _mock_resp(200, [{"deploy": {"id": "dep-prev-good", "status": "live"}}]),
        # 2. get_deploy new -> live
        _mock_resp(
            200,
            {"id": "dep-new-bad", "status": "live", "commit": {"id": "111122223333"}},
        ),
        # 3. health check fails (HTTP 503)
        _mock_resp(503, None, text="service unavailable"),
        # 4. get_deploy rollback -> live
        _mock_resp(200, {"id": "dep-rb-003", "status": "live"}),
    ]
    session.post.side_effect = [
        # trigger new deploy
        _mock_resp(201, {"id": "dep-new-bad", "status": "created"}),
        # trigger rollback
        _mock_resp(201, {"id": "dep-rb-003", "status": "created"}),
    ]

    client = RenderDeployClient(
        api_key="rnd-unit-test-key",
        service_id="srv-unit-test",
        service_url="https://rodentsense-ai.onrender.com",
        session=session,
    )

    outcome = client.deploy_and_verify(
        expected_commit="111122223333",
        poll_interval_seconds=0,
        health_retries=1,
        health_retry_delay_seconds=0,
    )

    assert outcome.status == "health_check_failed"
    assert outcome.health_ok is False
    assert outcome.rolled_back is True
    assert outcome.rollback_deploy_id == "dep-rb-003"
    # Confirm rollback API called with previous live deploy ID
    rb_call = session.post.call_args_list[1]
    assert rb_call.args[0].endswith("/services/srv-unit-test/rollback")
    assert rb_call.kwargs["json"] == {"deployId": "dep-prev-good"}


def test_render_deploy_detects_commit_mismatch() -> None:
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        _mock_resp(200, []),
        _mock_resp(
            200,
            {"id": "dep-001", "status": "live", "commit": {"id": "ffffffff0000"}},
        ),
    ]
    session.post.return_value = _mock_resp(201, {"id": "dep-001", "status": "created"})

    client = RenderDeployClient(
        api_key="rnd-unit-test-key",
        service_id="srv-unit-test",
        service_url="https://rodentsense-ai.onrender.com",
        session=session,
    )

    with pytest.raises(RenderDeployError, match="mismatch"):
        client.deploy_and_verify(expected_commit="aaaaaaaa1111", poll_interval_seconds=0)


def test_hosted_cloud_mode_and_health_probe(monkeypatch) -> None:
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("DEPLOYMENT_ENV", raising=False)
    monkeypatch.delenv("RENDER_SERVICE_ID", raising=False)
    assert is_hosted_cloud_mode() is False

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("RENDER_GIT_COMMIT", "02a50ed20c9f2a93f02a20e23ca581d56fede541")
    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://rodentsense-ai.onrender.com")
    monkeypatch.setenv("PORT", "10000")

    assert is_hosted_cloud_mode() is True
    info = get_runtime_deployment_info()
    assert info["deployed_commit_short"] == "02a50ed2"
    assert info["port"] == "10000"
    assert info["external_url"] == "https://rodentsense-ai.onrender.com"

    # Health probe when unconfigured
    unconf = probe_deployment_health(None)
    assert unconf["configured"] is False
    assert unconf["healthy"] is False

    # Health probe when HTTP 200 ok
    monkeypatch.setattr(requests, "get", MagicMock(return_value=_mock_resp(200, None, "ok")))
    ok = probe_deployment_health("https://rodentsense-ai.onrender.com")
    assert ok["configured"] is True
    assert ok["healthy"] is True
