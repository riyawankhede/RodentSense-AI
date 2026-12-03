"""Unit tests for public GitHub Actions API status, caching, and rate-limit handling."""

from __future__ import annotations

from unittest.mock import MagicMock

import requests

from services.cicd_status import (
    clear_github_status_cache,
    fetch_github_actions_status,
)


def _mock_gh_response(
    status_code: int = 200,
    json_body: dict | None = None,
    headers: dict[str, str] | None = None,
    text: str = "",
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.headers = headers or {
        "X-RateLimit-Limit": "60",
        "X-RateLimit-Remaining": "55",
        "X-RateLimit-Reset": "1796330000",
    }
    resp.text = text
    resp.json.return_value = json_body or {}
    return resp


def test_public_github_api_fetches_workflows_without_pat_and_caches(monkeypatch) -> None:
    clear_github_status_cache()
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    wf_resp = _mock_gh_response(
        200,
        {
            "workflows": [
                {
                    "name": "RodentSense AI — Python CI & Quality Gates",
                    "path": ".github/workflows/python-ci.yml",
                    "state": "active",
                }
            ]
        },
    )
    runs_resp = _mock_gh_response(
        200,
        {
            "workflow_runs": [
                {
                    "name": "RodentSense AI — Python CI & Quality Gates",
                    "run_number": 1,
                    "head_sha": "830b7180d57e6d7dd2450227e335270261953a8b",
                    "head_branch": "integration/python-mlops",
                    "event": "push",
                    "run_started_at": "2026-12-03T20:11:10Z",
                    "updated_at": "2026-12-03T20:12:05Z",
                    "status": "completed",
                    "conclusion": "success",
                    "html_url": "https://github.com/riyawankhede/RodentSense-AI/actions/runs/47193227131",
                }
            ]
        },
    )

    mock_get = MagicMock(side_effect=[wf_resp, runs_resp])
    monkeypatch.setattr(requests, "get", mock_get)

    first = fetch_github_actions_status(repo="riyawankhede/RodentSense-AI", token="")
    assert first.reachable is True
    assert first.authorized is True
    assert first.auth_mode == "Public API (unauthenticated)"
    assert first.ci_state == "Passed"
    assert first.rate_limited is False
    assert first.rate_limit_remaining == 55
    assert first.rate_limit_limit == 60
    assert first.from_cache is False
    assert len(first.latest_runs) == 1
    assert first.latest_runs[0]["commit_sha"] == "830b7180"

    # Confirm no Authorization header was sent for public unauthenticated call
    _, call_kwargs = mock_get.call_args_list[0]
    assert "Authorization" not in call_kwargs["headers"]
    assert call_kwargs["verify"] is True

    # Second call uses TTL cache without additional HTTP calls
    second = fetch_github_actions_status(repo="riyawankhede/RodentSense-AI", token="")
    assert second.from_cache is True
    assert second.ci_state == "Passed"
    assert mock_get.call_count == 2


def test_github_api_rate_limit_handled_gracefully(monkeypatch) -> None:
    clear_github_status_cache()
    rate_resp = _mock_gh_response(
        403,
        {"message": "API rate limit exceeded"},
        headers={
            "X-RateLimit-Limit": "60",
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": "1796330000",
        },
        text="API rate limit exceeded",
    )
    monkeypatch.setattr(requests, "get", MagicMock(return_value=rate_resp))

    res = fetch_github_actions_status(repo="riyawankhede/RodentSense-AI", token="")
    assert res.reachable is True
    assert res.authorized is False
    assert res.rate_limited is True
    assert res.ci_state == "Rate limited"
    assert res.rate_limit_remaining == 0
    assert res.rate_limit_reset_utc is not None
    assert "rate limit" in res.message.lower()


def test_github_api_running_and_failed_states(monkeypatch) -> None:
    clear_github_status_cache()
    wf_resp = _mock_gh_response(200, {"workflows": []})
    running_resp = _mock_gh_response(
        200,
        {
            "workflow_runs": [
                {
                    "name": "Python CI",
                    "run_number": 2,
                    "head_sha": "abcdef1234567890",
                    "head_branch": "integration/python-mlops",
                    "event": "push",
                    "run_started_at": "2026-12-03T20:15:00Z",
                    "updated_at": "2026-12-03T20:15:30Z",
                    "status": "in_progress",
                    "conclusion": None,
                    "html_url": "https://github.com/riyawankhede/RodentSense-AI/actions/runs/999",
                }
            ]
        },
    )
    monkeypatch.setattr(requests, "get", MagicMock(side_effect=[wf_resp, running_resp]))
    running = fetch_github_actions_status(
        repo="riyawankhede/RodentSense-AI", token="", use_cache=False
    )
    assert running.ci_state == "Running"
    assert running.latest_runs[0]["completed_at"] == "In progress"

    failed_resp = _mock_gh_response(
        200,
        {
            "workflow_runs": [
                {
                    "name": "Python CI",
                    "run_number": 3,
                    "head_sha": "1111222233334444",
                    "head_branch": "integration/python-mlops",
                    "event": "push",
                    "run_started_at": "2026-12-03T20:16:00Z",
                    "updated_at": "2026-12-03T20:16:45Z",
                    "status": "completed",
                    "conclusion": "failure",
                    "html_url": "https://github.com/riyawankhede/RodentSense-AI/actions/runs/1000",
                }
            ]
        },
    )
    monkeypatch.setattr(requests, "get", MagicMock(side_effect=[wf_resp, failed_resp]))
    failed = fetch_github_actions_status(
        repo="riyawankhede/RodentSense-AI", token="", use_cache=False
    )
    assert failed.ci_state == "Failed"
