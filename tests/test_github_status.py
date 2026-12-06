"""Unit tests for GitHub Actions CI/CD status, 3-job pipeline, branch head, and deployment verification."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import requests
import yaml

import app as streamlit_app
from config import BASE_DIR
from scripts.ci_smoke_test import PAGES as SMOKE_PAGES
from services.cicd_status import (
    GitHubBranchStatus,
    clear_github_status_cache,
    evaluate_deployment_verification,
    fetch_branch_head,
    fetch_github_actions_status,
    fetch_workflow_run_jobs,
    get_running_build_info,
    map_pipeline_jobs,
    normalize_job_status,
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
                    "name": "RodentSense AI — CI & Continuous Deployment",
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
                    "id": 47193227131,
                    "name": "RodentSense AI — CI & Continuous Deployment",
                    "path": ".github/workflows/python-ci.yml",
                    "run_number": 12,
                    "head_sha": "830b7180d57e6d7dd2450227e335270261953a8b",
                    "head_branch": "develop",
                    "head_commit": {"message": "Update deployment label\n\nBody details"},
                    "event": "push",
                    "run_started_at": "2026-12-06T10:11:10Z",
                    "updated_at": "2026-12-06T10:12:05Z",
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
    assert first.latest_runs[0]["commit_message"] == "Update deployment label"
    assert first.latest_runs[0]["execution_time"] == "55s"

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
                    "id": 999,
                    "name": "RodentSense AI — CI & Continuous Deployment",
                    "run_number": 2,
                    "head_sha": "abcdef1234567890",
                    "head_branch": "develop",
                    "event": "push",
                    "run_started_at": "2026-12-06T10:15:00Z",
                    "updated_at": "2026-12-06T10:15:30Z",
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
                    "id": 1000,
                    "name": "RodentSense AI — CI & Continuous Deployment",
                    "run_number": 3,
                    "head_sha": "1111222233334444",
                    "head_branch": "feat/demo-fail",
                    "event": "push",
                    "run_started_at": "2026-12-06T10:16:00Z",
                    "updated_at": "2026-12-06T10:16:45Z",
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


def test_normalize_job_status_covers_all_required_states() -> None:
    assert normalize_job_status("completed", "success") == "Passed"
    assert normalize_job_status("completed", "failure") == "Failed"
    assert normalize_job_status("completed", "cancelled") == "Failed"
    assert normalize_job_status("in_progress", None) == "Running"
    assert normalize_job_status("queued", None) == "Queued"
    assert normalize_job_status("completed", "skipped") == "Skipped"
    assert normalize_job_status(None, None) == "Unavailable"


def test_fetch_workflow_run_jobs_maps_three_jobs_for_develop_and_feature_branches(
    monkeypatch,
) -> None:
    clear_github_status_cache()
    # 1. Develop push where all 3 jobs pass (including Automatic Production Promotion)
    develop_jobs_resp = _mock_gh_response(
        200,
        {
            "jobs": [
                {
                    "name": "1. CI & Quality Gates",
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": "2026-12-06T10:00:00Z",
                    "completed_at": "2026-12-06T10:01:10Z",
                    "html_url": "https://github.com/riyawankhede/RodentSense-AI/actions/runs/1/job/1",
                },
                {
                    "name": "2. Streamlit Smoke Testing",
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": "2026-12-06T10:01:15Z",
                    "completed_at": "2026-12-06T10:02:00Z",
                    "html_url": "https://github.com/riyawankhede/RodentSense-AI/actions/runs/1/job/2",
                },
                {
                    "name": "3. Automatic Production Promotion",
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": "2026-12-06T10:02:05Z",
                    "completed_at": "2026-12-06T10:02:18Z",
                    "html_url": "https://github.com/riyawankhede/RodentSense-AI/actions/runs/1/job/3",
                },
            ]
        },
    )
    monkeypatch.setattr(requests, "get", MagicMock(return_value=develop_jobs_resp))

    dev_res = fetch_workflow_run_jobs(
        run_id=12345, repo="riyawankhede/RodentSense-AI", token="", use_cache=False
    )
    assert dev_res.reachable is True
    assert [j["job_name"] for j in dev_res.jobs] == [
        "CI & Quality Gates",
        "Streamlit Smoke Testing",
        "Automatic Production Promotion",
    ]
    assert [j["status"] for j in dev_res.jobs] == ["Passed", "Passed", "Passed"]
    assert dev_res.jobs[0]["duration"] == "1m 10s"
    assert dev_res.jobs[2]["duration"] == "13s"

    # 2. Feature branch push: CI & Smoke pass, Production Promotion is skipped
    feat_jobs_resp = _mock_gh_response(
        200,
        {
            "jobs": [
                {
                    "name": "1. CI & Quality Gates",
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": "2026-12-06T11:00:00Z",
                    "completed_at": "2026-12-06T11:00:50Z",
                },
                {
                    "name": "2. Streamlit Smoke Testing",
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": "2026-12-06T11:00:55Z",
                    "completed_at": "2026-12-06T11:01:30Z",
                },
                {
                    "name": "3. Automatic Production Promotion",
                    "status": "completed",
                    "conclusion": "skipped",
                },
            ]
        },
    )
    monkeypatch.setattr(requests, "get", MagicMock(return_value=feat_jobs_resp))
    feat_res = fetch_workflow_run_jobs(
        run_id=12346, repo="riyawankhede/RodentSense-AI", token="", use_cache=False
    )
    assert [j["status"] for j in feat_res.jobs] == ["Passed", "Passed", "Skipped"]


def test_map_pipeline_jobs_handles_failed_queued_and_unavailable_states() -> None:
    failed_jobs = map_pipeline_jobs(
        [
            {
                "name": "1. CI & Quality Gates",
                "status": "completed",
                "conclusion": "failure",
                "started_at": "2026-12-06T10:00:00Z",
                "completed_at": "2026-12-06T10:00:30Z",
            }
        ],
        run_status="completed",
    )
    assert [j["status"] for j in failed_jobs] == ["Failed", "Skipped", "Skipped"]

    queued_jobs = map_pipeline_jobs(
        [{"name": "1. CI & Quality Gates", "status": "queued", "conclusion": None}],
        run_status="queued",
    )
    assert [j["status"] for j in queued_jobs] == ["Queued", "Queued", "Queued"]

    unavailable_jobs = map_pipeline_jobs([], api_available=False)
    assert [j["status"] for j in unavailable_jobs] == [
        "Unavailable",
        "Unavailable",
        "Unavailable",
    ]


def test_fetch_branch_head_and_deployment_verification(monkeypatch, tmp_path: Path) -> None:
    clear_github_status_cache()
    branch_resp = _mock_gh_response(
        200,
        {
            "name": "main",
            "protected": True,
            "commit": {
                "sha": "abcdef1234567890abcdef1234567890abcdef12",
                "html_url": "https://github.com/riyawankhede/RodentSense-AI/commit/abcdef12",
                "commit": {
                    "message": "Promote validated develop commit\n\nDetails",
                    "committer": {"date": "2026-12-06T12:00:00Z"},
                },
            },
        },
    )
    mock_get = MagicMock(return_value=branch_resp)
    monkeypatch.setattr(requests, "get", mock_get)

    prod = fetch_branch_head(branch="main", repo="riyawankhede/RodentSense-AI", token="")
    assert prod.reachable is True
    assert prod.commit_sha == "abcdef12"
    assert prod.commit_message == "Promote validated develop commit"
    assert prod.protected is True
    assert prod.from_cache is False

    # Cached response avoids extra HTTP calls
    prod_cached = fetch_branch_head(branch="main", repo="riyawankhede/RodentSense-AI", token="")
    assert prod_cached.from_cache is True
    assert mock_get.call_count == 1

    # 1. Verified when running commit matches production commit
    monkeypatch.setenv("APP_BUILD_SHA", "abcdef1234567890abcdef1234567890abcdef12")
    build_match = get_running_build_info(base_dir=tmp_path)
    assert build_match["commit_sha"] == "abcdef12"
    ver_ok = evaluate_deployment_verification(build_match, prod)
    assert ver_ok["status"] == "Verified"

    # 2. Out of sync when running commit differs from production commit
    monkeypatch.setenv("APP_BUILD_SHA", "9999999911111111")
    build_diff = get_running_build_info(base_dir=tmp_path)
    ver_diff = evaluate_deployment_verification(build_diff, prod)
    assert ver_diff["status"] == "Out of Sync"

    # 3. Unverified when running commit SHA is unavailable
    for key in ("APP_BUILD_SHA", "STREAMLIT_GIT_COMMIT_SHA", "GITHUB_SHA", "SOURCE_VERSION"):
        monkeypatch.delenv(key, raising=False)
    build_unverified = get_running_build_info(base_dir=tmp_path)
    assert build_unverified["commit_sha"] is None
    ver_unv = evaluate_deployment_verification(build_unverified, prod)
    assert ver_unv["status"] == "Unverified"

    # 4. Unavailable when production branch API could not be reached
    monkeypatch.setenv("APP_BUILD_SHA", "abcdef1234567890")
    build_known = get_running_build_info(base_dir=tmp_path)
    unreachable_prod = GitHubBranchStatus(
        repo="riyawankhede/RodentSense-AI", branch="main", reachable=False
    )
    ver_unavail = evaluate_deployment_verification(build_known, unreachable_prod)
    assert ver_unavail["status"] == "Unavailable"


def test_three_page_navigation_matches_smoke_test() -> None:
    expected_pages = [
        "Project Overview",
        "Live Risk Prediction",
        "CI/CD & Deployment",
    ]
    assert list(streamlit_app.PAGES.keys()) == expected_pages
    assert SMOKE_PAGES == expected_pages


def test_python_ci_workflow_is_valid_three_job_cd_pipeline() -> None:
    wf_path = BASE_DIR / ".github" / "workflows" / "python-ci.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))

    # Top-level permissions must remain read-only by default
    assert wf["permissions"] == {"contents": "read"}

    jobs = wf["jobs"]
    assert list(jobs.keys()) == [
        "ci-and-quality-gates",
        "streamlit-smoke-test",
        "promote-to-production",
    ]
    assert "package-release" not in jobs
    assert "publish-release" not in jobs

    # Job 2 must depend on Job 1
    assert jobs["streamlit-smoke-test"]["needs"] == "ci-and-quality-gates"

    # Job 3 must depend on BOTH Job 1 & Job 2, run only on develop push, and serialize via concurrency
    promote = jobs["promote-to-production"]
    assert promote["needs"] == ["ci-and-quality-gates", "streamlit-smoke-test"]
    condition = str(promote.get("if", ""))
    assert "github.event_name == 'push'" in condition
    assert "refs/heads/develop" in condition
    assert promote["permissions"] == {"contents": "write"}
    assert promote["concurrency"]["cancel-in-progress"] is False

    # Enforce fast-forward-only exact-commit promotion and stale-run protection
    promote_script = "\n".join(str(step.get("run", "")) for step in promote["steps"])
    assert "git merge --ff-only" in promote_script
    assert "git merge-base --is-ancestor" in promote_script
    assert "--no-edit" not in promote_script
    assert "--force" not in promote_script
