"""CI/CD, GitHub Actions, and local test report inspection service.

Retrieves real GitHub workflow status when authorized via GITHUB_TOKEN and
normalizes Pytest JSON reports strictly so malformed or incomplete reports
cannot falsely authorize deployment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from config import (
    BASE_DIR,
    GITHUB_REPO,
    PYTEST_REPORT_PATH,
    get_secret,
)


@dataclass
class GitHubWorkflowStatus:
    """Actual GitHub Actions workflow state retrieved via GitHub REST API."""

    repo: str
    reachable: bool
    authorized: bool
    ci_state: str = "Not authenticated"  # Configured locally | Not authenticated | Running | Passed | Failed | Not yet executed
    workflows: list[dict[str, Any]] = field(default_factory=list)
    latest_runs: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""


def list_local_workflows(base_dir: Path = BASE_DIR) -> list[str]:
    """Return filenames of GitHub Actions workflows present locally."""
    wf_dir = base_dir / ".github" / "workflows"
    if not wf_dir.is_dir():
        return []
    return sorted(
        p.name for p in wf_dir.iterdir() if p.is_file() and p.suffix in (".yml", ".yaml")
    )


def _derive_ci_state(latest_runs: list[dict[str, Any]]) -> str:
    """Map latest GitHub Actions run status/conclusion to normalized UI state."""
    if not latest_runs:
        return "Not yet executed"
    latest = latest_runs[0]
    status = str(latest.get("status", "")).lower()
    conclusion = str(latest.get("conclusion", "")).lower()
    if status in ("queued", "in_progress", "waiting", "pending", "requested"):
        return "Running"
    if conclusion == "success":
        return "Passed"
    if conclusion in ("failure", "timed_out", "cancelled", "action_required"):
        return "Failed"
    return "Not yet executed"


def fetch_github_actions_status(
    repo: str = GITHUB_REPO,
    timeout: int = 8,
    token: str | None = None,
) -> GitHubWorkflowStatus:
    """Query GitHub REST API for actual workflow runs when accessible.

    Uses optional `GITHUB_TOKEN` (read-only metadata + Actions scope).
    Never hardcodes or exposes tokens.
    """
    resolved_token = token if token is not None else get_secret("GITHUB_TOKEN")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if resolved_token:
        headers["Authorization"] = f"Bearer {resolved_token}"

    runs_url = f"https://api.github.com/repos/{repo}/actions/runs?per_page=10"
    workflows_url = f"https://api.github.com/repos/{repo}/actions/workflows"

    try:
        wf_resp = requests.get(
            workflows_url, headers=headers, timeout=timeout, verify=True
        )
        if wf_resp.status_code in (401, 403):
            return GitHubWorkflowStatus(
                repo=repo,
                reachable=True,
                authorized=False,
                ci_state="Not authenticated",
                message=(
                    f"GitHub API returned HTTP {wf_resp.status_code}. Configure "
                    "GITHUB_TOKEN with read-only Actions & Metadata permissions."
                ),
            )
        if wf_resp.status_code == 404:
            hint = (
                "Configure GITHUB_TOKEN (fine-grained PAT with Actions: Read & Metadata: Read) "
                "in .env or Streamlit secrets to inspect this private repository."
                if not resolved_token
                else "Verify GITHUB_REPO slug and token read access to this private repository."
            )
            return GitHubWorkflowStatus(
                repo=repo,
                reachable=True,
                authorized=False,
                ci_state="Not authenticated",
                message=f"Repository '{repo}' returned HTTP 404. {hint}",
            )
        if wf_resp.status_code >= 400:
            return GitHubWorkflowStatus(
                repo=repo,
                reachable=True,
                authorized=False,
                ci_state="Not authenticated",
                message=f"GitHub API error (HTTP {wf_resp.status_code}).",
            )

        wf_data = wf_resp.json()
        workflows = [
            {
                "name": w.get("name"),
                "path": w.get("path"),
                "state": w.get("state"),
            }
            for w in wf_data.get("workflows", [])
        ]

        runs_resp = requests.get(
            runs_url, headers=headers, timeout=timeout, verify=True
        )
        latest_runs: list[dict[str, Any]] = []
        if runs_resp.status_code == 200:
            for r in runs_resp.json().get("workflow_runs", []):
                head_sha = str(r.get("head_sha") or "")
                status = str(r.get("status") or "unknown")
                completed_at = (
                    r.get("updated_at")
                    if status == "completed"
                    else "In progress"
                )
                latest_runs.append(
                    {
                        "workflow_name": r.get("name"),
                        "run_number": r.get("run_number"),
                        "commit_sha": head_sha[:8] if head_sha else "N/A",
                        "commit_sha_full": head_sha,
                        "branch": r.get("head_branch"),
                        "event": r.get("event"),
                        "started_at": r.get("run_started_at") or r.get("created_at"),
                        "completed_at": completed_at,
                        "status": status,
                        "conclusion": r.get("conclusion") or "in_progress",
                        "html_url": r.get("html_url"),
                    }
                )

        ci_state = _derive_ci_state(latest_runs)
        msg = (
            f"Connected to GitHub repository '{repo}' "
            f"({len(workflows)} workflow(s), {len(latest_runs)} recent run(s))."
        )
        return GitHubWorkflowStatus(
            repo=repo,
            reachable=True,
            authorized=True,
            ci_state=ci_state,
            workflows=workflows,
            latest_runs=latest_runs,
            message=msg,
        )
    except requests.RequestException as exc:
        return GitHubWorkflowStatus(
            repo=repo,
            reachable=False,
            authorized=False,
            ci_state="Configured locally",
            message=f"Could not reach GitHub API: {exc}",
        )


def _parse_non_negative_int(value: Any, default: int = 0) -> int | None:
    """Strictly parse a non-negative integer, rejecting booleans and floats."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _detect_execution_scope(data: dict[str, Any], skipped: int) -> dict[str, Any]:
    """Distinguish local full runs (including live SAS integration) from offline unit runs."""
    tests_list = data.get("tests")
    integration_passed = 0
    integration_skipped = 0
    integration_failed = 0

    if isinstance(tests_list, list):
        for item in tests_list:
            if not isinstance(item, dict):
                continue
            nodeid = str(item.get("nodeid", ""))
            if "test_sas_integration.py" in nodeid:
                outcome = str(item.get("outcome", "")).lower()
                if outcome == "passed":
                    integration_passed += 1
                elif outcome == "skipped":
                    integration_skipped += 1
                else:
                    integration_failed += 1

    if integration_passed > 0 and integration_failed == 0 and skipped == 0:
        scope = "local_full_with_live_sas"
        scope_label = "Local Full Suite (Offline Unit + Live SAS Integration)"
    elif integration_skipped > 0 or (
        isinstance(tests_list, list) and integration_passed == 0 and integration_failed == 0
    ):
        scope = "offline_unit_only"
        scope_label = "Offline Unit Tests Only (Live SAS Integration Excluded/Skipped)"
    else:
        scope = "partial_or_mixed"
        scope_label = "Partial / Mixed Test Run"

    return {
        "execution_scope": scope,
        "execution_scope_label": scope_label,
        "live_integration_passed": integration_passed,
        "live_integration_skipped": integration_skipped,
        "live_integration_failed": integration_failed,
    }


def load_local_pytest_report(
    report_path: Path = PYTEST_REPORT_PATH,
) -> dict[str, Any] | None:
    """Load, validate, and normalize a Pytest JSON report.

    Strictly validates nested `summary` counts, exitcode, collector errors,
    and count consistency so malformed or incomplete reports cannot authorize
    deployment.
    """
    if not report_path.is_file():
        return None

    try:
        with report_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None

    if not isinstance(data, dict):
        return None

    summary = data.get("summary")
    if not isinstance(summary, dict) or not summary:
        return None

    passed = _parse_non_negative_int(summary.get("passed"), default=0)
    failed = _parse_non_negative_int(summary.get("failed"), default=0)
    skipped = _parse_non_negative_int(summary.get("skipped"), default=0)
    errors = _parse_non_negative_int(summary.get("error"), default=0)
    xfailed = _parse_non_negative_int(summary.get("xfailed"), default=0)
    xpassed = _parse_non_negative_int(summary.get("xpassed"), default=0)
    deselected = _parse_non_negative_int(summary.get("deselected"), default=0)
    total = _parse_non_negative_int(summary.get("total"), default=0)
    collected = _parse_non_negative_int(summary.get("collected"), default=0)

    if None in (
        passed,
        failed,
        skipped,
        errors,
        xfailed,
        xpassed,
        deselected,
        total,
        collected,
    ):
        return None

    assert (
        passed is not None
        and failed is not None
        and skipped is not None
        and errors is not None
        and xfailed is not None
        and xpassed is not None
        and deselected is not None
        and total is not None
        and collected is not None
    )

    exitcode = data.get("exitcode")
    if isinstance(exitcode, bool) or not isinstance(exitcode, int):
        exitcode = -1

    # Inspect collectors for collection-time failures
    collectors = data.get("collectors")
    collection_errors = 0
    if isinstance(collectors, list):
        for col in collectors:
            if isinstance(col, dict) and str(col.get("outcome", "")).lower() == "failed":
                collection_errors += 1

    # Verify count consistency: outcomes sum == total, and total + deselected == collected
    outcome_sum = passed + failed + skipped + errors + xfailed + xpassed
    counts_consistent = (
        total > 0
        and collected > 0
        and outcome_sum == total
        and (total + deselected) == collected
    )

    # Strict complete success (no failures, no errors, no skipped or deselected tests)
    strict_success = (
        exitcode == 0
        and counts_consistent
        and deselected == 0
        and passed > 0
        and failed == 0
        and errors == 0
        and collection_errors == 0
        and skipped == 0
        and passed == total == collected
    )

    # Offline CI success (allows live SAS integration tests to be deselected with -m "not integration"
    # or explicitly skipped when only integration tests are skipped; never treats skipped/deselected
    # integration tests as executed live SAS passes).
    scope_info = _detect_execution_scope(data, skipped=skipped)
    if deselected > 0 and scope_info["live_integration_passed"] == 0:
        scope_info["execution_scope"] = "offline_unit_only"
        scope_info["execution_scope_label"] = (
            "Offline Unit Tests Only (Live SAS Integration Deselected)"
        )

    offline_unit_success = (
        exitcode == 0
        and counts_consistent
        and passed > 0
        and failed == 0
        and errors == 0
        and collection_errors == 0
        and (
            skipped == 0
            or (
                skipped == scope_info["live_integration_skipped"]
                and scope_info["live_integration_skipped"] > 0
            )
        )
    )

    try:
        created_ts = data.get("created", report_path.stat().st_mtime)
        if isinstance(created_ts, bool) or not isinstance(created_ts, (int, float)):
            created_ts = report_path.stat().st_mtime
        timestamp = datetime.fromtimestamp(
            float(created_ts), tz=UTC
        ).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (OSError, ValueError, TypeError, OverflowError):
        return None

    duration = data.get("duration", 0.0)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        duration = 0.0

    return {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "deselected": deselected,
        "errors": errors,
        "collection_errors": collection_errors,
        "total": total,
        "collected": collected,
        "exitcode": exitcode,
        "duration": float(duration),
        "timestamp_utc": timestamp,
        "counts_consistent": counts_consistent,
        "success": strict_success,
        "offline_unit_success": offline_unit_success,
        **scope_info,
    }
