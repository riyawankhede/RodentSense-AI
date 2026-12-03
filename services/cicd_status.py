"""CI/CD, GitHub Actions, GitHub Releases, and local test report inspection service.

Supports unauthenticated public GitHub REST API requests (with 60s TTL caching
and explicit HTTP 403/429 rate-limit handling) as well as optional `GITHUB_TOKEN`
for higher rate limits. Never hardcodes tokens or fabricates CI/release results.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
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

GITHUB_CACHE_TTL_SECONDS = 60
_GITHUB_STATUS_CACHE: dict[str, tuple[float, GitHubWorkflowStatus]] = {}
_GITHUB_RELEASES_CACHE: dict[str, tuple[float, GitHubReleaseStatus]] = {}


@dataclass
class GitHubWorkflowStatus:
    """Actual GitHub Actions workflow state retrieved via GitHub REST API."""

    repo: str
    reachable: bool
    authorized: bool
    ci_state: str = "Not authenticated"  # Configured locally | Not authenticated | Running | Passed | Failed | Not yet executed | Rate limited
    auth_mode: str = "Public API (unauthenticated)"
    rate_limited: bool = False
    rate_limit_remaining: int | None = None
    rate_limit_limit: int | None = None
    rate_limit_reset_utc: str | None = None
    fetched_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    from_cache: bool = False
    workflows: list[dict[str, Any]] = field(default_factory=list)
    latest_runs: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""


@dataclass
class GitHubReleaseStatus:
    """Actual GitHub Releases state retrieved via GitHub REST API (Continuous Delivery)."""

    repo: str
    reachable: bool
    delivery_state: str = "Not yet published"  # Published | Not yet published | Rate limited | Unreachable
    auth_mode: str = "Public API (unauthenticated)"
    rate_limited: bool = False
    rate_limit_remaining: int | None = None
    rate_limit_limit: int | None = None
    rate_limit_reset_utc: str | None = None
    fetched_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    from_cache: bool = False
    latest_release: dict[str, Any] | None = None
    releases: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""


def clear_github_status_cache() -> None:
    """Clear in-process GitHub Actions and GitHub Releases API caches."""
    _GITHUB_STATUS_CACHE.clear()
    _GITHUB_RELEASES_CACHE.clear()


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


def _parse_rate_limit_headers(
    headers: Any,
) -> tuple[int | None, int | None, str | None]:
    """Extract remaining quota, limit, and reset UTC time from GitHub response headers."""
    if not headers:
        return None, None, None

    remaining_raw = headers.get("X-RateLimit-Remaining")
    limit_raw = headers.get("X-RateLimit-Limit")
    reset_raw = headers.get("X-RateLimit-Reset")

    remaining = (
        int(remaining_raw)
        if remaining_raw is not None and str(remaining_raw).isdigit()
        else None
    )
    limit = (
        int(limit_raw) if limit_raw is not None and str(limit_raw).isdigit() else None
    )

    reset_utc: str | None = None
    if reset_raw is not None and str(reset_raw).isdigit():
        reset_utc = datetime.fromtimestamp(int(reset_raw), tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )

    return remaining, limit, reset_utc


def _is_rate_limited(response: requests.Response, remaining: int | None) -> bool:
    """Detect GitHub API primary or secondary rate-limit responses."""
    if response.status_code == 429:
        return True
    if response.status_code == 403:
        if remaining == 0:
            return True
        try:
            body_text = str(response.text or "").lower()
        except Exception:
            body_text = ""
        if "rate limit" in body_text:
            return True
    return False


def fetch_github_actions_status(
    repo: str = GITHUB_REPO,
    timeout: int = 8,
    token: str | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    cache_ttl_seconds: int = GITHUB_CACHE_TTL_SECONDS,
) -> GitHubWorkflowStatus:
    """Query GitHub REST API for actual workflow runs (public or authenticated)."""
    resolved_token = token if token is not None else get_secret("GITHUB_TOKEN")
    auth_mode = (
        "Authenticated (GITHUB_TOKEN)"
        if resolved_token
        else "Public API (unauthenticated)"
    )
    cache_key = f"{repo}|{'auth' if resolved_token else 'public'}"

    now_mono = time.monotonic()
    cached_entry = _GITHUB_STATUS_CACHE.get(cache_key)
    if (
        use_cache
        and not force_refresh
        and cached_entry is not None
        and (now_mono - cached_entry[0]) < cache_ttl_seconds
    ):
        return replace(cached_entry[1], from_cache=True)

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "RodentSense-AI-MLOps",
    }
    if resolved_token:
        headers["Authorization"] = f"Bearer {resolved_token}"

    runs_url = f"https://api.github.com/repos/{repo}/actions/runs?per_page=10"
    workflows_url = f"https://api.github.com/repos/{repo}/actions/workflows"

    try:
        wf_resp = requests.get(
            workflows_url, headers=headers, timeout=timeout, verify=True
        )
        rem, lim, reset_utc = _parse_rate_limit_headers(wf_resp.headers)

        if _is_rate_limited(wf_resp, rem):
            reset_note = f" Resets at {reset_utc}." if reset_utc else ""
            if cached_entry is not None:
                return replace(
                    cached_entry[1],
                    rate_limited=True,
                    rate_limit_remaining=rem,
                    rate_limit_limit=lim,
                    rate_limit_reset_utc=reset_utc,
                    from_cache=True,
                    message=(
                        f"GitHub API rate limit reached ({auth_mode}).{reset_note} "
                        "Showing most recent cached workflow results."
                    ),
                )
            return GitHubWorkflowStatus(
                repo=repo,
                reachable=True,
                authorized=False,
                ci_state="Rate limited",
                auth_mode=auth_mode,
                rate_limited=True,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                message=(
                    f"GitHub API rate limit exceeded ({auth_mode}).{reset_note} "
                    "Retry after reset or set optional read-only GITHUB_TOKEN."
                ),
            )

        if wf_resp.status_code in (401, 403, 404) or wf_resp.status_code >= 400:
            return GitHubWorkflowStatus(
                repo=repo,
                reachable=True,
                authorized=False,
                ci_state="Not authenticated",
                auth_mode=auth_mode,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                message=(
                    f"GitHub API returned HTTP {wf_resp.status_code} ({auth_mode}). "
                    "Confirm repository visibility or token permissions."
                ),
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
        rem2, lim2, reset_utc2 = _parse_rate_limit_headers(runs_resp.headers)
        rem = rem2 if rem2 is not None else rem
        lim = lim2 if lim2 is not None else lim
        reset_utc = reset_utc2 or reset_utc

        if _is_rate_limited(runs_resp, rem):
            reset_note = f" Resets at {reset_utc}." if reset_utc else ""
            return GitHubWorkflowStatus(
                repo=repo,
                reachable=True,
                authorized=False,
                ci_state="Rate limited",
                auth_mode=auth_mode,
                rate_limited=True,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                workflows=workflows,
                message=f"GitHub API rate limit reached while fetching runs.{reset_note}",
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
        quota_note = (
            f" | Rate limit: {rem}/{lim} remaining"
            if rem is not None and lim is not None
            else ""
        )
        msg = (
            f"Connected to GitHub repository '{repo}' via {auth_mode} "
            f"({len(workflows)} workflow(s), {len(latest_runs)} recent run(s)){quota_note}."
        )
        result = GitHubWorkflowStatus(
            repo=repo,
            reachable=True,
            authorized=True,
            ci_state=ci_state,
            auth_mode=auth_mode,
            rate_limited=False,
            rate_limit_remaining=rem,
            rate_limit_limit=lim,
            rate_limit_reset_utc=reset_utc,
            workflows=workflows,
            latest_runs=latest_runs,
            message=msg,
        )
        if use_cache:
            _GITHUB_STATUS_CACHE[cache_key] = (now_mono, result)
        return result
    except requests.RequestException as exc:
        return GitHubWorkflowStatus(
            repo=repo,
            reachable=False,
            authorized=False,
            ci_state="Configured locally",
            auth_mode=auth_mode,
            message=f"Could not reach GitHub API: {exc}",
        )


def fetch_github_releases(
    repo: str = GITHUB_REPO,
    timeout: int = 8,
    token: str | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    cache_ttl_seconds: int = GITHUB_CACHE_TTL_SECONDS,
) -> GitHubReleaseStatus:
    """Query public GitHub Releases API to display actual versioned Continuous Delivery releases."""
    resolved_token = token if token is not None else get_secret("GITHUB_TOKEN")
    auth_mode = (
        "Authenticated (GITHUB_TOKEN)"
        if resolved_token
        else "Public API (unauthenticated)"
    )
    cache_key = f"{repo}|releases|{'auth' if resolved_token else 'public'}"

    now_mono = time.monotonic()
    cached_entry = _GITHUB_RELEASES_CACHE.get(cache_key)
    if (
        use_cache
        and not force_refresh
        and cached_entry is not None
        and (now_mono - cached_entry[0]) < cache_ttl_seconds
    ):
        return replace(cached_entry[1], from_cache=True)

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "RodentSense-AI-MLOps",
    }
    if resolved_token:
        headers["Authorization"] = f"Bearer {resolved_token}"

    url = f"https://api.github.com/repos/{repo}/releases?per_page=10"

    try:
        resp = requests.get(url, headers=headers, timeout=timeout, verify=True)
        rem, lim, reset_utc = _parse_rate_limit_headers(resp.headers)

        if _is_rate_limited(resp, rem):
            reset_note = f" Resets at {reset_utc}." if reset_utc else ""
            if cached_entry is not None:
                return replace(
                    cached_entry[1],
                    rate_limited=True,
                    rate_limit_remaining=rem,
                    rate_limit_limit=lim,
                    rate_limit_reset_utc=reset_utc,
                    from_cache=True,
                    message=f"GitHub Releases API rate limit reached.{reset_note} Showing cached release history.",
                )
            return GitHubReleaseStatus(
                repo=repo,
                reachable=True,
                delivery_state="Rate limited",
                auth_mode=auth_mode,
                rate_limited=True,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                message=f"GitHub Releases API rate limit exceeded ({auth_mode}).{reset_note}",
            )

        if resp.status_code >= 400:
            return GitHubReleaseStatus(
                repo=repo,
                reachable=True,
                delivery_state="Unreachable",
                auth_mode=auth_mode,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                message=f"GitHub Releases API returned HTTP {resp.status_code}.",
            )

        raw_releases = resp.json()
        releases: list[dict[str, Any]] = []
        if isinstance(raw_releases, list):
            for rel in raw_releases:
                if not isinstance(rel, dict) or rel.get("draft"):
                    continue
                assets = [
                    {
                        "name": a.get("name"),
                        "size_bytes": a.get("size"),
                        "download_url": a.get("browser_download_url"),
                    }
                    for a in (rel.get("assets") or [])
                    if isinstance(a, dict)
                ]
                releases.append(
                    {
                        "tag_name": rel.get("tag_name"),
                        "name": rel.get("name") or rel.get("tag_name"),
                        "target_commitish": rel.get("target_commitish"),
                        "published_at": rel.get("published_at") or rel.get("created_at"),
                        "prerelease": bool(rel.get("prerelease", False)),
                        "asset_count": len(assets),
                        "assets": assets,
                        "html_url": rel.get("html_url"),
                    }
                )

        latest = releases[0] if releases else None
        delivery_state = "Published" if latest is not None else "Not yet published"
        msg = (
            f"Latest GitHub Release: {latest['tag_name']} ({len(releases)} total release(s) retained for version recovery)."
            if latest
            else "No GitHub Release has been published yet. Push an approved version tag (e.g., v1.0.0) after CI passes to publish."
        )
        result = GitHubReleaseStatus(
            repo=repo,
            reachable=True,
            delivery_state=delivery_state,
            auth_mode=auth_mode,
            rate_limited=False,
            rate_limit_remaining=rem,
            rate_limit_limit=lim,
            rate_limit_reset_utc=reset_utc,
            latest_release=latest,
            releases=releases,
            message=msg,
        )
        if use_cache:
            _GITHUB_RELEASES_CACHE[cache_key] = (now_mono, result)
        return result
    except requests.RequestException as exc:
        return GitHubReleaseStatus(
            repo=repo,
            reachable=False,
            delivery_state="Unreachable",
            auth_mode=auth_mode,
            message=f"Could not reach GitHub Releases API: {exc}",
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
    """Load, validate, and normalize a Pytest JSON report."""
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

    collectors = data.get("collectors")
    collection_errors = 0
    if isinstance(collectors, list):
        for col in collectors:
            if isinstance(col, dict) and str(col.get("outcome", "")).lower() == "failed":
                collection_errors += 1

    outcome_sum = passed + failed + skipped + errors + xfailed + xpassed
    counts_consistent = (
        total > 0
        and collected > 0
        and outcome_sum == total
        and (total + deselected) == collected
    )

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
