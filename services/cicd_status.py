"""CI/CD, GitHub Actions, production branch, build metadata, and test report service.

Supports unauthenticated public GitHub REST API requests (with 60s TTL caching
and explicit HTTP 403/429 rate-limit handling) as well as optional `GITHUB_TOKEN`
for higher rate limits. Never hardcodes tokens or fabricates CI/deployment results.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from config import (
    APP_DISPLAY_VERSION,
    BASE_DIR,
    DEPLOYMENT_PLATFORM,
    GITHUB_REPO,
    GITHUB_WORKFLOW_FILENAME,
    LIVE_APP_URL,
    PRODUCTION_BRANCH,
    PYTEST_REPORT_PATH,
    get_secret,
)

GITHUB_CACHE_TTL_SECONDS = 60
_GITHUB_STATUS_CACHE: dict[str, tuple[float, GitHubWorkflowStatus]] = {}
_GITHUB_JOBS_CACHE: dict[str, tuple[float, GitHubRunJobsStatus]] = {}
_GITHUB_BRANCH_CACHE: dict[str, tuple[float, GitHubBranchStatus]] = {}

PIPELINE_JOBS: list[tuple[str, tuple[str, ...]]] = [
    ("CI & Quality Gates", ("quality gates", "ci-and-quality-gates", "python 3.12 ci")),
    ("Streamlit Smoke Testing", ("smoke", "streamlit")),
    ("Automatic Production Promotion", ("promotion", "promote")),
]


@dataclass
class GitHubWorkflowStatus:
    """Actual GitHub Actions workflow state retrieved via GitHub REST API."""

    repo: str
    reachable: bool
    authorized: bool
    ci_state: str = "Unavailable"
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
class GitHubRunJobsStatus:
    """Actual per-job execution state for a specific GitHub Actions workflow run."""

    repo: str
    run_id: int
    reachable: bool
    rate_limited: bool = False
    rate_limit_remaining: int | None = None
    rate_limit_limit: int | None = None
    rate_limit_reset_utc: str | None = None
    from_cache: bool = False
    jobs: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""


@dataclass
class GitHubBranchStatus:
    """Actual latest commit state for a GitHub branch (e.g., production `main`)."""

    repo: str
    branch: str
    reachable: bool
    rate_limited: bool = False
    rate_limit_remaining: int | None = None
    rate_limit_limit: int | None = None
    rate_limit_reset_utc: str | None = None
    from_cache: bool = False
    commit_sha: str | None = None
    commit_sha_full: str | None = None
    commit_message: str | None = None
    commit_date_utc: str | None = None
    protected: bool | None = None
    html_url: str | None = None
    message: str = ""


def clear_github_status_cache() -> None:
    """Clear in-process GitHub Actions, Jobs, and Branch API caches."""
    _GITHUB_STATUS_CACHE.clear()
    _GITHUB_JOBS_CACHE.clear()
    _GITHUB_BRANCH_CACHE.clear()


def list_local_workflows(base_dir: Path = BASE_DIR) -> list[str]:
    """Return filenames of GitHub Actions workflows present locally."""
    wf_dir = base_dir / ".github" / "workflows"
    if not wf_dir.is_dir():
        return []
    return sorted(
        p.name for p in wf_dir.iterdir() if p.is_file() and p.suffix in (".yml", ".yaml")
    )


def _format_duration(started_at: str | None, completed_at: str | None) -> str:
    """Compute a human-readable execution duration from two ISO-8601 UTC timestamps."""
    if not started_at or not completed_at:
        return "In progress"
    try:
        t0 = datetime.fromisoformat(str(started_at).replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(str(completed_at).replace("Z", "+00:00"))
        secs = max(0, int((t1 - t0).total_seconds()))
        mins, rem = divmod(secs, 60)
        return f"{mins}m {rem}s" if mins else f"{rem}s"
    except ValueError:
        return "N/A"


def normalize_job_status(status: str | None, conclusion: str | None) -> str:
    """Normalize GitHub Actions run/job status & conclusion to a clear UI state."""
    st_val = str(status or "").strip().lower()
    conc_val = str(conclusion or "").strip().lower()

    if st_val in ("queued", "waiting", "pending", "requested"):
        return "Queued"
    if st_val == "in_progress":
        return "Running"
    if st_val == "completed" or conc_val:
        if conc_val == "success":
            return "Passed"
        if conc_val in ("skipped", "neutral"):
            return "Skipped"
        if conc_val in ("failure", "timed_out", "cancelled", "action_required"):
            return "Failed"
    return "Unavailable"


def _derive_ci_state(latest_runs: list[dict[str, Any]]) -> str:
    """Map latest GitHub Actions run status/conclusion to normalized UI state."""
    if not latest_runs:
        return "Unavailable"
    latest = latest_runs[0]
    return normalize_job_status(latest.get("status"), latest.get("conclusion"))


def select_primary_workflow_run(
    latest_runs: list[dict[str, Any]],
    workflow_filename: str = GITHUB_WORKFLOW_FILENAME,
) -> dict[str, Any] | None:
    """Select the most recent run for the primary Python CI/CD workflow."""
    if not latest_runs:
        return None
    target = workflow_filename.lower()
    for run in latest_runs:
        wf_path = str(run.get("workflow_path") or "").lower()
        wf_name = str(run.get("workflow_name") or "").lower()
        if (
            wf_path.endswith(target)
            or "python ci" in wf_name
            or "ci & continuous deployment" in wf_name
        ):
            return run
    return latest_runs[0]


def map_pipeline_jobs(
    raw_jobs: list[dict[str, Any]],
    *,
    run_status: str = "completed",
    api_available: bool = True,
) -> list[dict[str, Any]]:
    """Map actual GitHub Actions run jobs onto the three canonical CI/CD stages."""
    if not api_available:
        return [
            {
                "job_name": display_name,
                "github_name": display_name,
                "status": "Unavailable",
                "duration": "—",
                "html_url": None,
            }
            for display_name, _ in PIPELINE_JOBS
        ]

    mapped: list[dict[str, Any]] = []
    run_state = normalize_job_status(run_status, None)

    for display_name, markers in PIPELINE_JOBS:
        matched = next(
            (
                job
                for job in raw_jobs
                if any(m in str(job.get("name") or "").lower() for m in markers)
            ),
            None,
        )
        if matched is not None:
            norm = normalize_job_status(matched.get("status"), matched.get("conclusion"))
            duration = (
                _format_duration(matched.get("started_at"), matched.get("completed_at"))
                if norm in ("Passed", "Failed")
                else ("In progress" if norm == "Running" else "—")
            )
            mapped.append(
                {
                    "job_name": display_name,
                    "github_name": matched.get("name") or display_name,
                    "status": norm,
                    "duration": duration,
                    "html_url": matched.get("html_url"),
                }
            )
        else:
            if run_state in ("Running", "Queued"):
                fallback_status = "Queued"
            elif run_status == "completed":
                fallback_status = "Skipped"
            else:
                fallback_status = "Unavailable"
            mapped.append(
                {
                    "job_name": display_name,
                    "github_name": display_name,
                    "status": fallback_status,
                    "duration": "—",
                    "html_url": None,
                }
            )
    return mapped


def get_running_build_info(base_dir: Path = BASE_DIR) -> dict[str, Any]:
    """Return honest running build metadata separating display version from Git SHA."""
    commit_full: str | None = None
    commit_source = "Unverified (manual display version only)"

    for env_key in (
        "APP_BUILD_SHA",
        "STREAMLIT_GIT_COMMIT_SHA",
        "GITHUB_SHA",
        "SOURCE_VERSION",
    ):
        val = (os.getenv(env_key) or "").strip()
        if val:
            commit_full = val
            commit_source = f"Environment ({env_key})"
            break

    if not commit_full:
        try:
            proc = subprocess.run(
                ["git", "-C", str(base_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            sha = (proc.stdout or "").strip()
            if proc.returncode == 0 and len(sha) >= 7:
                commit_full = sha
                commit_source = "Verified Git HEAD"
        except (OSError, subprocess.SubprocessError):
            pass

    is_streamlit_cloud = (
        bool(os.getenv("STREAMLIT_SHARING_MODE"))
        or bool(os.getenv("STREAMLIT_CLOUD"))
        or "/mount/src" in str(base_dir).replace("\\", "/")
    )

    live_url = (get_secret("LIVE_APP_URL") or LIVE_APP_URL or "").strip() or None

    return {
        "display_version": APP_DISPLAY_VERSION,
        "commit_sha": commit_full[:8] if commit_full else None,
        "commit_sha_full": commit_full,
        "commit_source": commit_source,
        "hosting_platform": DEPLOYMENT_PLATFORM,
        "production_branch": PRODUCTION_BRANCH,
        "live_app_url": live_url,
        "runtime_environment": (
            "Streamlit Community Cloud" if is_streamlit_cloud else "Local Runtime"
        ),
    }


def evaluate_deployment_verification(
    build_info: dict[str, Any],
    prod_branch: GitHubBranchStatus | None,
) -> dict[str, str]:
    """Honestly compare running application commit against latest production commit."""
    running_sha = build_info.get("commit_sha")
    running_full = str(build_info.get("commit_sha_full") or "")
    branch_name = (prod_branch.branch if prod_branch else PRODUCTION_BRANCH)

    if not running_sha:
        return {
            "status": "Unverified",
            "details": (
                "Running application commit SHA cannot be verified in this runtime; "
                "display version is manually configured."
            ),
        }

    if prod_branch is None or not prod_branch.reachable or not prod_branch.commit_sha:
        return {
            "status": "Unavailable",
            "details": (
                f"Unable to retrieve latest `{branch_name}` commit from GitHub for verification."
            ),
        }

    prod_full = str(prod_branch.commit_sha_full or prod_branch.commit_sha)
    matches = (
        (running_full and prod_full and (running_full.startswith(prod_full) or prod_full.startswith(running_full)))
        or running_sha == prod_branch.commit_sha
    )
    if matches:
        return {
            "status": "Verified",
            "details": (
                f"Running commit `{running_sha}` matches latest `{branch_name}` commit "
                f"({build_info.get('runtime_environment', 'Runtime')})."
            ),
        }

    return {
        "status": "Out of Sync",
        "details": (
            f"Running commit `{running_sha}` differs from latest `{branch_name}` commit "
            f"`{prod_branch.commit_sha}` (deployment may be pending or running another branch)."
        ),
    }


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


def _github_headers(resolved_token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "RodentSense-AI-MLOps",
    }
    if resolved_token:
        headers["Authorization"] = f"Bearer {resolved_token}"
    return headers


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

    headers = _github_headers(resolved_token)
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
                ci_state="Unavailable",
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
                head_commit = r.get("head_commit") if isinstance(r.get("head_commit"), dict) else {}
                raw_msg = str(head_commit.get("message") or r.get("display_title") or "")
                commit_msg = raw_msg.splitlines()[0].strip() if raw_msg.strip() else "N/A"
                status = str(r.get("status") or "unknown")
                started_at = r.get("run_started_at") or r.get("created_at")
                completed_at = r.get("updated_at") if status == "completed" else "In progress"
                duration = (
                    _format_duration(started_at, r.get("updated_at"))
                    if status == "completed"
                    else "In progress"
                )
                latest_runs.append(
                    {
                        "id": r.get("id"),
                        "workflow_name": r.get("name"),
                        "workflow_path": r.get("path"),
                        "run_number": r.get("run_number"),
                        "commit_sha": head_sha[:8] if head_sha else "N/A",
                        "commit_sha_full": head_sha,
                        "commit_message": commit_msg,
                        "branch": r.get("head_branch"),
                        "event": r.get("event"),
                        "started_at": started_at,
                        "completed_at": completed_at,
                        "execution_time": duration,
                        "status": status,
                        "conclusion": r.get("conclusion") or "in_progress",
                        "normalized_status": normalize_job_status(status, r.get("conclusion")),
                        "html_url": r.get("html_url"),
                    }
                )

        primary = select_primary_workflow_run(latest_runs)
        ci_state = _derive_ci_state([primary] if primary else latest_runs)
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
            ci_state="Unavailable",
            auth_mode=auth_mode,
            message=f"Could not reach GitHub API: {exc}",
        )


def fetch_workflow_run_jobs(
    run_id: int,
    repo: str = GITHUB_REPO,
    run_status: str = "completed",
    timeout: int = 8,
    token: str | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    cache_ttl_seconds: int = GITHUB_CACHE_TTL_SECONDS,
) -> GitHubRunJobsStatus:
    """Query GitHub REST API for actual job statuses of a workflow run."""
    resolved_token = token if token is not None else get_secret("GITHUB_TOKEN")
    cache_key = f"{repo}|jobs|{run_id}|{'auth' if resolved_token else 'public'}"

    now_mono = time.monotonic()
    cached_entry = _GITHUB_JOBS_CACHE.get(cache_key)
    if (
        use_cache
        and not force_refresh
        and cached_entry is not None
        and (now_mono - cached_entry[0]) < cache_ttl_seconds
    ):
        return replace(cached_entry[1], from_cache=True)

    headers = _github_headers(resolved_token)
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs?per_page=20"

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
                    message=f"GitHub Jobs API rate limit reached.{reset_note} Showing cached jobs.",
                )
            return GitHubRunJobsStatus(
                repo=repo,
                run_id=run_id,
                reachable=True,
                rate_limited=True,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                jobs=map_pipeline_jobs([], api_available=False),
                message=f"GitHub Jobs API rate limit exceeded.{reset_note}",
            )

        if resp.status_code >= 400:
            return GitHubRunJobsStatus(
                repo=repo,
                run_id=run_id,
                reachable=True,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                jobs=map_pipeline_jobs([], api_available=False),
                message=f"GitHub Jobs API returned HTTP {resp.status_code}.",
            )

        raw_jobs = resp.json().get("jobs", [])
        mapped_jobs = map_pipeline_jobs(raw_jobs, run_status=run_status, api_available=True)
        result = GitHubRunJobsStatus(
            repo=repo,
            run_id=run_id,
            reachable=True,
            rate_limit_remaining=rem,
            rate_limit_limit=lim,
            rate_limit_reset_utc=reset_utc,
            jobs=mapped_jobs,
            message=f"Loaded {len(raw_jobs)} GitHub Actions job(s) for run {run_id}.",
        )
        if use_cache:
            _GITHUB_JOBS_CACHE[cache_key] = (now_mono, result)
        return result
    except requests.RequestException as exc:
        return GitHubRunJobsStatus(
            repo=repo,
            run_id=run_id,
            reachable=False,
            jobs=map_pipeline_jobs([], api_available=False),
            message=f"Could not reach GitHub Jobs API: {exc}",
        )


def fetch_branch_head(
    branch: str = PRODUCTION_BRANCH,
    repo: str = GITHUB_REPO,
    timeout: int = 8,
    token: str | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    cache_ttl_seconds: int = GITHUB_CACHE_TTL_SECONDS,
) -> GitHubBranchStatus:
    """Query GitHub REST API for the latest commit on a repository branch."""
    resolved_token = token if token is not None else get_secret("GITHUB_TOKEN")
    cache_key = f"{repo}|branch|{branch}|{'auth' if resolved_token else 'public'}"

    now_mono = time.monotonic()
    cached_entry = _GITHUB_BRANCH_CACHE.get(cache_key)
    if (
        use_cache
        and not force_refresh
        and cached_entry is not None
        and (now_mono - cached_entry[0]) < cache_ttl_seconds
    ):
        return replace(cached_entry[1], from_cache=True)

    headers = _github_headers(resolved_token)
    url = f"https://api.github.com/repos/{repo}/branches/{branch}"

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
                    message=f"GitHub Branch API rate limit reached.{reset_note} Showing cached branch head.",
                )
            return GitHubBranchStatus(
                repo=repo,
                branch=branch,
                reachable=True,
                rate_limited=True,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                message=f"GitHub Branch API rate limit exceeded.{reset_note}",
            )

        if resp.status_code >= 400:
            return GitHubBranchStatus(
                repo=repo,
                branch=branch,
                reachable=False,
                rate_limit_remaining=rem,
                rate_limit_limit=lim,
                rate_limit_reset_utc=reset_utc,
                message=f"GitHub Branch API returned HTTP {resp.status_code} for branch '{branch}'.",
            )

        data = resp.json()
        commit_obj = data.get("commit") if isinstance(data.get("commit"), dict) else {}
        commit_meta = commit_obj.get("commit") if isinstance(commit_obj.get("commit"), dict) else {}
        committer = commit_meta.get("committer") if isinstance(commit_meta.get("committer"), dict) else {}
        sha_full = str(commit_obj.get("sha") or "")
        raw_msg = str(commit_meta.get("message") or "")
        first_line = raw_msg.splitlines()[0].strip() if raw_msg.strip() else "N/A"

        result = GitHubBranchStatus(
            repo=repo,
            branch=branch,
            reachable=True,
            rate_limit_remaining=rem,
            rate_limit_limit=lim,
            rate_limit_reset_utc=reset_utc,
            commit_sha=sha_full[:8] if sha_full else None,
            commit_sha_full=sha_full or None,
            commit_message=first_line,
            commit_date_utc=committer.get("date"),
            protected=bool(data.get("protected", False)),
            html_url=commit_obj.get("html_url"),
            message=f"Loaded latest commit for branch '{branch}'.",
        )
        if use_cache:
            _GITHUB_BRANCH_CACHE[cache_key] = (now_mono, result)
        return result
    except requests.RequestException as exc:
        return GitHubBranchStatus(
            repo=repo,
            branch=branch,
            reachable=False,
            message=f"Could not reach GitHub Branch API: {exc}",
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
