"""Page 3: CI/CD & Deployment — GitHub Actions CI and Streamlit Cloud CD status."""

from __future__ import annotations

import html

import streamlit as st

from config import (
    DEPLOYMENT_PLATFORM,
    GITHUB_ACTIONS_URL,
    GITHUB_REPO,
    GITHUB_REPO_URL,
    PRODUCTION_BRANCH,
)
from services.cicd_status import (
    GITHUB_CACHE_TTL_SECONDS,
    GitHubBranchStatus,
    GitHubRunJobsStatus,
    GitHubWorkflowStatus,
    clear_github_status_cache,
    evaluate_deployment_verification,
    fetch_branch_head,
    fetch_github_actions_status,
    fetch_workflow_run_jobs,
    get_running_build_info,
    map_pipeline_jobs,
    select_primary_workflow_run,
)
from views import render_kpi_card, render_page_header, status_badge_html


@st.cache_data(ttl=GITHUB_CACHE_TTL_SECONDS, show_spinner=False)
def _cached_github_status(repo: str) -> GitHubWorkflowStatus:
    return fetch_github_actions_status(repo=repo, use_cache=True)


@st.cache_data(ttl=GITHUB_CACHE_TTL_SECONDS, show_spinner=False)
def _cached_run_jobs(repo: str, run_id: int, run_status: str) -> GitHubRunJobsStatus:
    return fetch_workflow_run_jobs(
        run_id=run_id, repo=repo, run_status=run_status, use_cache=True
    )


@st.cache_data(ttl=GITHUB_CACHE_TTL_SECONDS, show_spinner=False)
def _cached_branch_head(repo: str, branch: str) -> GitHubBranchStatus:
    return fetch_branch_head(branch=branch, repo=repo, use_cache=True)


def render_cicd_page() -> None:
    """Render Page 3: CI/CD & Deployment."""
    head_col, btn_col = st.columns([3.5, 1.0], vertical_alignment="bottom")
    with head_col:
        render_page_header(
            "CI/CD & Deployment",
            f"Continuous Integration & Continuous Deployment status for `{GITHUB_REPO}`.",
        )
    with btn_col:
        refresh = st.button("Refresh Status", type="primary", use_container_width=True)

    if refresh:
        _cached_github_status.clear()
        _cached_run_jobs.clear()
        _cached_branch_head.clear()
        clear_github_status_cache()

    with st.spinner("Fetching live GitHub Actions & production branch status..."):
        gh_status = _cached_github_status(GITHUB_REPO)
        prod_branch = _cached_branch_head(GITHUB_REPO, PRODUCTION_BRANCH)
        latest_run = select_primary_workflow_run(gh_status.latest_runs)
        jobs_status: GitHubRunJobsStatus | None = None
        if latest_run and latest_run.get("id"):
            jobs_status = _cached_run_jobs(
                GITHUB_REPO,
                int(latest_run["id"]),
                str(latest_run.get("status") or "completed"),
            )

    build = get_running_build_info()
    verification = evaluate_deployment_verification(build, prod_branch)

    if gh_status.rate_limited or not gh_status.reachable or not gh_status.authorized:
        st.warning(gh_status.message)

    # 1. Pipeline Summary
    st.subheader("Pipeline Summary")
    if latest_run:
        run_status_label = str(latest_run.get("normalized_status") or gh_status.ci_state)
        st.markdown(
            f"""
            <div class="rs-card">
                <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.75rem; margin-bottom:0.6rem;">
                    <div>
                        <span class="rs-kpi-label">Latest CI Workflow</span><br/>
                        <strong style="color:#F8FAFC;">{html.escape(str(latest_run.get('workflow_name') or 'CI & Continuous Deployment'))}</strong>
                        <span style="color:#94A3B8;"> &bull; Run #{html.escape(str(latest_run.get('run_number', 'N/A')))}</span>
                    </div>
                    <div>{status_badge_html(run_status_label)}</div>
                </div>
                <p><strong>Branch:</strong> <code>{html.escape(str(latest_run.get('branch') or 'N/A'))}</code> &nbsp;|&nbsp;
                   <strong>Commit SHA:</strong> <code>{html.escape(str(latest_run.get('commit_sha') or 'N/A'))}</code> &nbsp;|&nbsp;
                   <strong>Execution Time:</strong> {html.escape(str(latest_run.get('execution_time') or 'N/A'))}</p>
                <p><strong>Commit Message:</strong> {html.escape(str(latest_run.get('commit_message') or 'N/A'))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="rs-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <strong>Latest CI Workflow</strong>
                    {status_badge_html(gh_status.ci_state)}
                </div>
                <p style="margin-top:0.45rem;">No GitHub Actions workflow run data is currently available.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 2. Pipeline Execution (3 Jobs)
    st.subheader("Pipeline Execution")
    if jobs_status and jobs_status.jobs:
        if jobs_status.rate_limited:
            st.warning(jobs_status.message)
        job_cards = jobs_status.jobs
    else:
        job_cards = map_pipeline_jobs([], api_available=False)

    jcols = st.columns(3, gap="medium")
    for idx, (col, job) in enumerate(zip(jcols, job_cards, strict=True), start=1):
        with col:
            st.markdown(
                f"""
                <div class="rs-step">
                    <div class="rs-step-title">{idx}. {html.escape(str(job['job_name']))}</div>
                    <div style="margin:0.45rem 0;">{status_badge_html(str(job['status']))}</div>
                    <div class="rs-step-desc">Duration: {html.escape(str(job['duration']))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 3. Deployment Information
    st.subheader("Deployment Information")
    d1, d2, d3 = st.columns(3, gap="medium")
    with d1:
        render_kpi_card(
            "Hosting Platform",
            DEPLOYMENT_PLATFORM,
            f"Production Branch: {PRODUCTION_BRANCH} ({build['runtime_environment']})",
        )
    with d2:
        running_sha_text = (
            f"Verified Commit: {build['commit_sha']}"
            if build["commit_sha"]
            else "Running Commit: Unverified"
        )
        render_kpi_card(
            "Running App Version",
            build["display_version"],
            running_sha_text,
        )
    with d3:
        if prod_branch.reachable and prod_branch.commit_sha:
            prod_val = prod_branch.commit_sha
            prod_sub = prod_branch.commit_message or f"Branch: {PRODUCTION_BRANCH}"
        else:
            prod_val = "Unavailable"
            prod_sub = prod_branch.message or f"Branch: {PRODUCTION_BRANCH}"
        render_kpi_card(
            f"Latest Production Commit ({PRODUCTION_BRANCH})",
            prod_val,
            prod_sub,
        )

    st.markdown(
        f"""
        <div class="rs-card">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.45rem;">
                <strong>Deployment Verification Status</strong>
                {status_badge_html(verification['status'])}
            </div>
            <p>{html.escape(verification['details'])}</p>
            <p style="font-size:0.84rem; color:#94A3B8; margin-top:0.4rem;">
                CI validation, production branch promotion (<code>develop</code> &rarr; <code>{html.escape(PRODUCTION_BRANCH)}</code>),
                and Streamlit Community Cloud rebuilds are separate stages. A passing GitHub Actions promotion updates
                <code>{html.escape(PRODUCTION_BRANCH)}</code>; Streamlit Cloud independently detects and redeploys from that branch.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action Links
    if build.get("live_app_url"):
        l1, l2, l3 = st.columns(3, gap="small")
        with l1:
            st.link_button("Open GitHub Actions", GITHUB_ACTIONS_URL, use_container_width=True)
        with l2:
            st.link_button("Open GitHub Repository", GITHUB_REPO_URL, use_container_width=True)
        with l3:
            st.link_button("Open Live Application", str(build["live_app_url"]), use_container_width=True)
    else:
        l1, l2 = st.columns(2, gap="small")
        with l1:
            st.link_button("Open GitHub Actions", GITHUB_ACTIONS_URL, use_container_width=True)
        with l2:
            st.link_button("Open GitHub Repository", GITHUB_REPO_URL, use_container_width=True)
        st.caption(
            "Live Application link not configured (set `LIVE_APP_URL` in Streamlit secrets or environment variables to display it)."
        )

    quota_note = (
        f" | Quota: {gh_status.rate_limit_remaining}/{gh_status.rate_limit_limit}"
        if gh_status.rate_limit_remaining is not None and gh_status.rate_limit_limit is not None
        else ""
    )
    st.caption(
        f"GitHub API: {gh_status.auth_mode}{quota_note} | Fetched: {gh_status.fetched_at_utc}"
    )
