"""Page 6: MLOps & CI/CD — GitHub Actions CI, Smoke Verification & Continuous Delivery Releases."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    GITHUB_REPO,
    GITHUB_WORKFLOW_FILENAME,
    MLFLOW_TRACKING_URI,
)
from services.cicd_status import (
    GITHUB_CACHE_TTL_SECONDS,
    GitHubReleaseStatus,
    GitHubWorkflowStatus,
    clear_github_status_cache,
    fetch_github_actions_status,
    fetch_github_releases,
    list_local_workflows,
    load_local_pytest_report,
)
from services.model_registry import ModelRegistryService
from utils.quality_gates import (
    evaluate_deployment_gate,
    run_all_quality_gates,
)
from views import render_kpi_card

_CI_BADGE_MAP = {
    "Passed": "rs-badge-low",
    "Failed": "rs-badge-danger",
    "Running": "rs-badge-teal",
    "Rate limited": "rs-badge-warn",
    "Not authenticated": "rs-badge-warn",
    "Not yet executed": "rs-badge-neutral",
    "Configured locally": "rs-badge-neutral",
}

_DELIVERY_BADGE_MAP = {
    "Published": "rs-badge-low",
    "Not yet published": "rs-badge-neutral",
    "Rate limited": "rs-badge-warn",
    "Unreachable": "rs-badge-warn",
}


@st.cache_data(ttl=GITHUB_CACHE_TTL_SECONDS, show_spinner=False)
def _cached_github_status(repo: str) -> GitHubWorkflowStatus:
    """Cache public GitHub Actions responses for 60s."""
    return fetch_github_actions_status(repo=repo, use_cache=True)


@st.cache_data(ttl=GITHUB_CACHE_TTL_SECONDS, show_spinner=False)
def _cached_github_releases(repo: str) -> GitHubReleaseStatus:
    """Cache public GitHub Releases responses for 60s."""
    return fetch_github_releases(repo=repo, use_cache=True)


def render_cicd_page() -> None:
    """Render Page 6: MLOps and CI/CD (GitHub Actions CI + Continuous Delivery)."""
    st.markdown(
        """
        <div class="rs-hero">
            <span class="rs-badge rs-badge-teal">GITHUB ACTIONS CI & CONTINUOUS DELIVERY</span>
            <h1>MLOps, Quality Gates & Release Delivery</h1>
            <p>Live verification of local quality gates, Pytest test reports, GitHub Actions CI + Streamlit smoke tests, and versioned GitHub Releases.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, btn_col = st.columns([3.4, 1.0])
    with btn_col:
        refresh = st.button(
            "Run Checks & Refresh", type="primary", use_container_width=True
        )

    if refresh:
        _cached_github_status.clear()
        _cached_github_releases.clear()
        clear_github_status_cache()

    if refresh or "cicd_gate_report" not in st.session_state:
        with st.spinner("Running local quality gates & querying public GitHub CI/Release APIs..."):
            st.session_state["cicd_gate_report"] = run_all_quality_gates(
                allow_missing_artifact=False
            )
            st.session_state["cicd_gh_status"] = _cached_github_status(GITHUB_REPO)
            st.session_state["cicd_gh_releases"] = _cached_github_releases(GITHUB_REPO)
            st.session_state["cicd_mlflow_ok"] = ModelRegistryService().is_mlflow_reachable()

    gate_report = st.session_state["cicd_gate_report"]
    gh_status = st.session_state["cicd_gh_status"]
    gh_releases = st.session_state["cicd_gh_releases"]
    mlflow_ok = st.session_state["cicd_mlflow_ok"]
    local_workflows = list_local_workflows()
    pytest_report = load_local_pytest_report()

    tests_verified_pass = bool(
        pytest_report and pytest_report.get("success", False)
    )
    deploy_gate = evaluate_deployment_gate(
        gate_report=gate_report,
        unit_tests_passed=tests_verified_pass,
        authorized_target_configured=False,
    )

    # Spacious 2 x 2 KPI Grid
    r1 = st.columns(2, gap="medium")
    with r1[0]:
        render_kpi_card(
            "Local MLflow Tracking",
            "Online" if mlflow_ok else "Offline",
            MLFLOW_TRACKING_URI,
        )
    with r1[1]:
        render_kpi_card(
            "Local Quality Gates",
            "PASSED" if gate_report.all_passed else "ATTENTION",
            f"{sum(1 for g in gate_report.gates if g.passed)} / {len(gate_report.gates)} gates passed",
        )

    r2 = st.columns(2, gap="medium")
    with r2[0]:
        ci_display = (
            gh_status.ci_state
            if gh_status.authorized or gh_status.rate_limited
            else (
                "Configured locally"
                if GITHUB_WORKFLOW_FILENAME in local_workflows
                else gh_status.ci_state
            )
        )
        render_kpi_card(
            "GitHub Actions CI Status",
            ci_display,
            f"{GITHUB_REPO} ({gh_status.auth_mode})",
        )
    with r2[1]:
        latest_rel = gh_releases.latest_release
        rel_val = (
            f"Release {latest_rel['tag_name']}"
            if latest_rel
            else gh_releases.delivery_state
        )
        rel_sub = (
            f"Continuous Delivery ({len(gh_releases.releases)} release(s) retained for recovery)"
            if latest_rel
            else "Continuous Delivery (GitHub Releases) — Permanent hosting: Local Only"
        )
        render_kpi_card("Continuous Delivery (Releases)", rel_val, rel_sub)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Explicit Continuous Delivery vs Continuous Deployment Distinction
    st.info(
        "**Continuous Delivery vs Continuous Deployment:** This project implements **GitHub Actions "
        "Continuous Integration & Continuous Delivery (CI/CD)** — every push/PR runs automated linting, "
        "offline unit tests, quality gates, temporary Streamlit `/_stcore/health` + 6-page smoke checks, "
        "and versioned release artifact packaging, while approved version tags (`v*.*.*`) publish "
        "immutable **GitHub Releases** (preserving prior releases for version recovery). "
        "Temporary CI runner smoke checks are **not** permanent hosting; production live SAS scoring "
        "and MLflow governance run locally on `localhost:8501`."
    )

    # 1. Pipeline Architecture
    st.subheader("1. GitHub Actions CI & Continuous Delivery Pipeline (No Docker)")
    pcols = st.columns(5, gap="small")
    pipeline_steps = [
        (
            "Stage 1: Deps & Lint",
            "Python 3.12 checkout, `pip install --no-cache-dir`, `pip check` compatibility, `ruff` linting & structure check.",
        ),
        (
            "Stage 2: Unit Tests & Gates",
            "Offline `pytest -m 'not integration'` + coverage/JSON reports, secret scan, and `utils.quality_gates --ci`.",
        ),
        (
            "Stage 3: Streamlit Smoke",
            "Start temporary Streamlit on runner (`127.0.0.1:8501`), verify `/_stcore/health` HTTP 200 ok + all 6 pages, then stop.",
        ),
        (
            "Stage 4: Release Package",
            "Build clean versioned `.tar.gz` + `SHA256SUMS.txt` + `release_manifest.json` (strictly excluding private/SAS artifacts).",
        ),
        (
            "Stage 5: GitHub Release",
            "Publish immutable GitHub Release on approved `v*.*.*` tag ONLY after Stages 1–4 pass; prior releases kept for recovery.",
        ),
    ]
    for col, (title, desc) in zip(pcols, pipeline_steps, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="rs-step">
                    <div class="rs-step-title">{title}</div>
                    <div class="rs-step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # 2. Local Quality Gates & Automated Test Suite
    col_g, col_t = st.columns([1.2, 1.0], gap="large")

    with col_g:
        st.subheader("2. Live Local Quality Gate Results")
        gate_rows = [
            {
                "Quality Gate": g.name,
                "Status": g.status,
                "Details": g.details,
            }
            for g in gate_report.gates
        ]
        st.dataframe(pd.DataFrame(gate_rows), use_container_width=True, hide_index=True)

    with col_t:
        st.subheader("3. Automated Test Suite Status")
        if pytest_report:
            summary_text = (
                f"**{pytest_report['passed']} passed**, "
                f"**{pytest_report['failed']} failed**, "
                f"**{pytest_report['skipped']} skipped**, "
                f"**{pytest_report['errors']} errors** "
                f"(exit code `{pytest_report['exitcode']}`, {pytest_report['timestamp_utc']})"
            )
            if pytest_report.get("success") or pytest_report.get("offline_unit_success"):
                st.success(f"Latest verified Pytest run: {summary_text}")
            else:
                st.error(f"Latest Pytest run did NOT pass gate: {summary_text}")

            st.caption(
                f"**Execution Scope:** {pytest_report.get('execution_scope_label', 'Unknown')} | "
                f"Live SAS integration passed: `{pytest_report.get('live_integration_passed', 0)}`, "
                f"skipped: `{pytest_report.get('live_integration_skipped', 0)}`."
            )
        else:
            st.info(
                "No valid local Pytest JSON report found. Generate one with: "
                "`python -m pytest tests/ -v --json-report --json-report-file=data/latest_pytest_report.json`"
            )

        st.markdown("#### Remote Hosting Deployment Gate")
        st.warning(
            f"**{deploy_gate.status}:** Continuous Delivery (GitHub Releases) is active via GitHub Actions; "
            "permanent external cloud deployment is intentionally not configured (application runs locally)."
        )

    st.markdown("---")

    # 4. Live GitHub Releases (Continuous Delivery & Version Recovery)
    st.subheader(f"4. GitHub Releases & Version Recovery (`{GITHUB_REPO}`)")
    rel_badge = _DELIVERY_BADGE_MAP.get(gh_releases.delivery_state, "rs-badge-neutral")
    st.markdown(
        f'<span class="rs-badge {rel_badge}">Release Delivery State: {gh_releases.delivery_state}</span>',
        unsafe_allow_html=True,
    )
    if gh_releases.latest_release:
        st.success(gh_releases.message)
        rel_rows = [
            {
                "Version Tag": r["tag_name"],
                "Release Name": r["name"],
                "Target": r["target_commitish"],
                "Published (UTC)": r["published_at"],
                "Assets": r["asset_count"],
                "Release URL": r["html_url"],
            }
            for r in gh_releases.releases
        ]
        st.dataframe(
            pd.DataFrame(rel_rows),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Release URL": st.column_config.LinkColumn(
                    "GitHub Release", display_text="Open Release"
                )
            },
        )
    elif gh_releases.rate_limited:
        st.warning(gh_releases.message)
    else:
        st.info(gh_releases.message)

    st.markdown("---")

    # 5. Live Public GitHub Actions Workflows & Runs
    st.subheader(f"5. GitHub Actions CI/CD Runs (`{GITHUB_REPO}`)")
    badge_cls = _CI_BADGE_MAP.get(gh_status.ci_state, "rs-badge-neutral")
    st.markdown(
        f'<span class="rs-badge {badge_cls}">GitHub CI State: {gh_status.ci_state}</span>',
        unsafe_allow_html=True,
    )

    quota_info = (
        f" | API Quota: `{gh_status.rate_limit_remaining}/{gh_status.rate_limit_limit}`"
        if gh_status.rate_limit_remaining is not None and gh_status.rate_limit_limit is not None
        else ""
    )
    cache_info = " (cached 60s)" if gh_status.from_cache else " (live)"
    st.caption(
        f"Access Mode: `{gh_status.auth_mode}`{quota_info} | "
        f"Last Fetched: `{gh_status.fetched_at_utc}`{cache_info} | "
        f"Local Workflows: {', '.join(local_workflows) if local_workflows else 'None'}"
    )

    if gh_status.rate_limited:
        st.warning(gh_status.message)
    elif gh_status.authorized:
        st.success(gh_status.message)
    else:
        st.warning(gh_status.message)

    if gh_status.workflows:
        st.markdown("#### Active Remote GitHub Workflows")
        st.dataframe(
            pd.DataFrame(gh_status.workflows).rename(
                columns={"name": "Workflow Name", "path": "File Path", "state": "State"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    if gh_status.latest_runs:
        st.markdown("#### Recent GitHub Actions Runs")
        runs_df = pd.DataFrame(
            [
                {
                    "Workflow": r["workflow_name"],
                    "Run #": r["run_number"],
                    "Commit": r["commit_sha"],
                    "Branch": r["branch"],
                    "Trigger": r["event"],
                    "Started (UTC)": r["started_at"],
                    "Completed (UTC)": r["completed_at"],
                    "Status": r["status"],
                    "Conclusion": r["conclusion"],
                    "URL": r["html_url"],
                }
                for r in gh_status.latest_runs
            ]
        )
        st.dataframe(
            runs_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "URL": st.column_config.LinkColumn(
                    "Workflow URL", display_text="Open Run"
                )
            },
        )
    elif gh_status.authorized:
        st.info("Connected to GitHub Actions, but no workflow runs have executed yet.")
