"""Page 6: MLOps & CI/CD — Pipeline status, quality gates, Render deployment, and public GitHub Actions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    GITHUB_REPO,
    GITHUB_WORKFLOW_FILENAME,
    MLFLOW_TRACKING_URI,
    get_runtime_deployment_info,
)
from services.cicd_status import (
    GITHUB_CACHE_TTL_SECONDS,
    GitHubWorkflowStatus,
    clear_github_status_cache,
    fetch_github_actions_status,
    list_local_workflows,
    load_local_pytest_report,
    probe_deployment_health,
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


@st.cache_data(ttl=GITHUB_CACHE_TTL_SECONDS, show_spinner=False)
def _cached_github_status(repo: str) -> GitHubWorkflowStatus:
    """Cache public GitHub API responses for 60s to respect unauthenticated rate limits."""
    return fetch_github_actions_status(repo=repo, use_cache=True)


def render_cicd_page() -> None:
    """Render Page 6: MLOps and CI/CD."""
    st.markdown(
        """
        <div class="rs-hero">
            <span class="rs-badge rs-badge-teal">AUTOMATED MLOPS PIPELINE</span>
            <h1>MLOps, Quality Gates & CI/CD Status</h1>
            <p>Live verification of quality gates, Pytest reports, Render Native Python deployment identity, health checks, and public GitHub Actions CI/CD runs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    deploy_info = get_runtime_deployment_info()
    hosted = deploy_info["is_hosted_cloud"]

    _, btn_col = st.columns([3.4, 1.0])
    with btn_col:
        refresh = st.button(
            "Run Checks & Refresh", type="primary", use_container_width=True
        )

    if refresh:
        _cached_github_status.clear()
        clear_github_status_cache()

    if refresh or "cicd_gate_report" not in st.session_state:
        with st.spinner("Running quality gates, querying GitHub Actions & checking deployment status..."):
            st.session_state["cicd_gate_report"] = run_all_quality_gates(
                allow_missing_artifact=hosted
            )
            st.session_state["cicd_gh_status"] = _cached_github_status(GITHUB_REPO)
            st.session_state["cicd_mlflow_ok"] = (
                False if hosted else ModelRegistryService().is_mlflow_reachable()
            )
            st.session_state["cicd_health_probe"] = probe_deployment_health(
                deploy_info.get("external_url")
            )

    gate_report = st.session_state["cicd_gate_report"]
    gh_status = st.session_state["cicd_gh_status"]
    mlflow_ok = st.session_state["cicd_mlflow_ok"]
    health_probe = st.session_state.get(
        "cicd_health_probe",
        probe_deployment_health(deploy_info.get("external_url")),
    )
    local_workflows = list_local_workflows()
    pytest_report = load_local_pytest_report()

    tests_verified_pass = bool(
        pytest_report and pytest_report.get("success", False)
    )
    render_configured = bool(deploy_info.get("external_url"))
    deploy_gate = evaluate_deployment_gate(
        gate_report=gate_report,
        unit_tests_passed=tests_verified_pass or (hosted and gh_status.ci_state == "Passed"),
        authorized_target_configured=render_configured,
    )

    # Spacious 2 x 2 KPI Grid
    r1 = st.columns(2, gap="medium")
    with r1[0]:
        render_kpi_card(
            "Runtime Environment",
            "Render Cloud" if hosted else ("MLflow Online" if mlflow_ok else "Local Workstation"),
            (
                f"Native Python Free Tier | Commit {deploy_info['deployed_commit_short'] or 'N/A'}"
                if hosted
                else f"Local MLflow ({MLFLOW_TRACKING_URI}): {'Online' if mlflow_ok else 'Offline'}"
            ),
        )
    with r1[1]:
        render_kpi_card(
            "Quality Gates",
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
        if hosted and deploy_info.get("deployed_commit_short"):
            cd_val = f"LIVE ({deploy_info['deployed_commit_short']})"
            cd_sub = f"Render Native Python | Health: {health_probe['status_label']}"
        elif render_configured and health_probe.get("healthy"):
            cd_val = "LIVE (Verified)"
            cd_sub = f"{deploy_info['external_url']} ({health_probe['status_label']})"
        else:
            cd_val = "Pending Render Secrets"
            cd_sub = "CI-gated Render workflow ready (`autoDeploy: false`)"
        render_kpi_card("Render Continuous Deployment", cd_val, cd_sub)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # 1. Pipeline Architecture
    st.subheader("1. MLOps CI/CD Pipeline Architecture (Render Native Python — No Docker)")
    pcols = st.columns(5, gap="small")
    pipeline_steps = [
        (
            "Stage 1: Env & Lint",
            "Python 3.12 checkout, install dependencies (`--no-cache-dir`), `pip check`, `ruff` linting & project structure check.",
        ),
        (
            "Stage 2: Offline Unit Tests",
            "Execute `pytest -m 'not integration'` with mocked SAS MAS, MLflow & Render clients + coverage & JSON report artifacts.",
        ),
        (
            "Stage 3: Security & Gates",
            "Scan source files for leaked secrets, verify ASTORE checksum where present, and enforce `utils.quality_gates --ci`.",
        ),
        (
            "Stage 4: CI-Gated Render Deploy",
            "Only after CI passes on `main`, trigger commit-pinned Render deploy via REST API (`autoDeploy: false`, no Docker).",
        ),
        (
            "Stage 5: Health & Rollback",
            "Verify deployed commit SHA + `/_stcore/health` HTTP 200; automatically roll back via Render API if unhealthy.",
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

    # 2. Live Deployment Identity & Health Status
    st.subheader("2. Actual Application Deployment Status")
    dep_rows = [
        {"Field": "Runtime Mode", "Value": deploy_info["environment_label"]},
        {"Field": "Hosting Plan", "Value": deploy_info["instance_plan"]},
        {
            "Field": "Public Render URL",
            "Value": deploy_info["external_url"] or "Not configured in this environment",
        },
        {
            "Field": "Deployed Commit SHA",
            "Value": deploy_info["deployed_commit_sha"] or "Local working tree (not running on Render)",
        },
        {"Field": "Listening Port", "Value": str(deploy_info["port"])},
        {
            "Field": "Health Check Endpoint",
            "Value": health_probe.get("health_url") or "/_stcore/health (configure RENDER_SERVICE_URL)",
        },
        {
            "Field": "Live Health Check Result",
            "Value": f"{health_probe['status_label']} — {health_probe['details']}",
        },
        {
            "Field": "Unconditional Auto-Deploy",
            "Value": "Disabled (`autoDeploy: false` — deployments strictly gated by GitHub Actions CI)",
        },
        {
            "Field": "Rollback Mechanism",
            "Value": "Render REST API `/rollback` (auto-triggered on failed health check + manual `rollback-render.yml`; Free tier retains last 2 deploys)",
        },
    ]
    st.dataframe(pd.DataFrame(dep_rows), use_container_width=True, hide_index=True)

    st.markdown("---")

    # 3. Quality Gates & Automated Test Suite
    col_g, col_t = st.columns([1.2, 1.0], gap="large")

    with col_g:
        st.subheader("3. Quality Gate Results")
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
        st.subheader("4. Automated Test Suite Status")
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
        elif hosted:
            st.info(
                "Local Pytest JSON reports are excluded from Git. See live GitHub Actions CI "
                "workflow runs below for verified remote test execution on every commit."
            )
        else:
            st.info(
                "No valid local Pytest JSON report found. Generate one with: "
                "`python -m pytest tests/ -v --json-report --json-report-file=data/latest_pytest_report.json`"
            )

        st.markdown("#### Deployment Gate Assessment")
        if deploy_gate.passed:
            st.success(f"**{deploy_gate.status}:** {deploy_gate.details}")
        else:
            st.warning(f"**{deploy_gate.status}:** {deploy_gate.details}")

    st.markdown("---")

    # 5. Live Public GitHub Actions Integration
    st.subheader(f"5. GitHub Actions CI/CD Workflows (`{GITHUB_REPO}`)")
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

    st.info(
        "**Security Boundary:** Local MLflow (`127.0.0.1:5001`), the `.astore` binary, "
        "confidential ZIP frequency mapping, and interactive SAS CLI OAuth tokens are never "
        "exposed to Render or public GitHub. No self-hosted runner is installed on a personal laptop."
    )
