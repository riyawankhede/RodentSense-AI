"""Page 6: MLOps & CI/CD — Pipeline status, quality gates, pytest, and live public GitHub Actions."""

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
    GitHubWorkflowStatus,
    clear_github_status_cache,
    fetch_github_actions_status,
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
            <p>Live verification of local quality gates, Pytest report consistency, MLflow availability, and public GitHub Actions workflow runs.</p>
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
        clear_github_status_cache()

    if refresh or "cicd_gate_report" not in st.session_state:
        with st.spinner("Running local quality gates & querying GitHub Actions API..."):
            st.session_state["cicd_gate_report"] = run_all_quality_gates(
                allow_missing_artifact=False
            )
            st.session_state["cicd_gh_status"] = _cached_github_status(GITHUB_REPO)
            st.session_state["cicd_mlflow_ok"] = ModelRegistryService().is_mlflow_reachable()

    gate_report = st.session_state["cicd_gate_report"]
    gh_status = st.session_state["cicd_gh_status"]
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
            "MLflow Tracking Server",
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
        render_kpi_card(
            "Continuous Deployment",
            "Pending",
            "No remote deployment target approved (no laptop runner)",
        )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # 1. Pipeline Architecture
    st.subheader("1. MLOps CI/CD Pipeline Architecture (No Docker)")
    pcols = st.columns(5, gap="small")
    pipeline_steps = [
        (
            "Stage 1: Env & Lint",
            "Python 3.12 checkout, install dependencies (`--no-cache-dir`), `pip check` compatibility, `ruff` linting & structure check.",
        ),
        (
            "Stage 2: Offline Unit Tests",
            "Execute `pytest -m 'not integration'` with mocked SAS MAS & MLflow clients + coverage & JSON report artifacts.",
        ),
        (
            "Stage 3: Security & Integrity",
            "Credential leakage scan across source files; ASTORE SHA-256 verification where artifact is authorized.",
        ),
        (
            "Stage 4: Quality Gates",
            "Run `python -m utils.quality_gates --ci --pytest-report ...` to block progression on any failure.",
        ),
        (
            "Stage 5: Controlled CD",
            "SAS static validation (`cicd.yml`) preserved; automated Streamlit CD remains Pending until a safe cloud/remote target is selected.",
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
            if pytest_report.get("success"):
                st.success(f"Latest verified Pytest run: {summary_text}")
            else:
                st.error(
                    f"Latest Pytest run did NOT pass strict completeness gate: {summary_text}"
                )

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

        st.markdown("#### Deployment Gate Assessment")
        st.warning(f"**{deploy_gate.status}:** {deploy_gate.details}")

    st.markdown("---")

    # 3. Live Public GitHub Actions Integration
    st.subheader(f"4. GitHub Actions Integration (`{GITHUB_REPO}`)")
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
        "**Architecture Note on Public CI vs Deployment:** GitHub-hosted runners execute offline "
        "unit tests, linting, security scans, and quality gates (`python-ci.yml`) alongside the "
        "preserved SAS static validation workflow (`cicd.yml`). Because this repository is public, "
        "no self-hosted runner is installed on a personal laptop, and Continuous Deployment (CD) "
        "remains explicitly **Pending** until a safe remote deployment target is selected."
    )
