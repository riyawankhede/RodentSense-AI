"""Page 1: Project Overview — Minimal summary, build version, and architecture."""

from __future__ import annotations

import html

import streamlit as st

from config import (
    APP_TITLE,
    CHAMPION_ALGORITHM,
    DEPLOYMENT_DEMO_LABEL,
    DEPLOYMENT_PLATFORM,
    OPERATIONAL_THRESHOLD,
    SAS_MODEL_VERSION,
)
from services.cicd_status import get_running_build_info
from views import render_kpi_card, render_page_header


def render_overview_page() -> None:
    """Render Page 1: Project Overview."""
    render_page_header(
        APP_TITLE,
        "Urban rodent infestation risk prediction powered by SAS Viya, MLflow, GitHub Actions CI/CD, and Streamlit Community Cloud.",
    )

    # Visible deployment demonstration banner (edit DEPLOYMENT_DEMO_LABEL in config.py for live CD demos)
    st.markdown(
        f'<div class="rs-demo-banner">{html.escape(DEPLOYMENT_DEMO_LABEL)}</div>',
        unsafe_allow_html=True,
    )

    build = get_running_build_info()
    commit_text = (
        f"Verified Commit: {build['commit_sha']} ({build['commit_source']})"
        if build["commit_sha"]
        else f"Commit SHA: {build['commit_source']}"
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        render_kpi_card(
            "Champion Model",
            CHAMPION_ALGORITHM,
            f"SAS Viya v{SAS_MODEL_VERSION} | Operational Cutoff {OPERATIONAL_THRESHOLD:.2f}",
        )
    with c2:
        render_kpi_card(
            "Application Build Version",
            build["display_version"],
            commit_text,
        )
    with c3:
        render_kpi_card(
            "Deployment Platform",
            DEPLOYMENT_PLATFORM,
            f"Current Runtime: {build['runtime_environment']}",
        )

    st.markdown(
        """
        <div class="rs-card">
            <p>
                <strong>Objective:</strong> RodentSense AI scores New York City property inspection inputs
                through a published <strong>SAS Viya Gradient Boosting</strong> model via the SAS Micro Analytic
                Service (MAS) REST API to prioritize high-risk inspections, backed by automated GitHub Actions
                CI/CD pipelines and automatic web updates on Streamlit Community Cloud.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("System Architecture")
    arch_cols = st.columns(4, gap="small")
    stages = [
        (
            "1. SAS Viya & MAS API",
            "Trained Gradient Boosting model served via authenticated SAS MAS REST scoring endpoint.",
        ),
        (
            "2. Python & MLflow MLOps",
            "Input validation, SAS-aligned feature preprocessing, local MLflow registry, and monitoring services.",
        ),
        (
            "3. GitHub Actions CI/CD",
            "Three-job workflow: CI & Quality Gates, Streamlit Smoke Testing, and Automatic Production Promotion.",
        ),
        (
            "4. Streamlit Cloud",
            "Independently deploys updates from the connected GitHub branch to host the web dashboard.",
        ),
    ]
    for col, (title, desc) in zip(arch_cols, stages, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="rs-step">
                    <div class="rs-step-title">{html.escape(title)}</div>
                    <div class="rs-step-desc">{html.escape(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

_ = intentional_develop_ci_failure_test
