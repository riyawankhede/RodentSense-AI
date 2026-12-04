"""Page 1: Project Overview — Executive summary, architecture, and workflow."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    CHAMPION_ALGORITHM,
    DATASET_NAME,
    ML_RECORDS,
    MODELING_PERIOD_LABEL,
    OPERATIONAL_THRESHOLD,
    ORIGINAL_RECORDS,
    ORIGINAL_VARIABLES,
    SAS_MAS_VERSION_DISPLAY,
    SAS_MODEL_VERSION,
    TARGET_VARIABLE,
    TESTING_PERIOD_LABEL,
    TESTING_RECORDS,
    TRAINING_PERIOD_LABEL,
    TRAINING_RECORDS,
    VALIDATION_BENCHMARK_MODELS,
    VALIDATION_PERIOD_LABEL,
    VALIDATION_RECORDS,
)
from views import apply_plotly_theme, render_kpi_card


def render_overview_page() -> None:
    """Render Page 1: Project Overview."""
    st.markdown(
        f"""
        <div class="rs-hero">
            <span class="rs-badge rs-badge-teal">URBAN RISK MLOPS PLATFORM</span>
            <h1>{APP_TITLE}</h1>
            <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,

    )
        # CI/CD deployment demonstration
    st.success("RodentSense AI - Live Deployment Update V2.0")

    champion = next(
        m for m in VALIDATION_BENCHMARK_MODELS if m["status"] == "Champion"
    )

    # Responsive 3 x 2 KPI grid so numbers & "Gradient Boosting" never wrap awkwardly
    row1 = st.columns(3, gap="medium")
    with row1[0]:
        render_kpi_card(
            "Original Inspections",
            f"{ORIGINAL_RECORDS:,}",
            f"{DATASET_NAME} ({ORIGINAL_VARIABLES} variables)",
        )
    with row1[1]:
        render_kpi_card(
            "ML-Ready Records",
            f"{ML_RECORDS:,}",
            f"Cleaned ({MODELING_PERIOD_LABEL}; 0 duplicate groups)",
        )
    with row1[2]:
        render_kpi_card(
            "Champion Model",
            CHAMPION_ALGORITHM,
            "Selected by Validation KS in SAS Model Studio",
        )

    row2 = st.columns(3, gap="medium")
    with row2[0]:
        render_kpi_card(
            "Validation AUC",
            f"{champion['validation_auc']:.4f}",
            f"KS: {champion['validation_ks']:.4f} | ASE: {champion['validation_ase']:.4f}",
        )
    with row2[1]:
        render_kpi_card(
            "SAS Champion Version",
            f"v{SAS_MODEL_VERSION}",
            f"Published MAS Module v{SAS_MAS_VERSION_DISPLAY} (ASTORE)",
        )
    with row2[2]:
        render_kpi_card(
            "Operational Threshold",
            f"{OPERATIONAL_THRESHOLD:.2f}",
            "Inspection prioritization cutoff (external)",
        )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Problem Statement & Chronological Partition Chart
    col_left, col_right = st.columns([1.2, 1.0], gap="large")

    with col_left:
        st.markdown(
            f"""
            <div class="rs-card">
                <h3>Problem Statement & Urban Impact</h3>
                <p style="color:#CBD5E1;">
                    Urban rodent infestations create significant public health, sanitation, and
                    infrastructure risks across New York City. Because municipal inspection
                    capacity is finite, proactive risk-based inspection prioritization enables
                    inspectors to focus resources where active rat signs are most likely.
                </p>
                <p style="color:#CBD5E1; margin-bottom:0;">
                    <strong>RodentSense AI</strong> operationalizes a production
                    <strong>SAS Viya Gradient Boosting</strong> binary classifier trained on
                    historical NYC rodent inspection records (<code>{MODELING_PERIOD_LABEL}</code>)
                    to distinguish <strong>Class 0 (Passed Inspection)</strong> from
                    <strong>Class 1 (Active Rat Signs)</strong>. The model supports inspection
                    prioritization and does not replace physical field inspections.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        

        st.info(
            f"**Chronological Partitioning & Extrapolation Notice:** Trained on "
            f"**{TRAINING_PERIOD_LABEL}** (SAS code `1`: {TRAINING_RECORDS:,} records), "
            f"validated on **{VALIDATION_PERIOD_LABEL}** (SAS code `0`: {VALIDATION_RECORDS:,} records), "
            f"and tested on **{TESTING_PERIOD_LABEL}** (SAS code `2`: {TESTING_RECORDS:,} records). "
            f"Predictions outside `{MODELING_PERIOD_LABEL}` represent temporal extrapolation."
        )

    with col_right:
        fig = go.Figure(
            data=[
                go.Bar(
                    x=[
                        f"Training\n({TRAINING_PERIOD_LABEL})",
                        f"Validation\n({VALIDATION_PERIOD_LABEL})",
                        f"Testing\n({TESTING_PERIOD_LABEL})",
                    ],
                    y=[TRAINING_RECORDS, VALIDATION_RECORDS, TESTING_RECORDS],
                    marker_color=["#14B8A6", "#38BDF8", "#818CF8"],
                    text=[
                        f"{TRAINING_RECORDS:,}<br>(62.3%)",
                        f"{VALIDATION_RECORDS:,}<br>(14.3%)",
                        f"{TESTING_RECORDS:,}<br>(23.5%)",
                    ],
                    textposition="outside",
                    cliponaxis=False,
                )
            ]
        )
        fig.update_layout(
            title=f"Chronological Dataset Partitioning ({ML_RECORDS:,} ML Records)",
            yaxis_title="Inspection Records",
            xaxis_title="Partition & Period",
            yaxis=dict(range=[0, 820_000]),
        )
        st.plotly_chart(apply_plotly_theme(fig, height=380), use_container_width=True)

    # System Architecture & MLOps Workflow
    st.subheader("End-to-End Architecture & MLOps Workflow")

    arch_cols = st.columns(5, gap="small")
    stages = [
        (
            "1. SAS Viya Data & Modeling",
            "Missing-value treatment, duplicate detection (0 duplicate groups), outlier flagging, correlation/Chi-square/Cramér's V EDA, feature engineering, class weighting & 5-model comparison.",
        ),
        (
            "2. SAS Model Manager & MAS",
            f"Champion {CHAMPION_ALGORITHM} v{SAS_MODEL_VERSION} monitored across 4 historical periods, published as MAS module `rodentsense_ai_gb_v1` (v{SAS_MAS_VERSION_DISPLAY}), plus SAS Studio CI/CD flow.",
        ),
        (
            "3. MLflow Registry & Governance",
            "Experiment tracking (`RodentSense_AI`), SAS ASTORE SHA-256 checksum verification, dynamic `@champion` alias resolution kept independent from MAS deployment.",
        ),
        (
            "4. Streamlit Operational UI",
            "Reusable SAS-aligned preprocessing (184 official ZIP frequencies), strict validation, live authenticated SAS MAS scoring at 0.39 cutoff, and privacy-preserving telemetry.",
        ),
        (
            "5. Testing & GitHub Actions CI",
            "Pytest offline unit suite + separate live SAS integration suite, automated secret & artifact quality gates, and Python 3.12 GitHub Actions CI (no Docker).",
        ),
    ]
    for col, (title, desc) in zip(arch_cols, stages, strict=True):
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

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    with st.expander(
        "Completed SAS Viya Data Science & Modeling Techniques (Preserved — No Retraining)"
    ):
        t1, t2, t3 = st.columns(3)
        with t1:
            st.markdown(
                """
                **Data Preparation & EDA**
                - Missing value treatment & outlier flagging
                - Duplicate detection — **zero duplicate groups detected**
                - Univariate, bivariate & multivariate analysis
                - Pearson & Spearman correlation, Chi-square & Cramér's V
                - Chronological partitioning with leakage prevention
                """
            )
        with t2:
            st.markdown(
                f"""
                **Feature Engineering**
                - Property ID reconstruction & historical property risk
                - One-hot encoding (Brooklyn / Manhattan)
                - Official SAS ZIP frequency encoding (184 ZIPs)
                - Cyclical month encoding (`month_cos`)
                - Min-max normalization (`latitude`, `longitude`, `year`)
                - Target variable: `{TARGET_VARIABLE}`
                """
            )
        with t3:
            st.markdown(
                """
                **Modeling & SAS Operations**
                - Class imbalance treatment via class weights
                - 5-model comparison & Validation KS selection
                - Operational threshold optimization (`0.39`)
                - Live SAS MAS REST deployment (`rodentsense_ai_gb_v1`)
                - SAS Model Manager drift/PSI monitoring & batch CI/CD flow
                """
            )
