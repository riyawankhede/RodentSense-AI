"""Page 3: Model Performance — Validation comparison (0.50) vs Operational Test (0.39)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    CHAMPION_ALGORITHM,
    OPERATIONAL_TEST_METRICS,
    OPERATIONAL_THRESHOLD,
    SAS_DEFAULT_THRESHOLD,
    TESTING_PERIOD_LABEL,
    TESTING_RECORDS,
    VALIDATION_PERIOD_LABEL,
    VALIDATION_RECORDS,
)
from services.model_registry import ModelRegistryService
from views import apply_plotly_theme, render_kpi_card


def render_performance_page() -> None:
    """Render Page 3: Model Performance."""
    st.markdown(
        """
        <div class="rs-hero">
            <span class="rs-badge rs-badge-teal">EVALUATION & BENCHMARKING</span>
            <h1>Model Performance & Threshold Analysis</h1>
            <p>Five-algorithm validation comparison retrieved from MLflow alongside separately evaluated operational test metrics at threshold 0.39.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    registry = ModelRegistryService()
    with st.spinner("Retrieving model evaluation metrics from MLflow..."):
        rows, from_mlflow, status_msg = registry.get_experiment_runs()

    if from_mlflow:
        st.success(status_msg)
    else:
        st.info(status_msg)

    # -----------------------------------------------------------------------
    # SECTION A: Validation Partition Comparison (Threshold = 0.50)
    # -----------------------------------------------------------------------
    st.subheader(
        f"1. Validation Partition Model Comparison ({VALIDATION_PERIOD_LABEL} | "
        f"{VALIDATION_RECORDS:,} Records | SAS Default Threshold = {SAS_DEFAULT_THRESHOLD:.2f})"
    )
    st.caption(
        "Validation metrics below were computed in SAS Model Studio on the 2017 chronological validation partition at the default 0.50 cutoff."
    )

    df = pd.DataFrame(rows)
    display_cols = [
        ("model", "Model"),
        ("validation_accuracy", "Validation Accuracy"),
        ("validation_auc", "AUC"),
        ("validation_ks", "KS"),
        ("validation_ase", "ASE"),
        ("validation_lift_10", "Lift Top 10%"),
        ("status", "Role"),
    ]
    present_cols = [c for c, _ in display_cols if c in df.columns]
    rename_map = dict(display_cols)
    table_df = df[present_cols].rename(columns=rename_map)

    st.dataframe(
        table_df.style.format(
            {
                "Validation Accuracy": "{:.4f}",
                "AUC": "{:.4f}",
                "KS": "{:.4f}",
                "ASE": "{:.4f}",
                "Lift Top 10%": "{:.4f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )

    chart_c1, chart_c2 = st.columns([1.3, 1.0], gap="large")

    with chart_c1:
        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                name="Validation Accuracy",
                x=df["model"],
                y=df["validation_accuracy"],
                marker_color="#14B8A6",
            )
        )
        fig_comp.add_trace(
            go.Bar(
                name="ROC AUC",
                x=df["model"],
                y=df["validation_auc"],
                marker_color="#38BDF8",
            )
        )
        fig_comp.add_trace(
            go.Bar(
                name="KS Statistic",
                x=df["model"],
                y=df["validation_ks"],
                marker_color="#818CF8",
            )
        )
        fig_comp.update_layout(
            title="Validation Accuracy, AUC & KS (Higher is Better)",
            barmode="group",
            yaxis=dict(range=[0.0, 1.0], title="Metric Value"),
            xaxis=dict(title="Algorithm", tickangle=-15),
        )
        st.plotly_chart(
            apply_plotly_theme(fig_comp, height=420, legend_below=True),
            use_container_width=True,
        )

    with chart_c2:
        bar_colors = [
            "#14B8A6" if m == CHAMPION_ALGORITHM else "#475569"
            for m in df["model"]
        ]
        fig_ase = go.Figure(
            go.Bar(
                x=df["model"],
                y=df["validation_ase"],
                marker_color=bar_colors,
                text=[f"{v:.4f}" for v in df["validation_ase"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_ase.update_layout(
            title="Average Squared Error — ASE (Lower is Better)",
            yaxis=dict(range=[0.0, 0.25], title="Validation ASE"),
            xaxis=dict(title="Algorithm", tickangle=-15),
        )
        st.plotly_chart(
            apply_plotly_theme(fig_ase, height=420),
            use_container_width=True,
        )

    st.markdown(
        """
        <div class="rs-card">
            <span class="rs-badge rs-badge-teal">CHAMPION SELECTION RATIONALE</span>
            <h4 style="margin-top:0.55rem;">Why Gradient Boosting Was Selected as Champion</h4>
            <ul style="color:#CBD5E1; line-height:1.65; margin-bottom:0;">
                <li><strong>Best Overall Discrimination:</strong> Highest Validation KS (<code>0.4356</code>, SAS selection criterion) and highest Validation AUC (<code>0.7817</code>).</li>
                <li><strong>Lowest Prediction Error:</strong> Substantially lower Validation ASE (<code>0.1210</code> vs <code>0.1810–0.2054</code> for all challengers).</li>
                <li><strong>Highest Validation Accuracy:</strong> <code>0.8767</code> at the 0.50 validation benchmark — over 7 percentage points ahead of Neural Network (<code>0.8057</code>).</li>
                <li><strong>Strong Inspection Prioritization:</strong> Highest Top-10% Cumulative Lift (<code>3.7995</code>) using a compact 6-tree ensemble (max depth 4).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # -----------------------------------------------------------------------
    # SECTION B: Operational Test Partition Evaluation (Threshold = 0.39)
    # -----------------------------------------------------------------------
    st.subheader(
        f"2. Operational Test Partition Performance ({TESTING_PERIOD_LABEL} | "
        f"{TESTING_RECORDS:,} Records | Operational Threshold = {OPERATIONAL_THRESHOLD:.2f})"
    )
    st.caption(
        "Test partition metrics are strictly separated from validation metrics and reflect the operational 0.39 threshold optimized on validation data and applied externally to p_rodent_risk1."
    )

    tm = OPERATIONAL_TEST_METRICS
    # Clean 3 + 2 responsive KPI grid so values & labels never wrap awkwardly
    r1 = st.columns(3, gap="medium")
    with r1[0]:
        render_kpi_card("Test Accuracy", f"{tm['accuracy']*100:.2f}%", "Operational cutoff 0.39")
    with r1[1]:
        render_kpi_card("Precision", f"{tm['precision']*100:.2f}%", "Positive Predictive Value")
    with r1[2]:
        render_kpi_card("Recall (Sensitivity)", f"{tm['recall']*100:.2f}%", "Active Rat Signs captured")

    r2 = st.columns(2, gap="medium")
    with r2[0]:
        render_kpi_card("Specificity", f"{tm['specificity']*100:.2f}%", "True Negative Rate (Passed inspections)")
    with r2[1]:
        render_kpi_card("F1-Score", f"{tm['f1_score']*100:.2f}%", "Precision & Recall harmonic mean")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    cm = tm["confusion_matrix"]
    cm_col, thresh_col = st.columns([1.2, 1.0], gap="large")

    with cm_col:
        z_vals = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        cell_text = [
            [f"TN<br><b>{cm['tn']:,}</b>", f"FP<br><b>{cm['fp']:,}</b>"],
            [f"FN<br><b>{cm['fn']:,}</b>", f"TP<br><b>{cm['tp']:,}</b>"],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=["Predicted Low Risk (0)", "Predicted High Risk (1)"],
                y=["Actual Passed (0)", "Actual Active Rat Signs (1)"],
                text=cell_text,
                texttemplate="%{text}",
                textfont={"size": 15, "color": "#F8FAFC"},
                colorscale=[[0.0, "#132245"], [0.5, "#0F766E"], [1.0, "#14B8A6"]],
                showscale=True,
                colorbar={"title": "Count", "thickness": 14},
            )
        )
        fig_cm.update_layout(
            title=f"Test Confusion Matrix (n = {TESTING_RECORDS:,}, Cutoff = {OPERATIONAL_THRESHOLD:.2f})",
            yaxis=dict(autorange="reversed"),
        )
        themed_cm = apply_plotly_theme(fig_cm, height=420)
        themed_cm.update_layout(margin={"l": 150, "r": 40, "t": 72, "b": 64})
        st.plotly_chart(themed_cm, use_container_width=True)

    with thresh_col:
        st.markdown(
            f"""
            <div class="rs-card">
                <h4>Threshold Comparison: SAS Default ({SAS_DEFAULT_THRESHOLD:.2f}) vs Operational ({OPERATIONAL_THRESHOLD:.2f})</h4>
                <p style="color:#CBD5E1;">
                    SAS Viya's built-in <code>em_classification</code> uses a default <strong>0.50</strong>
                    decision boundary suited for validation model comparison. In municipal rodent
                    control, missing an active infestation (False Negative) carries a higher
                    public-health cost than inspecting a borderline property.
                </p>
                <p style="color:#CBD5E1;">
                    Applying the external operational threshold of <strong>{OPERATIONAL_THRESHOLD:.2f}</strong>
                    captures <strong>{cm['tp']:,}</strong> active rat infestations
                    (<strong>{tm['recall']*100:.2f}%</strong> recall) while preserving
                    <strong>{tm['specificity']*100:.2f}%</strong> specificity
                    (<strong>{cm['tn']:,}</strong> passed properties correctly deprioritized).
                </p>
                <table style="width:100%; color:#E6EDF7; font-size:0.86rem; border-collapse:collapse;">
                    <tr style="border-bottom:1px solid rgba(148,163,184,0.22);">
                        <th style="text-align:left; padding:7px 4px;">Threshold</th>
                        <th style="text-align:left; padding:7px 4px;">Partition</th>
                        <th style="text-align:left; padding:7px 4px;">Purpose</th>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(148,163,184,0.12);">
                        <td style="padding:7px 4px;"><code>0.50</code> (SAS Default)</td>
                        <td style="padding:7px 4px;">Validation ({VALIDATION_PERIOD_LABEL})</td>
                        <td style="padding:7px 4px;">5-model selection benchmark</td>
                    </tr>
                    <tr>
                        <td style="padding:7px 4px;"><code>0.39</code> (Operational)</td>
                        <td style="padding:7px 4px;">Testing ({TESTING_PERIOD_LABEL})</td>
                        <td style="padding:7px 4px;">Live inspection prioritization</td>
                    </tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )
