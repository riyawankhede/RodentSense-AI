"""Page 5: Model Monitoring — Historical SAS Model Manager drift/PSI vs Live Production Telemetry."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import OPERATIONAL_THRESHOLD
from services.monitoring import load_monitoring_state
from views import apply_plotly_theme, render_kpi_card

_HISTORICAL_PERIOD_NAMES = {
    1: "2009–2016 Baseline",
    2: "2017 (Validation)",
    3: "2018 (Test Split 1)",
    4: "2019 (Test Split 2)",
}


def render_monitoring_page() -> None:
    """Render Page 5: Model Monitoring."""
    st.markdown(
        """
        <div class="rs-hero">
            <span class="rs-badge rs-badge-teal">DRIFT & TELEMETRY MONITORING</span>
            <h1>Model Monitoring & Population Stability</h1>
            <p>Verified historical monitoring exported from SAS Viya Model Manager (2009–2019), strictly separated from live privacy-preserving production telemetry.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    state = load_monitoring_state()

    hist_tab, live_tab = st.tabs(
        ["Historical SAS Model Manager Monitoring (2009–2019)", "Live Production Monitoring (Local Telemetry)"]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Historical SAS Model Manager Snapshot
    # -----------------------------------------------------------------------
    with hist_tab:
        if not state.historical_available or state.historical_data is None:
            st.warning(state.historical_health_summary)
        else:
            data = state.historical_data
            periods_df = pd.DataFrame(data["periods"])
            periods_df["period_display"] = periods_df["period"].map(
                lambda p: _HISTORICAL_PERIOD_NAMES.get(int(p), f"Period {p}")
            )
            out_df = pd.DataFrame(data["output_drift_psi"])
            in_psi_df = pd.DataFrame(data["input_drift_psi"])
            dev_df = pd.DataFrame(data["input_deviation_index"])

            if "Alert" in state.historical_health_status:
                st.warning(
                    f"**Historical Model Health — {state.historical_health_status}:** "
                    f"{state.historical_health_summary}"
                )
            else:
                st.success(
                    f"**Historical Model Health — {state.historical_health_status}:** "
                    f"{state.historical_health_summary}"
                )

            st.caption(
                f"Historical Snapshot Source: {data['source']} | Project: `{data['project_name']}` | "
                f"Task: `{data['performance_task_name']}` | Job ID: `{data['job_id']}` "
                f"(Completed: {data['job_completed_utc']})"
            )

            # Spacious 3 + 2 KPI layout
            max_out_psi = float(
                out_df[["period_2_psi", "period_3_psi", "period_4_psi"]].max().max()
            )
            k_r1 = st.columns(3, gap="medium")
            with k_r1[0]:
                render_kpi_card(
                    "Historical Scored Records",
                    f"{data['total_scored_observations']:,}",
                    "4 periods: 2009–2016, 2017, 2018, 2019",
                )
            with k_r1[1]:
                render_kpi_card(
                    "ROC AUC Range",
                    f"{periods_df['roc_auc'].min():.3f} – {periods_df['roc_auc'].max():.3f}",
                    "No sustained decline in discrimination",
                )
            with k_r1[2]:
                render_kpi_card(
                    "Peak KS Statistic",
                    f"{periods_df['ks'].max():.4f}",
                    "2019 (Test Split 2)",
                )

            k_r2 = st.columns(2, gap="medium")
            with k_r2[0]:
                render_kpi_card(
                    "Max Output PSI",
                    f"{max_out_psi:.3f}",
                    "Significant shift (> 0.25) across 2017–2019",
                )
            with k_r2[1]:
                render_kpi_card(
                    "FCI Out-of-Bounds Alerts",
                    str(data["fci_out_of_bounds_count"]),
                    "Reported across 2017–2019 periods",
                )

            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

            # 1. Performance Trends across Historical Periods
            st.subheader("1. Historical Model Performance Trends")
            p_col1, p_col2 = st.columns(2, gap="large")

            with p_col1:
                fig_perf = go.Figure()
                fig_perf.add_trace(
                    go.Scatter(
                        x=periods_df["period_display"],
                        y=periods_df["roc_auc"],
                        mode="lines+markers",
                        name="ROC AUC",
                        line=dict(color="#14B8A6", width=3),
                    )
                )
                fig_perf.add_trace(
                    go.Scatter(
                        x=periods_df["period_display"],
                        y=periods_df["gini"],
                        mode="lines+markers",
                        name="Gini Index",
                        line=dict(color="#38BDF8", width=2.5),
                    )
                )
                fig_perf.add_trace(
                    go.Scatter(
                        x=periods_df["period_display"],
                        y=periods_df["ks"],
                        mode="lines+markers",
                        name="KS Statistic",
                        line=dict(color="#A78BFA", width=2.5),
                    )
                )
                fig_perf.update_layout(
                    title="Discrimination Metrics Across Historical Periods",
                    yaxis=dict(range=[0.35, 0.85], title="Metric Value"),
                    xaxis=dict(title="Monitoring Period"),
                )
                st.plotly_chart(
                    apply_plotly_theme(fig_perf, height=410, legend_below=True),
                    use_container_width=True,
                )

            with p_col2:
                fig_err = go.Figure()
                fig_err.add_trace(
                    go.Scatter(
                        x=periods_df["period_display"],
                        y=periods_df["ase"],
                        mode="lines+markers",
                        name="ASE",
                        line=dict(color="#F97316", width=2.5),
                    )
                )
                fig_err.add_trace(
                    go.Scatter(
                        x=periods_df["period_display"],
                        y=periods_df["misclassification"],
                        mode="lines+markers",
                        name="Misclassification Rate",
                        line=dict(color="#FACC15", width=2.5),
                    )
                )
                fig_err.add_trace(
                    go.Scatter(
                        x=periods_df["period_display"],
                        y=periods_df["f1"],
                        mode="lines+markers",
                        name="F1 Score",
                        line=dict(color="#10B981", width=2.5),
                    )
                )
                fig_err.update_layout(
                    title="Error & Classification Stability Across Periods",
                    yaxis=dict(range=[0.0, 0.55], title="Rate / Score"),
                    xaxis=dict(title="Monitoring Period"),
                )
                st.plotly_chart(
                    apply_plotly_theme(fig_err, height=410, legend_below=True),
                    use_container_width=True,
                )

            with st.expander("Historical Monitoring Period Table (1,092,785 Scored Observations)"):
                st.dataframe(periods_df, use_container_width=True, hide_index=True)

            st.markdown("---")

            # 2. Output Drift (PSI)
            st.subheader("2. Output Drift — Population Stability Index (PSI vs 2009–2016 Baseline)")
            o_col1, o_col2 = st.columns([1.25, 1.0], gap="large")

            with o_col1:
                fig_opsi = go.Figure()
                x_periods = [
                    "2009–2016 Baseline",
                    "2017",
                    "2018",
                    "2019",
                ]
                colors = ["#14B8A6", "#38BDF8", "#818CF8", "#F97316"]
                for idx, row in out_df.iterrows():
                    fig_opsi.add_trace(
                        go.Scatter(
                            x=x_periods,
                            y=[
                                row["period_1_psi"],
                                row["period_2_psi"],
                                row["period_3_psi"],
                                row["period_4_psi"],
                            ],
                            mode="lines+markers",
                            name=row["variable"],
                            line=dict(color=colors[idx % len(colors)], width=2.5),
                        )
                    )
                fig_opsi.add_hline(
                    y=0.10,
                    line_dash="dot",
                    line_color="#FACC15",
                    annotation_text="Moderate (0.10)",
                    annotation_position="top left",
                )
                fig_opsi.add_hline(
                    y=0.25,
                    line_dash="dash",
                    line_color="#EF4444",
                    annotation_text="Significant (0.25)",
                    annotation_position="top left",
                )
                fig_opsi.update_layout(
                    title="Output Variable PSI Progression",
                    yaxis_title="PSI vs Baseline",
                    xaxis_title="Monitoring Period",
                )
                st.plotly_chart(
                    apply_plotly_theme(fig_opsi, height=410, legend_below=True),
                    use_container_width=True,
                )

            with o_col2:
                st.markdown("#### SAS Model Manager Output PSI Indicators")
                st.dataframe(
                    out_df[
                        [
                            "variable",
                            "period_1_status",
                            "period_2_psi",
                            "period_3_psi",
                            "period_4_psi",
                            "period_4_status",
                        ]
                    ].rename(
                        columns={
                            "variable": "Output Variable",
                            "period_1_status": "Baseline",
                            "period_2_psi": "2017 PSI",
                            "period_3_psi": "2018 PSI",
                            "period_4_psi": "2019 PSI",
                            "period_4_status": "2019 Status",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "SAS Model Manager flagged Period 1 (2009–2016) as Green (baseline) and "
                    "2017–2019 as Red (Out-of-Bounds) across all 4 probability outputs."
                )

            st.markdown("---")

            # 3. Input Drift (PSI + Deviation Index)
            st.subheader("3. Input Feature Drift (PSI & SAS Deviation Index)")
            i_col1, i_col2 = st.columns([1.3, 1.0], gap="large")

            with i_col1:
                non_year_df = in_psi_df[in_psi_df["variable"] != "YEAR_NORM"].copy()
                fig_ipsi = go.Figure()
                fig_ipsi.add_trace(
                    go.Bar(
                        name="2017",
                        x=non_year_df["variable"],
                        y=non_year_df["period_2_psi"],
                        marker_color="#38BDF8",
                    )
                )
                fig_ipsi.add_trace(
                    go.Bar(
                        name="2018",
                        x=non_year_df["variable"],
                        y=non_year_df["period_3_psi"],
                        marker_color="#818CF8",
                    )
                )
                fig_ipsi.add_trace(
                    go.Bar(
                        name="2019",
                        x=non_year_df["variable"],
                        y=non_year_df["period_4_psi"],
                        marker_color="#F97316",
                    )
                )
                fig_ipsi.add_hline(
                    y=0.25,
                    line_dash="dash",
                    line_color="#EF4444",
                    annotation_text="PSI = 0.25",
                    annotation_position="top right",
                )
                fig_ipsi.update_layout(
                    title="Input Feature PSI (Excluding YEAR_NORM = 11.11)",
                    barmode="group",
                    yaxis_title="PSI vs Baseline",
                    xaxis=dict(title="Input Feature", tickangle=-35),
                )
                st.plotly_chart(
                    apply_plotly_theme(fig_ipsi, height=450, legend_below=True),
                    use_container_width=True,
                )

            with i_col2:
                st.markdown("#### Top Drifting Features (SAS `vardev` Deviation Index)")
                st.dataframe(
                    dev_df.rename(
                        columns={
                            "variable": "Feature",
                            "period_1": "2009–2016",
                            "period_2": "2017",
                            "period_3": "2018",
                            "period_4": "2019",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.info(
                    "**Why `YEAR_NORM` & `PROPERTY_PREV_COUNT` drift heavily:** Because the "
                    "dataset is partitioned chronologically (2009–2016 vs 2017–2019), `YEAR_NORM` "
                    "shifts completely outside training support (PSI = `11.11`), and cumulative "
                    "property inspection counts naturally grow over time."
                )

    # -----------------------------------------------------------------------
    # TAB 2: Live Production Monitoring (Privacy-Preserving Local Telemetry)
    # -----------------------------------------------------------------------
    with live_tab:
        live = state.live_summary
        st.caption(
            "Privacy-preserving operational telemetry logged locally to `data/live_prediction_log.jsonl` "
            "(gitignored). Records only timestamp, deployed model identity, risk score, classification, "
            "API success/failure, response latency, and SAS warning flag — never tokens or property PII."
        )

        if not live.available:
            st.markdown(
                """
                <div class="rs-card">
                    <span class="rs-badge rs-badge-warn">NO LIVE PREDICTIONS LOGGED YET</span>
                    <h3 style="margin-top:0.55rem;">Awaiting Live SAS MAS Prediction Events</h3>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(live.status_message)
            st.warning(live.drift_status_message)
            st.info(live.ground_truth_message)
        else:
            st.success(live.status_message)

            # Live Telemetry KPIs (3 + 2 grid)
            lr1 = st.columns(3, gap="medium")
            with lr1[0]:
                render_kpi_card(
                    "Live MAS Requests",
                    f"{live.total_requests:,}",
                    f"{live.successful_predictions} succeeded | {live.failed_requests} failed",
                )
            with lr1[1]:
                render_kpi_card(
                    "API Success Rate",
                    f"{live.success_rate_pct:.1f}%" if live.success_rate_pct is not None else "—",
                    f"Model warnings: {live.warning_count}",
                )
            with lr1[2]:
                render_kpi_card(
                    "High Risk Share",
                    f"{live.high_risk_pct:.1f}%" if live.high_risk_pct is not None else "—",
                    f"{live.high_risk_count} High Risk | {live.low_risk_count} Low Risk",
                )

            lr2 = st.columns(2, gap="medium")
            with lr2[0]:
                render_kpi_card(
                    "Mean / Median Risk Score",
                    (
                        f"{live.mean_risk_score:.4f} / {live.median_risk_score:.4f}"
                        if live.mean_risk_score is not None and live.median_risk_score is not None
                        else "—"
                    ),
                    "Class-weighted p_rodent_risk1",
                )
            with lr2[1]:
                render_kpi_card(
                    "API Latency (Mean / P95)",
                    (
                        f"{live.mean_latency_ms:.0f} ms / {live.p95_latency_ms:.0f} ms"
                        if live.mean_latency_ms is not None and live.p95_latency_ms is not None
                        else "—"
                    ),
                    "Live SAS MAS round-trip latency",
                )

            st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

            # Strict Drift & Ground-Truth Disclaimers
            if live.drift_computable:
                st.info(live.drift_status_message)
            else:
                st.warning(live.drift_status_message)
            st.info(live.ground_truth_message)

            # Real Charts (Score Distribution + Risk Split)
            if live.scores:
                lc1, lc2 = st.columns(2, gap="large")
                with lc1:
                    fig_hist = go.Figure(
                        go.Histogram(
                            x=live.scores,
                            nbinsx=15,
                            marker_color="#14B8A6",
                            name="Risk Scores",
                        )
                    )
                    fig_hist.add_vline(
                        x=OPERATIONAL_THRESHOLD,
                        line_dash="dash",
                        line_color="#FACC15",
                        annotation_text=f"Cutoff ({OPERATIONAL_THRESHOLD:.2f})",
                    )
                    fig_hist.update_layout(
                        title="Live Risk Score Distribution (p_rodent_risk1)",
                        xaxis=dict(title="Model Risk Score", range=[0.0, 1.0]),
                        yaxis_title="Prediction Count",
                    )
                    st.plotly_chart(
                        apply_plotly_theme(fig_hist, height=380),
                        use_container_width=True,
                    )

                with lc2:
                    fig_split = go.Figure(
                        go.Bar(
                            x=["Low Risk (< 0.39)", "High Risk (≥ 0.39)"],
                            y=[live.low_risk_count, live.high_risk_count],
                            marker_color=["#10B981", "#F97316"],
                            text=[str(live.low_risk_count), str(live.high_risk_count)],
                            textposition="outside",
                            cliponaxis=False,
                        )
                    )
                    fig_split.update_layout(
                        title="Live Operational Risk Classification Split",
                        xaxis_title="Operational Risk Tier",
                        yaxis_title="Predictions",
                    )
                    st.plotly_chart(
                        apply_plotly_theme(fig_split, height=380),
                        use_container_width=True,
                    )

            st.subheader("Recent Privacy-Preserving Live Telemetry Log")
            st.dataframe(
                pd.DataFrame(live.recent_events),
                use_container_width=True,
                hide_index=True,
            )
