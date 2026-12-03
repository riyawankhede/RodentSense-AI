"""Page 2: Live Risk Prediction — Authenticated SAS MAS real-time scoring."""

from __future__ import annotations

import html
import time
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    LAT_MEDIAN,
    LON_MEDIAN,
    MODELING_PERIOD_LABEL,
    NYC_BOROUGHS,
    OPERATIONAL_THRESHOLD,
    SAS_BASE_URL,
    SAS_DEFAULT_THRESHOLD,
    SAS_MAS_MODULE_ID,
    SAS_MAS_SCORE_PATH,
    SAS_MAS_VERSION_DISPLAY,
    SAS_MODEL_VERSION,
    TRAINING_PERIOD_LABEL,
    get_secret,
    is_hosted_cloud_mode,
)
from services.monitoring import record_live_prediction_event
from services.sas_api import (
    SASAPIError,
    SASAuthError,
    SASModelClient,
)
from utils.preprocessing import (
    InputValidationError,
    ZipMappingUnavailableError,
    load_zip_frequency_mapping,
    preprocess_inspection_input,
)
from utils.validation import RawInspectionInput, validate_raw_input
from views import apply_plotly_theme


def _build_risk_gauge(score: float, threshold: float) -> go.Figure:
    """Create a dark-themed Plotly gauge with clean, non-overlapping title."""
    bar_color = "#F97316" if score >= threshold else "#14B8A6"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".4f", "font": {"size": 34, "color": "#F8FAFC"}},
            gauge={
                "axis": {"range": [0.0, 1.0], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#0E1833",
                "borderwidth": 1,
                "bordercolor": "rgba(148,163,184,0.25)",
                "steps": [
                    {"range": [0.0, threshold], "color": "rgba(16, 185, 129, 0.22)"},
                    {"range": [threshold, 1.0], "color": "rgba(249, 115, 22, 0.24)"},
                ],
                "threshold": {
                    "line": {"color": "#FACC15", "width": 3},
                    "thickness": 0.85,
                    "value": threshold,
                },
            },
        )
    )
    fig.update_layout(
        title="Model Risk Score (p_rodent_risk1) — Operational Cutoff at 0.39",
    )
    themed = apply_plotly_theme(fig, height=320)
    themed.update_layout(margin={"l": 32, "r": 32, "t": 68, "b": 24})
    return themed


def render_prediction_page() -> None:
    """Render Page 2: Live Risk Prediction."""
    st.markdown(
        """
        <div class="rs-hero">
            <span class="rs-badge rs-badge-teal">LIVE SAS MAS SCORING</span>
            <h1>Live Rodent Infestation Risk Prediction</h1>
            <p>Submit property and inspection details to score directly against the published SAS Viya Micro Analytic Service endpoint for inspection prioritization.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        f"**Historical Modeling Period & Score Interpretation:** Trained on **{TRAINING_PERIOD_LABEL}** "
        f"and evaluated through **2019** (overall modeling window **{MODELING_PERIOD_LABEL}**). "
        "Dates outside this range represent **temporal extrapolation** (`year_norm` is not clipped to 1.0). "
        "Outputs are class-weighted risk scores for **inspection prioritization** — not calibrated "
        "infestation probabilities and not a replacement for physical inspections."
    )

    hosted_mode = is_hosted_cloud_mode()
    has_sas_token = bool(get_secret("SAS_ACCESS_TOKEN"))
    zip_mapping = load_zip_frequency_mapping()

    if hosted_mode and (not has_sas_token or zip_mapping is None):
        st.error(
            "**Hosted Cloud Limitation — Live SAS MAS Scoring Explicitly Disabled:** "
            "Academic SAS Viya (`vfl-050.engage.sas.com`) requires interactive user OAuth "
            "(`sas-viya auth loginCode`) issuing short-lived bearer tokens, and confidential "
            "SAS training artifacts (`data/zip_freq_mapping.csv` and `.astore`) are intentionally "
            "excluded from public hosting. **RodentSense AI never substitutes simulated or dummy "
            "predictions.** Run the complete local application (`python -m streamlit run app.py`) "
            "with an authenticated SAS CLI session to execute live SAS MAS predictions."
        )
    elif zip_mapping is None:
        st.error(
            "**Required SAS Artifact Missing — ZIP Frequency Mapping (`zip_freq_enc`):** "
            "The official SAS training ZIP frequency file (`data/zip_freq_mapping.csv` or `.json`) "
            "was not found. ZIP frequencies are never invented; restore the SAS export or enter a "
            "verified numeric `zip_freq_enc` below."
        )
    else:
        st.success(
            f"Loaded verified SAS training ZIP frequency mapping ({len(zip_mapping):,} ZIP codes)."
        )

    cloud_scoring_disabled = hosted_mode and (not has_sas_token or zip_mapping is None)

    # SAS MAS API Connection Status Bar
    client = SASModelClient()
    status_col1, status_col2 = st.columns([3.4, 1.0])
    with status_col2:
        check_clicked = st.button("Verify SAS MAS API", use_container_width=True)

    if check_clicked or "mas_status" not in st.session_state:
        with st.spinner("Checking SAS MAS connection..."):
            st.session_state["mas_status"] = client.get_module_metadata()

    mas_status = st.session_state["mas_status"]
    with status_col1:
        if mas_status.connected and mas_status.authenticated:
            st.success(
                f"**SAS MAS Connected & Authenticated:** `{mas_status.module_name}` "
                f"(`{mas_status.module_id}`, MAS v{mas_status.mas_version}.{mas_status.mas_revision}) "
                f"at `{SAS_BASE_URL}{SAS_MAS_SCORE_PATH}`"
            )
        else:
            st.warning(
                f"**SAS MAS API Status:** {mas_status.message} "
                f"(Endpoint: `{SAS_BASE_URL}{SAS_MAS_SCORE_PATH}`)"
            )

    st.markdown("---")

    left_col, right_col = st.columns([1.1, 1.0], gap="large")

    with left_col:
        st.subheader("Inspection Input Parameters")

        c1, c2 = st.columns(2)
        with c1:
            borough = st.selectbox("Borough", options=NYC_BOROUGHS, index=1)
        with c2:
            inspection_date = st.date_input(
                "Proposed Inspection Date",
                value=date(2016, 3, 15),
                min_value=date(2009, 1, 1),
                max_value=date(2035, 12, 31),
                help="Training: 2009–2016; Validation: 2017; Testing: 2018–2019.",
            )

        z1, z2 = st.columns(2)
        with z1:
            zip_code = st.text_input(
                "NYC ZIP Code",
                value="11201",
                max_chars=5,
                help="5-digit NYC ZIP code from the SAS training mapping (or '0' for SAS missing-ZIP category).",
            )
        with z2:
            use_verified_zip_freq = st.checkbox(
                "Supply verified SAS zip_freq_enc directly",
                value=(zip_mapping is None),
                help="Use only when supplying an official frequency value exported from SAS training.",
            )

        manual_zip_freq: float | None = None
        if use_verified_zip_freq:
            manual_zip_freq = st.number_input(
                "Verified SAS zip_freq_enc",
                min_value=0.0,
                value=0.0,
                step=0.001,
                format="%.6f",
                help="Enter the exact frequency encoding value from the SAS training dataset.",
            )

        use_median_coords = st.checkbox(
            "Impute missing coordinates using SAS training medians",
            value=False,
            help=f"Training medians: lat={LAT_MEDIAN}, lon={LON_MEDIAN}",
        )
        g1, g2 = st.columns(2)
        with g1:
            latitude = (
                None
                if use_median_coords
                else st.number_input(
                    "Latitude",
                    min_value=40.40,
                    max_value=41.00,
                    value=40.706182,
                    step=0.0001,
                    format="%.6f",
                )
            )
        with g2:
            longitude = (
                None
                if use_median_coords
                else st.number_input(
                    "Longitude",
                    min_value=-74.30,
                    max_value=-73.65,
                    value=-73.978407,
                    step=0.0001,
                    format="%.6f",
                )
            )

        st.markdown("#### Property Inspection History")
        h1, h2 = st.columns(2)
        with h1:
            prev_count = int(
                st.number_input(
                    "Previous Inspection Count",
                    min_value=0,
                    max_value=500,
                    value=5,
                    step=1,
                )
            )
        with h2:
            prev_rat_cases = int(
                st.number_input(
                    "Previous Infestation Count",
                    min_value=0,
                    max_value=500,
                    value=0,
                    step=1,
                )
            )

        prev_result_options = {
            "No previous inspection (-1)": -1,
            "Passed Inspection (0)": 0,
            "Active Rat Signs (1)": 1,
        }
        default_res_idx = 0 if prev_count == 0 else (2 if prev_rat_cases > 0 else 1)

        h3, h4 = st.columns(2)
        with h3:
            prev_result_label = st.selectbox(
                "Previous Inspection Result",
                options=list(prev_result_options.keys()),
                index=default_res_idx,
            )
            prev_result = prev_result_options[prev_result_label]
        with h4:
            days_since = float(
                st.number_input(
                    "Days Since Last Inspection",
                    min_value=0.0,
                    max_value=10000.0,
                    value=0.0 if prev_count == 0 else 30.0,
                    step=1.0,
                )
            )

        raw_input = RawInspectionInput(
            borough=borough,
            zip_code=zip_code,
            latitude=latitude,
            longitude=longitude,
            inspection_date=inspection_date,
            property_prev_count=prev_count,
            property_prev_rat_cases=prev_rat_cases,
            previous_result=prev_result,
            days_since_last_inspection=days_since,
            zip_freq_enc=manual_zip_freq if use_verified_zip_freq else None,
        )

        validation = validate_raw_input(raw_input, zip_mapping=zip_mapping)
        if validation.is_valid:
            st.markdown(
                '<span class="rs-badge rs-badge-low">Input Validation: PASSED</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="rs-badge rs-badge-danger">Input Validation: FAILED</span>',
                unsafe_allow_html=True,
            )
            for err in validation.errors:
                st.error(f"**{err.field}:** {err.message}")

        for warn in validation.warnings:
            st.caption(f"Notice ({warn.field}): {warn.message}")

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        predict_clicked = st.button(
            "Predict Risk via SAS MAS"
            if not cloud_scoring_disabled
            else "Live SAS Scoring Disabled in Public Cloud",
            type="primary",
            use_container_width=True,
            disabled=(not validation.is_valid) or cloud_scoring_disabled,
        )

    with right_col:
        st.subheader("SAS MAS Prediction Output")

        if validation.is_valid:
            try:
                features, _ = preprocess_inspection_input(
                    raw_input, zip_mapping=zip_mapping
                )
                with st.expander("Preview 12 Engineered SAS MAS Input Features", expanded=False):
                    feat_df = pd.DataFrame(
                        [{"Feature": k, "Value": round(v, 6)} for k, v in features.items()]
                    )
                    st.dataframe(feat_df, use_container_width=True, hide_index=True)
            except (InputValidationError, ZipMappingUnavailableError) as exc:
                st.error(str(exc))
                features = None
        else:
            features = None

        if predict_clicked and features is not None:
            started = time.perf_counter()
            with st.spinner("Calling live SAS Viya MAS scoring endpoint..."):
                try:
                    prediction = client.predict(
                        features,
                        threshold=OPERATIONAL_THRESHOLD,
                        model_version=SAS_MODEL_VERSION,
                    )
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    record_live_prediction_event(
                        request_success=True,
                        latency_ms=latency_ms,
                        risk_score=prediction.risk_score,
                        operational_threshold=prediction.operational_threshold,
                        operational_classification=prediction.operational_label,
                        sas_default_classification=prediction.sas_default_classification,
                        sas_warning=prediction.sas_warning,
                        deployed_model_id=prediction.mas_module_id,
                        deployed_model_name=prediction.model_name,
                        deployed_sas_version=prediction.model_version,
                        deployed_mas_version=SAS_MAS_VERSION_DISPLAY,
                        timestamp_utc=prediction.timestamp_utc,
                    )
                    st.session_state["last_prediction"] = prediction
                    st.session_state["last_prediction_latency_ms"] = round(latency_ms, 1)
                    st.session_state["last_prediction_error"] = None
                except SASAuthError as exc:
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    record_live_prediction_event(
                        request_success=False,
                        latency_ms=latency_ms,
                        error_type=type(exc).__name__,
                    )
                    st.session_state["last_prediction"] = None
                    st.session_state["last_prediction_error"] = (
                        f"Authentication Blocker: {exc}"
                    )
                except SASAPIError as exc:
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    record_live_prediction_event(
                        request_success=False,
                        latency_ms=latency_ms,
                        error_type=type(exc).__name__,
                    )
                    st.session_state["last_prediction"] = None
                    st.session_state["last_prediction_error"] = (
                        f"SAS MAS Scoring Error: {exc}"
                    )

        if st.session_state.get("last_prediction_error"):
            st.error(st.session_state["last_prediction_error"])
            st.info(
                "No simulated or fallback prediction was generated. Authenticate with SAS Viya "
                "and configure `SAS_ACCESS_TOKEN` in your session to execute live scoring."
            )

        pred = st.session_state.get("last_prediction")
        if pred is not None:
            badge_cls = (
                "rs-badge-high"
                if pred.operational_class == 1
                else "rs-badge-low"
            )
            st.markdown(
                f"""
                <div class="rs-card">
                    <div style="display:flex; flex-wrap:wrap; gap:1rem; justify-content:space-between; align-items:center;">
                        <div>
                            <div class="rs-kpi-label">Operational Classification (Cutoff {pred.operational_threshold:.2f})</div>
                            <span class="rs-badge {badge_cls}" style="font-size:0.95rem; padding:0.35rem 0.9rem;">
                                {html.escape(pred.operational_label)}
                            </span>
                        </div>
                        <div style="text-align:right;">
                            <div class="rs-kpi-label">Weighted Risk Score (p_rodent_risk1)</div>
                            <div class="rs-kpi-value">{pred.risk_score:.4f}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                _build_risk_gauge(pred.risk_score, pred.operational_threshold),
                use_container_width=True,
            )

            # Non-truncating responsive comparison cards (replaces narrow st.metric)
            st.markdown(
                f"""
                <div class="rs-result-grid">
                    <div class="rs-result-tile">
                        <div class="rs-result-tile-label">Operational Decision (Threshold ≥ {OPERATIONAL_THRESHOLD:.2f})</div>
                        <div class="rs-result-tile-value">{html.escape(pred.operational_label)} (Class {pred.operational_class})</div>
                    </div>
                    <div class="rs-result-tile">
                        <div class="rs-result-tile-label">Original SAS Classification (Default {SAS_DEFAULT_THRESHOLD:.2f})</div>
                        <div class="rs-result-tile-value">Class {html.escape(pred.sas_default_classification)}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(pred.score_interpretation_note)

            if pred.sas_warning:
                st.warning(f"SAS Model Warning (`_warn_`): `{pred.sas_warning}`")

            latency_str = (
                f"{st.session_state['last_prediction_latency_ms']} ms"
                if "last_prediction_latency_ms" in st.session_state
                else "N/A"
            )
            meta_df = pd.DataFrame(
                [
                    {"Field": "Deployed SAS Model", "Value": pred.model_name},
                    {"Field": "SAS MAS Module ID", "Value": f"{pred.mas_module_id} (MAS v{SAS_MAS_VERSION_DISPLAY})"},
                    {"Field": "SAS Model Manager Version", "Value": f"v{pred.model_version}"},
                    {"Field": "Prediction Timestamp", "Value": pred.timestamp_utc},
                    {"Field": "API Response Latency", "Value": latency_str},
                    {"Field": "p_rodent_risk1", "Value": f"{pred.risk_score:.6f}"},
                    {"Field": "p_rodent_risk0", "Value": f"{pred.complementary_score:.6f}"},
                    {"Field": "SAS i_rodent_risk", "Value": pred.sas_i_rodent_risk},
                ]
            )
            st.dataframe(meta_df, use_container_width=True, hide_index=True)

            with st.expander("Raw SAS MAS Response Outputs"):
                st.json(pred.raw_outputs)
        elif not st.session_state.get("last_prediction_error"):
            st.info(
                "Configure valid inputs on the left and click **Predict Risk via SAS MAS** "
                f"to score directly against `{SAS_MAS_MODULE_ID}`."
            )
