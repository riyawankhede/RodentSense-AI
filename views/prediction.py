"""Page 2: Live Risk Prediction — Authenticated SAS MAS real-time scoring."""

from __future__ import annotations

import html
import time
from datetime import date

import streamlit as st

from config import (
    LAT_MEDIAN,
    LON_MEDIAN,
    NYC_BOROUGHS,
    OPERATIONAL_THRESHOLD,
    SAS_MAS_MODULE_ID,
    SAS_MAS_VERSION_DISPLAY,
    SAS_MODEL_VERSION,
    get_secret,
)
from services.monitoring import record_live_prediction_event
from services.sas_api import SASAPIError, SASAuthError, SASModelClient
from utils.preprocessing import (
    InputValidationError,
    ZipMappingUnavailableError,
    load_zip_frequency_mapping,
    preprocess_inspection_input,
)
from utils.validation import RawInspectionInput, validate_raw_input
from views import render_page_header, status_badge_html


def render_prediction_page() -> None:
    """Render Page 2: Live Risk Prediction."""
    render_page_header(
        "Live Risk Prediction",
        f"Score NYC inspection parameters against SAS MAS module `{SAS_MAS_MODULE_ID}` (operational cutoff {OPERATIONAL_THRESHOLD:.2f}).",
    )

    sas_token_configured = bool(get_secret("SAS_ACCESS_TOKEN"))
    if not sas_token_configured:
        st.warning(
            "**SAS MAS Service Unavailable:** `SAS_ACCESS_TOKEN` is not configured in this environment. "
            "Live scoring requires authenticated SAS Viya connectivity; no simulated predictions are generated."
        )

    zip_mapping = load_zip_frequency_mapping()
    if zip_mapping is None:
        st.info(
            "Local SAS ZIP frequency mapping (`data/zip_freq_mapping.csv`) is not present in this environment. "
            "Supply a verified numeric `zip_freq_enc` below to validate and score."
        )

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        st.subheader("Inspection Inputs")

        c1, c2 = st.columns(2)
        with c1:
            borough = st.selectbox("Borough", options=NYC_BOROUGHS, index=1)
        with c2:
            inspection_date = st.date_input(
                "Proposed Inspection Date",
                value=date(2016, 3, 15),
                min_value=date(2009, 1, 1),
                max_value=date(2035, 12, 31),
            )

        z1, z2 = st.columns(2)
        with z1:
            zip_code = st.text_input(
                "NYC ZIP Code",
                value="11201",
                max_chars=5,
                help="5-digit NYC ZIP code (or '0' for SAS missing-ZIP category).",
            )
        with z2:
            use_verified_zip_freq = st.checkbox(
                "Supply verified zip_freq_enc directly",
                value=(zip_mapping is None),
            )

        manual_zip_freq: float | None = None
        if use_verified_zip_freq:
            manual_zip_freq = st.number_input(
                "Verified SAS zip_freq_enc",
                min_value=0.0,
                value=0.0,
                step=0.001,
                format="%.6f",
            )

        use_median_coords = st.checkbox(
            f"Impute missing coordinates with SAS medians ({LAT_MEDIAN}, {LON_MEDIAN})",
            value=False,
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
        if not validation.is_valid:
            for err in validation.errors:
                st.error(f"**{err.field}:** {err.message}")
        else:
            for warn in validation.warnings:
                st.caption(f"Notice ({warn.field}): {warn.message}")

        predict_clicked = st.button(
            "Predict Risk via SAS MAS",
            type="primary",
            use_container_width=True,
            disabled=not validation.is_valid,
        )

    with right_col:
        st.subheader("Prediction Result")

        features: dict[str, float] | None = None
        if validation.is_valid:
            try:
                features, _ = preprocess_inspection_input(
                    raw_input, zip_mapping=zip_mapping
                )
            except (InputValidationError, ZipMappingUnavailableError) as exc:
                st.error(str(exc))

        if predict_clicked and features is not None:
            client = SASModelClient()
            started = time.perf_counter()
            with st.spinner("Calling SAS MAS scoring endpoint..."):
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
                        f"SAS Service Unavailable (Authentication): {exc}"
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
                        f"SAS Service Unavailable: {exc}"
                    )

        if st.session_state.get("last_prediction_error"):
            st.error(st.session_state["last_prediction_error"])
            st.caption(
                "No fallback or simulated prediction was generated. Configure valid SAS credentials to score."
            )

        pred = st.session_state.get("last_prediction")
        if pred is not None:
            badge_html = status_badge_html(pred.operational_label)
            st.markdown(
                f"""
                <div class="rs-card">
                    <div class="rs-kpi-label">Risk Classification (Cutoff {pred.operational_threshold:.2f})</div>
                    <div style="margin:0.35rem 0 0.85rem 0;">{badge_html}</div>
                    <div class="rs-kpi-label">Risk Score (p_rodent_risk1)</div>
                    <div class="rs-kpi-value">{pred.risk_score:.4f}</div>
                    <p style="margin-top:0.75rem; font-size:0.84rem;">
                        Model: <strong>{html.escape(pred.model_name)}</strong> (SAS v{html.escape(pred.model_version)})<br/>
                        Scored at: {html.escape(pred.timestamp_utc)}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if pred.sas_warning:
                st.warning(f"SAS Model Warning (`_warn_`): `{pred.sas_warning}`")
        elif not st.session_state.get("last_prediction_error"):
            st.info(
                "Enter valid inspection parameters and click **Predict Risk via SAS MAS** to score."
            )
