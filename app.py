"""RodentSense AI — Main Streamlit Application Entrypoint.

Launch locally with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    ASTORE_PATH,
    MLFLOW_TRACKING_URI,
    OPERATIONAL_THRESHOLD,
    SAS_MAS_MODULE_ID,
    SAS_MODEL_VERSION,
    STYLES_PATH,
)
from services.model_registry import ModelRegistryService
from views.cicd import render_cicd_page
from views.monitoring import render_monitoring_page
from views.overview import render_overview_page
from views.performance import render_performance_page
from views.prediction import render_prediction_page
from views.registry import render_registry_page

st.set_page_config(
    page_title=f"{APP_TITLE} | Urban Risk MLOps",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    if STYLES_PATH.is_file():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


PAGES = {
    "Project Overview": render_overview_page,
    "Live Risk Prediction": render_prediction_page,
    "Model Performance": render_performance_page,
    "Model Registry & Versioning": render_registry_page,
    "Model Monitoring": render_monitoring_page,
    "MLOps & CI/CD": render_cicd_page,
}


def main() -> None:
    _inject_custom_css()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:0.4rem 0 0.75rem 0;">
                <div style="font-size:1.3rem; font-weight:700; color:#F8FAFC;">{APP_TITLE}</div>
                <div style="font-size:0.78rem; color:#94A3B8; line-height:1.4; margin-top:0.2rem;">
                    {APP_SUBTITLE}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**System Telemetry**")

        mlflow_online = ModelRegistryService().is_mlflow_reachable(timeout=1.0)
        astore_present = ASTORE_PATH.is_file()

        st.caption(
            f"MLflow (`{MLFLOW_TRACKING_URI}`): "
            f"{'Connected' if mlflow_online else 'Offline'}"
        )
        st.caption(f"SAS MAS Module: `{SAS_MAS_MODULE_ID}`")
        st.caption(f"Local ASTORE: {'Verified Present' if astore_present else 'Not Present'}")
        st.caption(f"SAS Version: `v{SAS_MODEL_VERSION}` | Cutoff: `{OPERATIONAL_THRESHOLD:.2f}`")

    PAGES[selected_page]()


if __name__ == "__main__":
    main()
