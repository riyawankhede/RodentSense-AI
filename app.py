"""RodentSense AI — Simplified 3-Page Streamlit Application Entrypoint.

Launch locally with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config import (
    APP_DISPLAY_VERSION,
    APP_SUBTITLE,
    APP_TITLE,
    DEPLOYMENT_PLATFORM,
    STYLES_PATH,
)
from views.cicd import render_cicd_page
from views.overview import render_overview_page
from views.prediction import render_prediction_page

st.set_page_config(
    page_title=f"{APP_TITLE} | MLOps & CI/CD",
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
    "CI/CD & Deployment": render_cicd_page,
}


def main() -> None:
    _inject_custom_css()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:0.25rem 0 0.65rem 0;">
                <div style="font-size:1.25rem; font-weight:700; color:#F8FAFC;">{APP_TITLE}</div>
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
        st.caption(f"Build Version: `{APP_DISPLAY_VERSION}`")
        st.caption(f"Platform: `{DEPLOYMENT_PLATFORM}`")

    PAGES[selected_page]()


if __name__ == "__main__":
    main()
