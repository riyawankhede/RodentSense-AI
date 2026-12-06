"""Streamlit view modules and minimal shared UI helpers for RodentSense AI."""

from __future__ import annotations

import html

import streamlit as st

_STATUS_BADGE_CLASSES = {
    "passed": "rs-badge-passed",
    "verified": "rs-badge-passed",
    "low risk": "rs-badge-passed",
    "failed": "rs-badge-failed",
    "running": "rs-badge-running",
    "queued": "rs-badge-queued",
    "out of sync": "rs-badge-queued",
    "rate limited": "rs-badge-queued",
    "skipped": "rs-badge-skipped",
    "unverified": "rs-badge-skipped",
    "unavailable": "rs-badge-skipped",
    "high risk": "rs-badge-high",
}


def render_page_header(title: str, subtitle: str) -> None:
    """Render a compact, consistent page title header."""
    st.markdown(
        f"""
        <div class="rs-page-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    wrap_value: bool = False,
) -> None:
    """Render a simple uniform-height KPI/info card."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_sub = html.escape(str(subtitle)) if subtitle else ""
    value_cls = "rs-kpi-value-wrap" if wrap_value else "rs-kpi-value"
    sub_html = f'<div class="rs-kpi-sub">{safe_sub}</div>' if safe_sub else ""
    st.markdown(
        f"""
        <div class="rs-kpi-card">
            <div class="rs-kpi-label">{safe_label}</div>
            <div class="{value_cls}" title="{safe_value}">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(label: str) -> str:
    """Return an HTML status pill badge for CI/CD and prediction states."""
    css_cls = _STATUS_BADGE_CLASSES.get(label.strip().lower(), "rs-badge-skipped")
    return f'<span class="rs-badge {css_cls}">{html.escape(label)}</span>'
