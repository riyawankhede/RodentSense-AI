"""Streamlit view modules and shared UI helpers for RodentSense AI."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st


def apply_plotly_theme(
    fig: go.Figure,
    height: int = 410,
    legend_below: bool = False,
) -> go.Figure:
    """Apply consistent dark navy and teal styling with non-overlapping margins.

    Guarantees chart titles are never clipped and never collide with legends.
    """
    bottom_margin = 96 if legend_below else 64
    top_margin = 76

    layout_kwargs: dict = {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(19, 31, 61, 0.55)",
        "font": {"color": "#E6EDF7", "family": "Inter, Segoe UI, sans-serif", "size": 12},
        "margin": {"l": 60, "r": 28, "t": top_margin, "b": bottom_margin},
        "title": {
            "x": 0.01,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
            "font": {"size": 15, "color": "#F8FAFC"},
        },
    }

    if legend_below:
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(0,0,0,0)",
        }

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        automargin=True,
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        title_standoff=12,
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        title_standoff=12,
    )
    return fig


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    wrap_value: bool = False,
) -> None:
    """Render a uniform-height themed KPI card without awkward text wrapping."""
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
