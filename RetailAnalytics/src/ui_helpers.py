"""Shared UI styling and Plotly chart helpers for RetailAnalytics AI."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import CHART_COLORWAY


def get_plotly_template() -> str:
    """Return Plotly template matching active Streamlit light/dark theme."""
    try:
        theme_type = st.context.theme.type
    except Exception:
        theme_type = "light"
    return "plotly_dark" if theme_type == "dark" else "plotly_white"


def style_plotly_fig(fig: go.Figure, height: int = 380, margin_top: int = 24) -> go.Figure:
    """Apply consistent theme-aware layout to any Plotly figure."""
    fig.update_layout(
        template=get_plotly_template(),
        colorway=CHART_COLORWAY,
        height=height,
        margin=dict(l=16, r=16, t=margin_top, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig
