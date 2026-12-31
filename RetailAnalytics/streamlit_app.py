"""RetailAnalytics AI — Intelligent Retail Decision Support System (Entrypoint)."""

from __future__ import annotations

import streamlit as st

from src.config import APP_SUBTITLE, APP_TITLE, AUTHOR_NAME, GITHUB_URL, STREAMLIT_URL

st.set_page_config(
    page_title=f"{APP_TITLE} — {APP_SUBTITLE}",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Executive BI": [
        st.Page(
            "app_pages/executive_dashboard.py",
            title="Executive dashboard",
            icon=":material/dashboard:",
            default=True,
            help="Interactive KPIs, Plotly analytics, revenue heatmaps, store/product rankings, and period comparisons.",
        ),
        st.Page(
            "app_pages/recommendations.py",
            title="Smart recommendations",
            icon=":material/lightbulb:",
            help="Prioritized, data-backed business action plan derived from store, product, and anomaly metrics.",
        ),
    ],
    "AI & Predictive Analytics": [
        st.Page(
            "app_pages/sales_forecasting.py",
            title="AI sales forecasting",
            icon=":material/trending_up:",
            help="Time-validated ML forecasting (7/15/30-day), store & product demand predictions, MAE/RMSE, and uncertainty intervals.",
        ),
        st.Page(
            "app_pages/anomaly_detection.py",
            title="Anomaly detection",
            icon=":material/warning:",
            help="Isolation Forest and statistical Z-score detection for sales spikes, drops, and store outliers.",
        ),
        st.Page(
            "app_pages/inventory_intelligence.py",
            title="Inventory intelligence",
            icon=":material/inventory_2:",
            help="Fast/slow-moving SKU classification, ABC value tiers, and clearly labeled simulated stockout/overstock risk.",
        ),
        st.Page(
            "app_pages/market_basket.py",
            title="Market basket analysis",
            icon=":material/shopping_basket:",
            help="Basket granularity audit and exploratory store-hour co-occurrence analysis.",
        ),
    ],
    "Decision Support & Copilot": [
        st.Page(
            "app_pages/ai_analyst.py",
            title="AI business analyst",
            icon=":material/chat:",
            help="Conversational business assistant grounded in actual project data and ML outputs.",
        ),
        st.Page(
            "app_pages/what_if_simulator.py",
            title="What-if simulator",
            icon=":material/tune:",
            help="Interactive scenario modeling for price changes, promotional discounts, and demand shifts.",
        ),
    ],
    "Big Data & Governance": [
        st.Page(
            "app_pages/big_data_monitor.py",
            title="Big Data monitor",
            icon=":material/storage:",
            help="Hadoop HDFS & MapReduce pipeline architecture, script inspection, and results reconciliation.",
        ),
        st.Page(
            "app_pages/data_quality_reports.py",
            title="Data quality & reports",
            icon=":material/fact_check:",
            help="Automated data quality validation and downloadable PDF, Excel, and CSV executive reports.",
        ),
    ],
}

pg = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.caption(f"**{APP_TITLE}** | {AUTHOR_NAME}")
    st.caption("Use **Settings -> Theme** (top-right menu) to switch Light / Dark mode.")
    st.caption(f"[GitHub]({GITHUB_URL}) · [Live App]({STREAMLIT_URL})")

st.title(pg.title, icon=pg.icon, anchor=False)
st.caption(f"{APP_TITLE} — {APP_SUBTITLE}")

pg.run()
