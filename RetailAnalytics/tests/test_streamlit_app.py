"""End-to-end Streamlit AppTest smoke tests across all multipage views."""

from __future__ import annotations

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ENTRYPOINT = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")

PAGES = [
    "app_pages/executive_dashboard.py",
    "app_pages/sales_forecasting.py",
    "app_pages/anomaly_detection.py",
    "app_pages/inventory_intelligence.py",
    "app_pages/market_basket.py",
    "app_pages/ai_analyst.py",
    "app_pages/what_if_simulator.py",
    "app_pages/recommendations.py",
    "app_pages/big_data_monitor.py",
    "app_pages/data_quality_reports.py",
]


@pytest.mark.parametrize("page_path", PAGES)
def test_page_renders_without_exception(page_path: str):
    at = AppTest.from_file(ENTRYPOINT, default_timeout=20).run()
    assert not at.exception
    at.switch_page(page_path).run(timeout=20)
    assert not at.exception, f"Exception on {page_path}: {at.exception}"
