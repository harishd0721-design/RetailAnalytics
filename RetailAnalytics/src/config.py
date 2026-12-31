"""Application configuration, portable paths, logging, and formatting helpers."""

from __future__ import annotations

import logging
from pathlib import Path

APP_TITLE = "RetailAnalytics AI"
APP_SUBTITLE = "Intelligent Retail Decision Support System"
AUTHOR_NAME = "Harish D"
GITHUB_URL = "https://github.com/harishd0721-design/RetailAnalytics"
STREAMLIT_URL = "https://harish-retailanalytics.streamlit.app/"

BASE_DIR = Path(__file__).resolve().parent.parent
TRANSACTIONS_PATH = BASE_DIR / "retail_sales.csv"
MAPREDUCE_RESULTS_PATH = BASE_DIR / "results.txt"
BUSINESS_DECISIONS_PATH = BASE_DIR / "Business Decisions.txt"
MAPPER_PATH = BASE_DIR / "mapper.py"
REDUCER_PATH = BASE_DIR / "reducer.py"
STREAMING_ARGS_PATH = BASE_DIR / "streaming.args"
REPORTS_DIR = BASE_DIR / "reports"

EXPECTED_COLUMNS = [
    "transaction_id",
    "store_id",
    "product_id",
    "product_name",
    "category",
    "quantity",
    "unit_price",
    "timestamp",
]

CHART_COLORWAY = [
    "#4F46E5",
    "#0F9D8A",
    "#E2590F",
    "#D6409F",
    "#0B84E5",
    "#B87A00",
    "#8E4EC6",
    "#E5484D",
]


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def format_inr(value: float, compact: bool = False) -> str:
    """Format a numeric amount in INR cleanly."""
    if compact:
        abs_val = abs(value)
        sign = "-" if value < 0 else ""
        if abs_val >= 1e7:
            return f"{sign}INR {abs_val / 1e7:.2f} Cr"
        if abs_val >= 1e5:
            return f"{sign}INR {abs_val / 1e5:.2f} L"
        if abs_val >= 1e3:
            return f"{sign}INR {abs_val / 1e3:.1f}K"
    return f"INR {value:,.0f}" if abs(value) >= 100 else f"INR {value:,.2f}"
