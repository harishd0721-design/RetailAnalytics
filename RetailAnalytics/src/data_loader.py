"""Data loading and caching layer for RetailAnalytics AI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    BUSINESS_DECISIONS_PATH,
    MAPREDUCE_RESULTS_PATH,
    TRANSACTIONS_PATH,
    get_logger,
)

logger = get_logger(__name__)


def load_transactions_raw(path: Path = TRANSACTIONS_PATH) -> pd.DataFrame:
    """Load and enrich the 100k retail transaction dataset without Streamlit dependency."""
    if not path.exists():
        raise FileNotFoundError(f"Transaction dataset not found at {path}")

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce").fillna(0).astype(int)
    df["revenue"] = df["quantity"] * df["unit_price"]
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["day_name"] = df["timestamp"].dt.day_name()
    logger.info("Loaded %d transactions from %s", len(df), path.name)
    return df


@st.cache_data(ttl="1h", max_entries=4, show_spinner="Loading 100,000 retail transactions...")
def load_transactions(path_str: str | None = None) -> pd.DataFrame:
    """Cached Streamlit loader for the transaction dataset."""
    path = Path(path_str) if path_str else TRANSACTIONS_PATH
    return load_transactions_raw(path)


def load_mapreduce_results_raw(path: Path = MAPREDUCE_RESULTS_PATH) -> pd.DataFrame:
    """Parse Hadoop MapReduce key-value output (results.txt) into a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"MapReduce results not found at {path}")

    records: list[tuple[str, str, int]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or "\t" not in stripped:
                continue
            key, value = stripped.split("\t", 1)
            if "|" not in key:
                continue
            metric, name = key.split("|", 1)
            records.append((metric, name, int(value)))

    return pd.DataFrame(records, columns=["Metric", "Name", "Value"])


@st.cache_data(ttl="1h", max_entries=4, show_spinner=False)
def load_mapreduce_results(path_str: str | None = None) -> pd.DataFrame:
    """Cached Streamlit loader for MapReduce results."""
    path = Path(path_str) if path_str else MAPREDUCE_RESULTS_PATH
    return load_mapreduce_results_raw(path)


@st.cache_data(ttl="1h", max_entries=2, show_spinner=False)
def load_business_decisions() -> str:
    """Load the original Business Decisions.txt summary."""
    if not BUSINESS_DECISIONS_PATH.exists():
        return "Business Decisions.txt not found."
    return BUSINESS_DECISIONS_PATH.read_text(encoding="utf-8-sig")
