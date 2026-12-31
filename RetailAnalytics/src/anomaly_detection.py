"""Intelligent anomaly detection using Isolation Forest and statistical Z-score / IQR."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


def _classify_severity(abs_z: float, is_iforest_outlier: bool) -> str:
    if abs_z >= 3.0 or (abs_z >= 2.2 and is_iforest_outlier):
        return "Critical"
    if abs_z >= 2.0 or is_iforest_outlier:
        return "High"
    if abs_z >= 1.5:
        return "Medium"
    return "Low"


def detect_store_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """Detect unusual store performance using Isolation Forest + Z-score on store metrics."""
    if df.empty:
        return pd.DataFrame()

    store_df = (
        df.groupby("store_id", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            transactions=("transaction_id", "count"),
            units=("quantity", "sum"),
            unique_products=("product_id", "nunique"),
        )
    )
    store_df["avg_txn_value"] = store_df["revenue"] / store_df["transactions"]

    features = ["revenue", "transactions", "avg_txn_value", "units"]
    X_vals = store_df[features].to_numpy(dtype=float)
    X_std = np.where(X_vals.std(axis=0) == 0, 1.0, X_vals.std(axis=0))
    X_scaled = (X_vals - X_vals.mean(axis=0)) / X_std

    if SKLEARN_AVAILABLE:
        iso = IsolationForest(contamination=contamination, random_state=42)
        preds = iso.fit_predict(X_scaled)
        raw_scores = -iso.decision_function(X_scaled)
    else:
        # Robust multivariate L2 z-score fallback when sklearn DLLs are blocked locally
        dist = np.sqrt((X_scaled ** 2).mean(axis=1))
        thresh = np.quantile(dist, max(0.01, 1.0 - contamination))
        preds = np.where(dist >= thresh, -1, 1)
        raw_scores = dist - thresh

    rev_mean = store_df["revenue"].mean()
    rev_std = store_df["revenue"].std() or 1.0
    store_df["rev_zscore"] = (store_df["revenue"] - rev_mean) / rev_std
    store_df["anomaly_score"] = np.round(raw_scores, 4)
    store_df["is_anomaly"] = preds == -1

    explanations = []
    actions = []
    severities = []
    anomaly_types = []

    for row in store_df.itertuples():
        z = float(row.rev_zscore)
        is_out = bool(row.is_anomaly)
        sev = _classify_severity(abs(z), is_out)
        severities.append(sev)

        if z >= 1.8:
            atype = "Unusual Sales Spike"
            exp = f"Revenue ({row.revenue:,.0f} INR) is {z:+.2f}σ above store mean ({rev_mean:,.0f} INR)."
            act = "Audit promotional drivers & replicate best practices; verify stock replenishment."
        elif z <= -1.8:
            atype = "Underperforming Store / Revenue Drop"
            exp = f"Revenue ({row.revenue:,.0f} INR) is {z:+.2f}σ below store mean ({rev_mean:,.0f} INR)."
            act = "Investigate store footfall, local stockouts, pricing, and staff scheduling."
        elif is_out:
            atype = "Abnormal Transaction Pattern"
            exp = f"Multivariate outlier across revenue, ticket size (INR {row.avg_txn_value:,.0f}), and volume ({row.transactions:,} txns)."
            act = "Review category mix and high-ticket transaction distribution; treat as observation, not fraud."
        else:
            atype = "Normal"
            exp = "Within expected historical operating range."
            act = "Continue standard monitoring."

        anomaly_types.append(atype)
        explanations.append(exp)
        actions.append(act)

    store_df["anomaly_type"] = anomaly_types
    store_df["severity"] = severities
    store_df["explanation"] = explanations
    store_df["recommended_action"] = actions
    return store_df.sort_values("anomaly_score", ascending=False).reset_index(drop=True)


def detect_hourly_anomalies(df: pd.DataFrame, z_threshold: float = 2.0) -> pd.DataFrame:
    """Detect unusual hourly revenue spikes or sudden drops using Z-score and Isolation Forest."""
    if df.empty:
        return pd.DataFrame()

    ts = df.copy()
    ts["ds"] = ts["timestamp"].dt.floor("h")
    hourly = (
        ts.groupby("ds", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            transactions=("transaction_id", "count"),
            units=("quantity", "sum"),
        )
        .sort_values("ds")
        .reset_index(drop=True)
    )
    if len(hourly) < 10:
        return hourly

    mean_rev = hourly["revenue"].mean()
    std_rev = hourly["revenue"].std() or 1.0
    hourly["z_score"] = (hourly["revenue"] - mean_rev) / std_rev

    X_vals = hourly[["revenue", "transactions", "units"]].to_numpy(dtype=float)
    X_std = np.where(X_vals.std(axis=0) == 0, 1.0, X_vals.std(axis=0))
    X = (X_vals - X_vals.mean(axis=0)) / X_std

    if SKLEARN_AVAILABLE:
        iso = IsolationForest(contamination=0.05, random_state=42)
        hourly["iforest_flag"] = iso.fit_predict(X) == -1
        hourly["anomaly_score"] = np.round(-iso.decision_function(X), 4)
    else:
        dist = np.sqrt((X ** 2).mean(axis=1))
        thresh = np.quantile(dist, 0.95)
        hourly["iforest_flag"] = dist >= thresh
        hourly["anomaly_score"] = np.round(dist - thresh, 4)
    hourly["is_anomaly"] = (hourly["z_score"].abs() >= z_threshold) | hourly["iforest_flag"]

    hourly["direction"] = np.where(
        hourly["z_score"] >= z_threshold,
        "Spike",
        np.where(hourly["z_score"] <= -z_threshold, "Drop", "Pattern Deviation"),
    )
    hourly["severity"] = [
        _classify_severity(abs(z), bool(flag))
        for z, flag in zip(hourly["z_score"], hourly["iforest_flag"])
    ]
    return hourly


def detect_daily_alerts(df: pd.DataFrame, drop_pct_threshold: float = -1.0) -> pd.DataFrame:
    """Compute day-over-day sales changes and flag drops exceeding threshold."""
    if df.empty:
        return pd.DataFrame()
    daily = (
        df.groupby("date", as_index=False)
        .agg(revenue=("revenue", "sum"), transactions=("transaction_id", "count"))
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["pct_change"] = daily["revenue"].pct_change() * 100.0
    daily["alert"] = daily["pct_change"] <= drop_pct_threshold
    return daily


def detect_product_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Detect unusual product demand across daily product-level observations."""
    if df.empty:
        return pd.DataFrame()
    prod_daily = (
        df.groupby(["product_name", "category", "date"], as_index=False)
        .agg(units=("quantity", "sum"), revenue=("revenue", "sum"))
    )
    stats = prod_daily.groupby("product_name")["units"].agg(["mean", "std"]).reset_index()
    merged = prod_daily.merge(stats, on="product_name", how="left")
    merged["std"] = merged["std"].replace(0, 1.0).fillna(1.0)
    merged["z_score"] = (merged["units"] - merged["mean"]) / merged["std"]
    merged["is_anomaly"] = merged["z_score"].abs() >= 1.8
    merged["severity"] = [_classify_severity(abs(z), False) for z in merged["z_score"]]
    return merged.sort_values("z_score", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
