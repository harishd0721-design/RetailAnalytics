"""Time-based AI sales forecasting, model validation, and uncertainty estimation."""

from __future__ import annotations

from datetime import timedelta
import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

    def mean_absolute_error(y_true, y_pred) -> float:  # type: ignore[misc]
        return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

    def root_mean_squared_error(y_true, y_pred) -> float:  # type: ignore[misc]
        return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

    class Ridge:  # type: ignore[no-redef]
        """Pure-NumPy Ridge Regression fallback when sklearn DLLs are blocked."""

        def __init__(self, alpha: float = 10.0) -> None:
            self.alpha = alpha
            self.coef_: np.ndarray | None = None
            self.intercept_: float = 0.0

        def fit(self, X, y):
            Xa = np.asarray(X, dtype=float)
            ya = np.asarray(y, dtype=float)
            self.x_mean_ = Xa.mean(axis=0)
            self.y_mean_ = ya.mean()
            Xc = Xa - self.x_mean_
            yc = ya - self.y_mean_
            n_feat = Xc.shape[1]
            self.coef_ = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(n_feat), Xc.T @ yc)
            self.intercept_ = float(self.y_mean_ - self.x_mean_ @ self.coef_)
            return self

        def predict(self, X) -> np.ndarray:
            Xa = np.asarray(X, dtype=float)
            return Xa @ self.coef_ + self.intercept_


def _build_hourly_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions into a contiguous hourly time series."""
    if df.empty:
        return pd.DataFrame(columns=["ds", "revenue", "units", "transactions"])

    ts = df.copy()
    ts["ds"] = ts["timestamp"].dt.floor("h")
    hourly = (
        ts.groupby("ds", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum"),
            transactions=("transaction_id", "count"),
        )
        .sort_values("ds")
    )
    full_idx = pd.date_range(hourly["ds"].min(), hourly["ds"].max(), freq="h")
    hourly = (
        hourly.set_index("ds")
        .reindex(full_idx, fill_value=0)
        .rename_axis("ds")
        .reset_index()
    )
    return hourly


def _make_hourly_features(series_df: pd.DataFrame) -> pd.DataFrame:
    """Create non-leaking cyclical and lag features for hourly revenue forecasting."""
    feat = series_df.copy()
    hour = feat["ds"].dt.hour
    dow = feat["ds"].dt.day_of_week
    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["is_weekend"] = (dow >= 5).astype(int)
    feat["lag_1"] = feat["revenue"].shift(1)
    feat["lag_24"] = feat["revenue"].shift(24)
    feat["roll_mean_24"] = feat["revenue"].shift(1).rolling(24, min_periods=1).mean()
    return feat


def run_sales_forecast(
    df: pd.DataFrame,
    horizon_days: int = 7,
    store_id: str | None = None,
    product_name: str | None = None,
) -> dict:
    """
    Train and validate hourly ML models using a strict time-based split (no future leakage),
    compare against a 24h seasonal-naive baseline, and forecast 7/15/30 days ahead.
    """
    sub = df.copy()
    scope_label = "All Stores & Products"
    if store_id and store_id != "All Stores":
        sub = sub[sub["store_id"] == store_id]
        scope_label = f"Store {store_id}"
    if product_name and product_name != "All Products":
        sub = sub[sub["product_name"] == product_name]
        scope_label = f"{scope_label} | {product_name}" if store_id and store_id != "All Stores" else f"Product: {product_name}"

    hourly = _build_hourly_frame(sub)
    if len(hourly) < 72:
        return {
            "status": "insufficient_data",
            "scope": scope_label,
            "message": f"Only {len(hourly)} hourly observations available for {scope_label}; at least 72 hours are required for time-based validation.",
        }

    feat_df = _make_hourly_features(hourly).dropna().reset_index(drop=True)
    feature_cols = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "lag_1",
        "lag_24",
        "roll_mean_24",
    ]

    # Strict chronological split: last 48 hours (2 days) as holdout test set
    test_hours = min(48, max(24, len(feat_df) // 4))
    train_df = feat_df.iloc[:-test_hours].copy()
    test_df = feat_df.iloc[-test_hours:].copy()

    X_train, y_train = train_df[feature_cols], train_df["revenue"].values
    X_test, y_test = test_df[feature_cols], test_df["revenue"].values

    # Simple Baseline: 24-hour Seasonal Naive (same hour previous day)
    baseline_pred = test_df["lag_24"].values
    baseline_mae = float(mean_absolute_error(y_test, baseline_pred))
    baseline_rmse = float(root_mean_squared_error(y_test, baseline_pred))

    models = {
        "Seasonal Naive (24h Baseline)": None,
        "Ridge Regression": Ridge(alpha=10.0),
    }
    if SKLEARN_AVAILABLE:
        models["Random Forest"] = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
        models["Gradient Boosting"] = GradientBoostingRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42
        )

    metrics_rows = [
        {
            "Model": "Seasonal Naive (24h Baseline)",
            "Hourly MAE (INR)": round(baseline_mae, 2),
            "Hourly RMSE (INR)": round(baseline_rmse, 2),
            "Beats Baseline": "Reference",
        }
    ]

    best_model_name = "Ridge Regression"
    best_rmse = float("inf")
    test_predictions = {"Seasonal Naive (24h Baseline)": baseline_pred}

    for name, est in models.items():
        if est is None:
            continue
        est.fit(X_train, y_train)
        pred = np.maximum(0.0, est.predict(X_test))
        mae = float(mean_absolute_error(y_test, pred))
        rmse = float(root_mean_squared_error(y_test, pred))
        test_predictions[name] = pred
        metrics_rows.append(
            {
                "Model": name,
                "Hourly MAE (INR)": round(mae, 2),
                "Hourly RMSE (INR)": round(rmse, 2),
                "Beats Baseline": "Yes" if rmse < baseline_rmse else "No",
            }
        )
        if rmse < best_rmse:
            best_rmse = rmse
            best_model_name = name

    metrics_df = pd.DataFrame(metrics_rows).sort_values("Hourly RMSE (INR)").reset_index(drop=True)

    # Refit best ML model on full available feature history for forward forecasting
    best_est = models[best_model_name]
    assert best_est is not None
    best_est.fit(feat_df[feature_cols], feat_df["revenue"].values)

    # Residual std from holdout for prediction intervals
    holdout_residuals = y_test - test_predictions[best_model_name]
    resid_std = float(np.std(holdout_residuals)) if len(holdout_residuals) > 1 else float(np.std(y_train) * 0.1)

    # Iterative multi-step hourly forecast
    history_rev = list(hourly["revenue"].values)
    last_ts = hourly["ds"].max()
    forecast_rows = []
    horizon_hours = horizon_days * 24

    for step in range(1, horizon_hours + 1):
        next_ts = last_ts + timedelta(hours=step)
        h = next_ts.hour
        d = next_ts.day_of_week
        lag_1 = history_rev[-1]
        lag_24 = history_rev[-24] if len(history_rev) >= 24 else history_rev[-1]
        roll_24 = float(np.mean(history_rev[-24:])) if len(history_rev) >= 24 else float(np.mean(history_rev))

        x_step = pd.DataFrame(
            [
                {
                    "hour_sin": np.sin(2 * np.pi * h / 24.0),
                    "hour_cos": np.cos(2 * np.pi * h / 24.0),
                    "dow_sin": np.sin(2 * np.pi * d / 7.0),
                    "dow_cos": np.cos(2 * np.pi * d / 7.0),
                    "is_weekend": int(d >= 5),
                    "lag_1": lag_1,
                    "lag_24": lag_24,
                    "roll_mean_24": roll_24,
                }
            ]
        )
        yhat = float(max(0.0, best_est.predict(x_step)[0]))
        history_rev.append(yhat)
        # Uncertainty widens gently with square-root of days ahead
        day_step = max(1.0, step / 24.0)
        half_width_80 = 1.28 * resid_std * np.sqrt(1.0 + 0.08 * day_step)
        half_width_95 = 1.96 * resid_std * np.sqrt(1.0 + 0.08 * day_step)
        forecast_rows.append(
            {
                "ds": next_ts,
                "date": next_ts.date(),
                "hour": h,
                "predicted_revenue": yhat,
                "lower_80": max(0.0, yhat - half_width_80),
                "upper_80": yhat + half_width_80,
                "lower_95": max(0.0, yhat - half_width_95),
                "upper_95": yhat + half_width_95,
            }
        )

    hourly_fc_df = pd.DataFrame(forecast_rows)

    # Aggregate actuals & forecasts to Daily level for executive readability
    actual_daily = (
        hourly.assign(date=hourly["ds"].dt.date)
        .groupby("date", as_index=False)["revenue"]
        .sum()
        .rename(columns={"revenue": "actual_revenue"})
    )
    actual_daily["type"] = "Actual"

    fc_daily = (
        hourly_fc_df.groupby("date", as_index=False)
        .agg(
            predicted_revenue=("predicted_revenue", "sum"),
            lower_80=("lower_80", "sum"),
            upper_80=("upper_80", "sum"),
            lower_95=("lower_95", "sum"),
            upper_95=("upper_95", "sum"),
        )
    )
    # Note: summing hourly independent stds scales by sqrt(24) rather than 24
    scale_factor = np.sqrt(24.0) / 24.0
    for col_lo, col_hi in [("lower_80", "upper_80"), ("lower_95", "upper_95")]:
        half = (fc_daily[col_hi] - fc_daily["predicted_revenue"]) * scale_factor
        fc_daily[col_lo] = np.maximum(0.0, fc_daily["predicted_revenue"] - half)
        fc_daily[col_hi] = fc_daily["predicted_revenue"] + half
    fc_daily["type"] = "Forecast"

    # Validation frame (actual vs predicted on holdout)
    val_df = test_df[["ds", "revenue"]].copy().rename(columns={"revenue": "actual_revenue"})
    val_df["best_ml_pred"] = test_predictions[best_model_name]
    val_df["baseline_pred"] = baseline_pred

    # High-demand hours identified from actual history
    hourly_profile = hourly.groupby(hourly["ds"].dt.hour)["revenue"].mean().reset_index()
    hourly_profile.columns = ["hour", "avg_hourly_revenue"]
    peak_hours = hourly_profile.nlargest(3, "avg_hourly_revenue")["hour"].tolist()

    return {
        "status": "ok",
        "scope": scope_label,
        "best_model": best_model_name,
        "metrics_df": metrics_df,
        "validation_df": val_df,
        "actual_daily": actual_daily,
        "forecast_daily": fc_daily,
        "hourly_forecast": hourly_fc_df,
        "hourly_profile": hourly_profile,
        "peak_hours": peak_hours,
        "train_hours": len(train_df),
        "test_hours": len(test_df),
        "history_days": int(actual_daily["date"].nunique()),
    }
