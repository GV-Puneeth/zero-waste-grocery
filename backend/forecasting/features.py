"""Leak-free feature engineering for LightGBM quantile demand forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecasting.preprocessing import assert_no_ground_truth_columns

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "store_id",
    "sku_id",
    "category",
    "weather_condition",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "day_of_week",
    "day_of_month",
    "week_of_year",
    "month",
    "is_weekend",
    "is_holiday",
    "holiday_boost_factor",
    "promo_flag",
    "discount_pct",
    "observed_price",
    "base_price",
    "price_ratio",
    "shelf_life_days",
    "temp_c",
    "humidity_pct",
    "rainfall_mm",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "raw_sales_lag_1",
    "raw_sales_lag_7",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "same_weekday_avg_4w",
    "inventory_lag_1",
    "rolling_avg_stock_7d",
    "stockout_rate_7d",
)

FEATURE_COLUMNS: tuple[str, ...] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration defining lag and rolling history windows."""

    lag_days: tuple[int, ...] = (1, 7, 14, 28)
    rolling_windows: tuple[int, ...] = (7, 14, 28)


def add_calendar_price_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach prediction-time calendar, price/promo, and weather features."""
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    out["day_of_week"] = dates.dt.day_of_week.astype(int)
    out["day_of_month"] = dates.dt.day.astype(int)
    out["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    out["month"] = dates.dt.month.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    out["is_holiday"] = out["is_holiday"].fillna(0).astype(int)
    out["holiday_boost_factor"] = out["holiday_boost_factor"].fillna(1.0).astype(float)
    out["promo_flag"] = out["promo_flag"].fillna(0).astype(int)
    out["discount_pct"] = out["discount_pct"].fillna(0.0).astype(float)

    base_price = out["base_price"].astype(float).clip(lower=1e-6)
    out["observed_price"] = out["observed_price"].astype(float)
    out["base_price"] = base_price
    out["price_ratio"] = (out["observed_price"] / base_price).astype(float)
    out["shelf_life_days"] = out["shelf_life_days"].astype(int)

    out["temp_c"] = out["temp_c"].astype(float)
    out["humidity_pct"] = out["humidity_pct"].astype(float)
    out["rainfall_mm"] = out["rainfall_mm"].astype(float)
    return out


def build_forecast_features(
    preprocessed_df: pd.DataFrame,
    drop_warmup_rows: bool = True,
) -> pd.DataFrame:
    """Build strictly causal lag, rolling, calendar, weather, and inventory features.

    All lag and rolling features use `.shift(k)` with `k >= 1` within each
    `(store_id, sku_id)` series sorted chronologically by `date`.
    """
    assert_no_ground_truth_columns(preprocessed_df, "preprocessed_features_input")

    df = preprocessed_df.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
    df = add_calendar_price_weather_features(df)

    grp = df.groupby(["store_id", "sku_id"], sort=False)

    # Demand lags (causal target_demand series)
    for lag in (1, 7, 14, 28):
        df[f"sales_lag_{lag}"] = grp["target_demand"].shift(lag)

    # Raw observed sales lags & same-weekday 4-week baseline
    df["raw_sales_lag_1"] = grp["observed_units_sold"].shift(1)
    df["raw_sales_lag_7"] = grp["observed_units_sold"].shift(7)
    weekday_lags = pd.concat([grp["observed_units_sold"].shift(d) for d in (7, 14, 21, 28)], axis=1)
    df["same_weekday_avg_4w"] = weekday_lags.mean(axis=1)

    # Rolling demand averages & volatility (strictly shifted by 1 day)
    for window in (7, 14, 28):
        df[f"rolling_mean_{window}"] = grp["target_demand"].transform(
            lambda s, w=window: s.shift(1).rolling(w, min_periods=1).mean()
        )
    df["rolling_std_7"] = (
        grp["target_demand"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=2).std())
        .fillna(0.0)
    )

    # Causal observed inventory availability indicators (strictly from <= t-1)
    df["inventory_lag_1"] = grp["closing_stock_observed"].shift(1)
    df["rolling_avg_stock_7d"] = grp["closing_stock_observed"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    df["stockout_rate_7d"] = grp["is_stockout_censored"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )

    if drop_warmup_rows:
        df = df.dropna(subset=["sales_lag_28", "same_weekday_avg_4w"]).reset_index(drop=True)

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    return df


def build_recursive_step_features(
    step_context_df: pd.DataFrame,
    demand_histories: dict[tuple[str, str], list[float]],
    raw_sales_histories: dict[tuple[str, str], list[float]],
    inventory_stats: dict[tuple[str, str], tuple[float, float, float]],
) -> pd.DataFrame:
    """Construct causal feature rows for a single future forecast date across all pairs."""
    df = add_calendar_price_weather_features(step_context_df)

    lag1, lag7, lag14, lag28 = [], [], [], []
    raw_lag1, raw_lag7 = [], []
    roll7, roll14, roll28, roll_std7, weekday_avg = [], [], [], [], []
    inv_lag1, avg_stock_7d, stockout_rate_7d = [], [], []

    for row in df.itertuples(index=False):
        key = (str(row.store_id), str(row.sku_id))
        hist = demand_histories[key]
        raw_hist = raw_sales_histories[key]
        last_stock, stock_7d, so_rate_7d = inventory_stats[key]

        lag1.append(hist[-1])
        lag7.append(hist[-7])
        lag14.append(hist[-14])
        lag28.append(hist[-28])

        raw_lag1.append(raw_hist[-1])
        raw_lag7.append(raw_hist[-7])

        w7 = hist[-7:]
        w14 = hist[-14:]
        w28 = hist[-28:]
        roll7.append(float(np.mean(w7)))
        roll14.append(float(np.mean(w14)))
        roll28.append(float(np.mean(w28)))
        roll_std7.append(float(np.std(w7, ddof=1)) if len(w7) > 1 else 0.0)

        weekday_vals = [raw_hist[-d] for d in (7, 14, 21, 28) if len(raw_hist) >= d]
        weekday_avg.append(float(np.mean(weekday_vals)) if weekday_vals else float(np.mean(w7)))

        inv_lag1.append(last_stock)
        avg_stock_7d.append(stock_7d)
        stockout_rate_7d.append(so_rate_7d)

    df["sales_lag_1"] = lag1
    df["sales_lag_7"] = lag7
    df["sales_lag_14"] = lag14
    df["sales_lag_28"] = lag28
    df["raw_sales_lag_1"] = raw_lag1
    df["raw_sales_lag_7"] = raw_lag7
    df["rolling_mean_7"] = roll7
    df["rolling_mean_14"] = roll14
    df["rolling_mean_28"] = roll28
    df["rolling_std_7"] = roll_std7
    df["same_weekday_avg_4w"] = weekday_avg
    df["inventory_lag_1"] = inv_lag1
    df["rolling_avg_stock_7d"] = avg_stock_7d
    df["stockout_rate_7d"] = stockout_rate_7d

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    return df
