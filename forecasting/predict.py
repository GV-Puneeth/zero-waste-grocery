"""7-day recursive probabilistic forecast generation (P10, P50, P90)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import get_settings
from database.connection import DatabaseConnection
from database.db import load_latest_forecast_run, save_7day_forecasts
from forecasting.features import build_recursive_step_features
from forecasting.model import QuantileLightGBMForecaster
from forecasting.preprocessing import ObservedDataPreprocessor
from forecasting.train import load_observed_inputs


def _estimate_future_weather(
    weather_df: pd.DataFrame,
    forecast_date: pd.Timestamp,
) -> tuple[float, float, float, str]:
    """Build a causal weather expectation using only historical observed weather."""
    if weather_df.empty:
        return 26.0, 65.0, 0.0, "Sunny"

    hist = weather_df.copy()
    hist["date"] = pd.to_datetime(hist["date"]).dt.normalize()
    hist = hist.sort_values("date")

    recent = hist.tail(14)
    same_month = hist[hist["date"].dt.month == forecast_date.month]
    if same_month.empty:
        same_month = recent

    temp_c = round(float(0.6 * recent["temp_c"].mean() + 0.4 * same_month["temp_c"].mean()), 1)
    humidity_pct = round(float(0.6 * recent["humidity_pct"].mean() + 0.4 * same_month["humidity_pct"].mean()), 1)
    rainfall_mm = round(float(0.5 * recent["rainfall_mm"].median() + 0.5 * same_month["rainfall_mm"].median()), 1)

    if rainfall_mm >= 18.0:
        condition = "Heavy Rain"
    elif rainfall_mm >= 2.5:
        condition = "Rainy"
    elif temp_c >= 31.5:
        condition = "Hot & Dry"
    elif temp_c <= 23.5:
        condition = "Pleasant"
    else:
        condition = "Sunny"
    return temp_c, humidity_pct, rainfall_mm, condition


def generate_seven_day_forecasts(
    horizon_days: int = 7,
    db_path: Path | None = None,
    csv_dir: Path | None = None,
    artifact_dir: Path | None = None,
    forecast_output_dir: Path | None = None,
    run_id: str | None = None,
    persist_csv: bool = True,
    persist_db: bool = True,
) -> pd.DataFrame:
    """Generate 7-day non-negative P10/P50/P90 forecasts for every Mysuru store-product pair."""
    if horizon_days < 1:
        raise ValueError(f"horizon_days must be >= 1, got {horizon_days}")

    settings = get_settings()
    target_db = Path(db_path) if db_path is not None else settings.database.sqlite_path
    target_artifact_dir = Path(artifact_dir) if artifact_dir is not None else (settings.paths.model_dir / "lightgbm_quantile")
    target_forecast_dir = Path(forecast_output_dir) if forecast_output_dir is not None else (settings.paths.storage_dir / "forecasts")
    target_forecast_dir.mkdir(parents=True, exist_ok=True)

    forecaster = QuantileLightGBMForecaster.load(target_artifact_dir)
    inputs = load_observed_inputs(db_path=target_db, csv_dir=csv_dir)

    preprocessor = ObservedDataPreprocessor()
    prep = preprocessor.preprocess(
        sales_df=inputs["sales"],
        inventory_df=inputs["inventory"],
        stores_df=inputs["stores"],
        products_df=inputs["products"],
        weather_df=inputs["weather"],
        holidays_df=inputs["holidays"],
        promotions_df=inputs["promotions"],
    )
    hist_df = prep.data.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
    as_of_date = pd.to_datetime(hist_df["date"]).max().normalize()

    # Build initial historical buffers strictly up to as_of_date
    demand_histories: dict[tuple[str, str], list[float]] = {}
    raw_sales_histories: dict[tuple[str, str], list[float]] = {}
    inventory_stats: dict[tuple[str, str], tuple[float, float, float]] = {}
    pair_meta: list[dict[str, Any]] = []

    for (store_id, sku_id), group in hist_df.groupby(["store_id", "sku_id"], sort=True):
        key = (str(store_id), str(sku_id))
        demand_histories[key] = group["target_demand"].tail(28).astype(float).tolist()
        raw_sales_histories[key] = group["observed_units_sold"].tail(28).astype(float).tolist()

        last_row = group.iloc[-1]
        last_stock = float(last_row["closing_stock_observed"])
        avg_stock_7d = float(group["closing_stock_observed"].tail(7).mean())
        so_rate_7d = float(group["is_stockout_censored"].tail(7).mean())
        inventory_stats[key] = (last_stock, avg_stock_7d, so_rate_7d)

        pair_meta.append(
            {
                "store_id": str(store_id),
                "store_name": str(last_row["store_name"]),
                "sku_id": str(sku_id),
                "product_name": str(last_row["product_name"]),
                "category": str(last_row["category"]),
                "shelf_life_days": int(last_row["shelf_life_days"]),
                "base_price": float(last_row["base_price"]),
            }
        )

    # Known calendar holidays & scheduled future promotions if present
    holidays_df = inputs["holidays"].copy()
    holiday_lookup: dict[pd.Timestamp, float] = {}
    if not holidays_df.empty:
        holidays_df["date"] = pd.to_datetime(holidays_df["date"]).dt.normalize()
        holiday_lookup = {
            row["date"]: float(row["demand_boost_factor"])
            for _, row in holidays_df.iterrows()
        }

    promotions_df = inputs["promotions"].copy()
    promo_lookup: dict[tuple[pd.Timestamp, str, str], float] = {}
    if not promotions_df.empty:
        promotions_df["date"] = pd.to_datetime(promotions_df["date"]).dt.normalize()
        promo_lookup = {
            (row["date"], str(row["store_id"]), str(row["sku_id"])): float(row["discount_pct"])
            for _, row in promotions_df.iterrows()
        }

    generated_at = datetime.now(timezone.utc).isoformat()
    forecast_frames: list[pd.DataFrame] = []

    for step in range(1, horizon_days + 1):
        target_date = as_of_date + timedelta(days=step)
        temp_c, humidity_pct, rainfall_mm, weather_cond = _estimate_future_weather(inputs["weather"], target_date)
        holiday_boost = holiday_lookup.get(target_date, 1.0)
        is_holiday = int(target_date in holiday_lookup)

        step_rows = []
        for meta in pair_meta:
            discount_pct = promo_lookup.get((target_date, meta["store_id"], meta["sku_id"]), 0.0)
            promo_flag = int(discount_pct > 0.0)
            observed_price = round(meta["base_price"] * (1.0 - discount_pct), 2)
            step_rows.append(
                {
                    **meta,
                    "date": target_date,
                    "is_holiday": is_holiday,
                    "holiday_boost_factor": holiday_boost,
                    "promo_flag": promo_flag,
                    "discount_pct": discount_pct,
                    "observed_price": observed_price,
                    "temp_c": temp_c,
                    "humidity_pct": humidity_pct,
                    "rainfall_mm": rainfall_mm,
                    "weather_condition": weather_cond,
                }
            )

        step_df = pd.DataFrame(step_rows)
        step_features = build_recursive_step_features(
            step_context_df=step_df,
            demand_histories=demand_histories,
            raw_sales_histories=raw_sales_histories,
            inventory_stats=inventory_stats,
        )
        preds = forecaster.predict_quantiles(step_features)

        step_out = pd.DataFrame(
            {
                "forecast_date": target_date.strftime("%Y-%m-%d"),
                "store_id": step_df["store_id"],
                "store_name": step_df["store_name"],
                "sku_id": step_df["sku_id"],
                "product_name": step_df["product_name"],
                "category": step_df["category"],
                "p10_demand": preds["p10_demand"].to_numpy(dtype=float),
                "p50_demand": preds["p50_demand"].to_numpy(dtype=float),
                "p90_demand": preds["p90_demand"].to_numpy(dtype=float),
                "model_version": forecaster.config.model_version,
                "generated_at": generated_at,
            }
        )
        forecast_frames.append(step_out)

        # Recursive update for subsequent steps (h > 1) using median forecast P50
        for row in step_out.itertuples(index=False):
            key = (str(row.store_id), str(row.sku_id))
            p50_val = float(row.p50_demand)
            demand_histories[key] = (demand_histories[key] + [p50_val])[-28:]
            raw_sales_histories[key] = (raw_sales_histories[key] + [p50_val])[-28:]
            # Hold typical store inventory level steady across multi-day horizon to avoid artificial zero-stock decay
            _, avg_stock_7d, so_rate_7d = inventory_stats[key]
            inventory_stats[key] = (avg_stock_7d, avg_stock_7d, so_rate_7d)

    all_forecasts = pd.concat(forecast_frames, ignore_index=True).sort_values(
        ["forecast_date", "store_id", "sku_id"]
    ).reset_index(drop=True)

    # Enforce strict invariants across final frame
    for col in ("p10_demand", "p50_demand", "p90_demand"):
        all_forecasts[col] = np.maximum(all_forecasts[col], 0.0)
    assert (all_forecasts["p10_demand"] <= all_forecasts["p50_demand"]).all()
    assert (all_forecasts["p50_demand"] <= all_forecasts["p90_demand"]).all()

    if persist_csv:
        all_forecasts.to_csv(target_forecast_dir / "latest_7day_forecasts.csv", index=False)

    if persist_db:
        db = DatabaseConnection(target_db)
        effective_run_id = run_id
        if effective_run_id is None:
            latest_run = load_latest_forecast_run(db)
            effective_run_id = (
                str(latest_run["run_id"])
                if latest_run is not None
                else f"forecast_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            )
        save_7day_forecasts(
            db=db,
            run_id=effective_run_id,
            forecasts_df=all_forecasts,
            model_name="lightgbm_quantile",
        )

    return all_forecasts


def main() -> None:
    """CLI entrypoint to generate 7-day probabilistic forecasts and persist outputs."""
    df = generate_seven_day_forecasts(horizon_days=7)
    print(f"Generated {len(df)} forecast rows across {df['store_id'].nunique()} stores and {df['sku_id'].nunique()} products.")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
