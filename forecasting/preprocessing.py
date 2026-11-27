"""Observed-only preprocessing pipeline for LightGBM demand forecasting.

Censoring & Outlier Treatment Notes
-----------------------------------
1. Stockout-censored sales:
   Observed sales underestimate true customer demand whenever stock runs out.
   We detect stockout-affected records solely from observable indicators
   (`stockout_flag == 1` or `closing_stock_observed <= 0`). For training targets,
   we build a causal reference from strictly *prior* uncensored same-SKU-store
   history (recent same-weekday uncensored mean/median and prior 28-day 75th
   percentile) and set `target_demand = max(cleaned_sales, causal_ref)` while
   assigning reduced sample weight (`0.70` vs `1.0`) to censored records.
   Limitation: If sustained stockouts happen repeatedly across peak festivals,
   prior uncensored records can still under-represent peak demand magnitude.
2. Outliers:
   Extreme single-day surges on non-holiday, non-promo, non-weekend days are
   softened relative to a causal 28-day rolling median, while genuine holiday,
   weekend, and promotional spikes are preserved unmodified.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.preprocessor import DataPreprocessor

FORBIDDEN_GROUND_TRUTH_COLUMNS: frozenset[str] = frozenset(
    {
        "true_demand",
        "true_units_sold",
        "true_lost_demand",
        "true_spoilage_units",
        "true_opening_stock",
        "true_received_qty",
        "true_closing_stock",
        "true_waste_cost",
        "true_lost_revenue",
        "true_sold_qty",
        "true_spoiled_qty",
        "true_remaining_qty",
    }
)


def assert_no_ground_truth_columns(df: pd.DataFrame, table_name: str = "dataset") -> None:
    """Reject any dataset containing ground-truth fields to guarantee strict isolation."""
    leaked = sorted(set(df.columns) & FORBIDDEN_GROUND_TRUTH_COLUMNS)
    if leaked:
        raise ValueError(
            f"Ground-truth leakage detected in {table_name}: {', '.join(leaked)}. "
            "Forecasting may only use strictly observed data."
        )


@dataclass(frozen=True)
class PreprocessingConfig:
    """Parameters governing observed time-series cleaning and censoring handling."""

    censored_sample_weight: float = 0.70
    non_spike_outlier_multiplier: float = 4.5
    min_outlier_threshold: float = 12.0


@dataclass(frozen=True)
class PreprocessingReport:
    """Audit summary of observed data preprocessing actions."""

    raw_rows: int
    cleaned_rows: int
    duplicates_removed: int
    missing_calendar_rows_filled: int
    outliers_adjusted: int
    censored_rows: int
    eligible_uncensored_rows: int
    store_count: int
    product_count: int
    min_date: str
    max_date: str


@dataclass(frozen=True)
class PreprocessingResult:
    """Output bundle containing preprocessed observed DataFrame and audit report."""

    data: pd.DataFrame
    report: PreprocessingReport


class ObservedDataPreprocessor:
    """Cleans, validates, and prepares strictly observed historical datasets."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def preprocess(
        self,
        sales_df: pd.DataFrame,
        inventory_df: pd.DataFrame,
        stores_df: pd.DataFrame,
        products_df: pd.DataFrame,
        weather_df: pd.DataFrame | None = None,
        holidays_df: pd.DataFrame | None = None,
        promotions_df: pd.DataFrame | None = None,
    ) -> PreprocessingResult:
        """Validate, deduplicate, align chronologically, and treat stockout-censored rows."""
        for name, df in (
            ("sales", sales_df),
            ("inventory", inventory_df),
            ("stores", stores_df),
            ("products", products_df),
        ):
            assert_no_ground_truth_columns(df, name)

        DataPreprocessor.validate_columns(
            sales_df,
            ("date", "store_id", "sku_id", "observed_units_sold", "stockout_flag", "observed_price"),
            "observed_sales",
        )
        DataPreprocessor.validate_columns(
            inventory_df,
            ("date", "store_id", "sku_id", "opening_stock_observed", "closing_stock_observed"),
            "observed_inventory",
        )
        DataPreprocessor.validate_columns(stores_df, ("store_id", "store_name"), "stores")
        DataPreprocessor.validate_columns(
            products_df, ("sku_id", "name", "category", "shelf_life_days"), "products"
        )

        sales = sales_df.copy()
        inventory = inventory_df.copy()
        stores = stores_df.drop_duplicates(subset=["store_id"]).copy()
        products = products_df.drop_duplicates(subset=["sku_id"]).copy()

        sales["date"] = pd.to_datetime(sales["date"]).dt.normalize()
        inventory["date"] = pd.to_datetime(inventory["date"]).dt.normalize()

        raw_rows = len(sales)
        sales = sales.sort_values(["store_id", "sku_id", "date"])
        sales_dedup = sales.drop_duplicates(subset=["date", "store_id", "sku_id"], keep="last")
        duplicates_removed = raw_rows - len(sales_dedup)

        inventory = inventory.sort_values(["store_id", "sku_id", "date"]).drop_duplicates(
            subset=["date", "store_id", "sku_id"], keep="last"
        )

        # Build complete store x product x date panel to ensure contiguous daily time series
        min_dt = sales_dedup["date"].min()
        max_dt = sales_dedup["date"].max()
        all_dates = pd.date_range(start=min_dt, end=max_dt, freq="D")
        pair_index = pd.MultiIndex.from_product(
            [sorted(stores["store_id"].unique()), sorted(products["sku_id"].unique()), all_dates],
            names=["store_id", "sku_id", "date"],
        )
        panel = pair_index.to_frame(index=False)

        merged = panel.merge(sales_dedup, on=["store_id", "sku_id", "date"], how="left")
        missing_calendar_rows_filled = int(merged["observed_units_sold"].isna().sum())
        merged["is_missing_imputed"] = merged["observed_units_sold"].isna().astype(int)

        merged = merged.merge(
            inventory[["date", "store_id", "sku_id", "opening_stock_observed", "received_qty_posted", "closing_stock_observed"]],
            on=["store_id", "sku_id", "date"],
            how="left",
        )
        merged = merged.merge(stores[["store_id", "store_name"]], on="store_id", how="left")

        prod_cols = ["sku_id", "name", "category", "shelf_life_days"]
        price_col = "selling_price" if "selling_price" in products.columns else "base_price"
        if price_col in products.columns:
            prod_cols.append(price_col)
        merged = merged.merge(products[prod_cols].rename(columns={"name": "product_name"}), on="sku_id", how="left")

        if "base_price" not in merged.columns:
            merged["base_price"] = merged.get(price_col, 0.0)
        elif price_col in merged.columns and price_col != "base_price":
            merged["base_price"] = merged["base_price"].fillna(merged[price_col])

        # Missing value handling for numeric and binary sales/inventory columns
        merged["observed_units_sold"] = merged["observed_units_sold"].fillna(0.0).clip(lower=0.0)
        merged["stockout_flag"] = merged["stockout_flag"].fillna(0).astype(int)
        merged["promo_flag"] = merged["promo_flag"].fillna(0).astype(int)
        merged["discount_pct"] = merged["discount_pct"].fillna(0.0).clip(lower=0.0, upper=1.0)
        merged["observed_price"] = merged["observed_price"].fillna(merged["base_price"]).clip(lower=0.0)
        merged["opening_stock_observed"] = merged["opening_stock_observed"].fillna(0.0).clip(lower=0.0)
        merged["received_qty_posted"] = merged["received_qty_posted"].fillna(0.0).clip(lower=0.0)
        merged["closing_stock_observed"] = merged["closing_stock_observed"].fillna(0.0).clip(lower=0.0)

        # Merge weather (observed historical, imputed strictly along calendar date order)
        if weather_df is not None and not weather_df.empty:
            assert_no_ground_truth_columns(weather_df, "weather")
            weather = weather_df.copy()
            weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
            weather = (
                weather.drop_duplicates(subset=["date"])
                .set_index("date")
                .reindex(all_dates)
                .rename_axis("date")
                .reset_index()
                .sort_values("date")
            )
            for col in ("temp_c", "humidity_pct", "rainfall_mm"):
                weather[col] = weather[col].ffill().bfill()
                weather[col] = weather[col].fillna(float(weather[col].median()) if weather[col].notna().any() else 0.0)
            weather["weather_condition"] = weather["weather_condition"].ffill().bfill().fillna("Sunny")
            merged = merged.merge(
                weather[["date", "temp_c", "humidity_pct", "rainfall_mm", "weather_condition"]],
                on="date",
                how="left",
            )
        else:
            merged["temp_c"] = 26.0
            merged["humidity_pct"] = 65.0
            merged["rainfall_mm"] = 0.0
            merged["weather_condition"] = "Sunny"

        # Merge holidays
        if holidays_df is not None and not holidays_df.empty:
            assert_no_ground_truth_columns(holidays_df, "holidays")
            holidays = holidays_df.copy()
            holidays["date"] = pd.to_datetime(holidays["date"]).dt.normalize()
            holidays = holidays.drop_duplicates(subset=["date"])
            merged = merged.merge(
                holidays[["date", "demand_boost_factor"]]
                .rename(columns={"demand_boost_factor": "holiday_boost_factor"})
                .assign(is_holiday=1),
                on="date",
                how="left",
            )
            merged["is_holiday"] = merged["is_holiday"].fillna(0).astype(int)
            merged["holiday_boost_factor"] = merged["holiday_boost_factor"].fillna(1.0)
        else:
            merged["is_holiday"] = 0
            merged["holiday_boost_factor"] = 1.0

        # Merge scheduled promotions (fills any missing promo metadata cleanly)
        if promotions_df is not None and not promotions_df.empty:
            assert_no_ground_truth_columns(promotions_df, "promotions")
            promos = promotions_df.copy()
            promos["date"] = pd.to_datetime(promos["date"]).dt.normalize()
            promos = promos.drop_duplicates(subset=["date", "store_id", "sku_id"])
            merged = merged.merge(
                promos[["date", "store_id", "sku_id", "discount_pct"]].rename(
                    columns={"discount_pct": "scheduled_discount_pct"}
                ),
                on=["date", "store_id", "sku_id"],
                how="left",
            )
            merged["discount_pct"] = merged["discount_pct"].where(
                merged["discount_pct"] > 0.0,
                merged["scheduled_discount_pct"].fillna(0.0),
            )
            merged["promo_flag"] = ((merged["promo_flag"] == 1) | (merged["discount_pct"] > 0.0)).astype(int)
            merged = merged.drop(columns=["scheduled_discount_pct"])

        # Strict chronological ordering per store & product
        merged = merged.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)

        # Causal outlier smoothing ONLY on calm non-weekend/non-promo/non-holiday days
        is_weekend = merged["date"].dt.day_of_week >= 5
        calm_day = (merged["promo_flag"] == 0) & (merged["is_holiday"] == 0) & (~is_weekend)
        grouped_sales = merged.groupby(["store_id", "sku_id"], sort=False)["observed_units_sold"]
        causal_med_28 = grouped_sales.transform(lambda s: s.shift(1).rolling(28, min_periods=7).median())
        outlier_cap = np.maximum(
            self.config.min_outlier_threshold,
            self.config.non_spike_outlier_multiplier * causal_med_28.fillna(merged["observed_units_sold"]),
        )
        is_outlier = calm_day & causal_med_28.notna() & (merged["observed_units_sold"] > outlier_cap)
        merged["cleaned_sales"] = np.where(is_outlier, outlier_cap, merged["observed_units_sold"])
        merged["is_outlier_adjusted"] = is_outlier.astype(int)

        # Stockout-censoring detection & causal unconstrained demand proxy
        merged["is_stockout_censored"] = (
            (merged["stockout_flag"] == 1) | (merged["closing_stock_observed"] <= 0)
        ).astype(int)

        merged["target_demand"] = self._build_causal_uncensored_target(merged)
        merged["sample_weight"] = np.where(
            merged["is_stockout_censored"] == 1,
            self.config.censored_sample_weight,
            1.0,
        )

        censored_count = int(merged["is_stockout_censored"].sum())
        report = PreprocessingReport(
            raw_rows=raw_rows,
            cleaned_rows=len(merged),
            duplicates_removed=duplicates_removed,
            missing_calendar_rows_filled=missing_calendar_rows_filled,
            outliers_adjusted=int(is_outlier.sum()),
            censored_rows=censored_count,
            eligible_uncensored_rows=len(merged) - censored_count,
            store_count=int(merged["store_id"].nunique()),
            product_count=int(merged["sku_id"].nunique()),
            min_date=min_dt.strftime("%Y-%m-%d"),
            max_date=max_dt.strftime("%Y-%m-%d"),
        )
        return PreprocessingResult(data=merged, report=report)

    @staticmethod
    def _build_causal_uncensored_target(df: pd.DataFrame) -> pd.Series:
        """Estimate causal demand floor for stockout-censored rows using only past observations."""
        uncensored_series = df["cleaned_sales"].where(df["is_stockout_censored"] == 0)
        temp = pd.DataFrame(
            {
                "store_id": df["store_id"],
                "sku_id": df["sku_id"],
                "uncensored": uncensored_series,
            },
            index=df.index,
        )
        grp = temp.groupby(["store_id", "sku_id"], sort=False)["uncensored"]

        # Causal same-weekday prior 4-week reference + prior 28-day 75th percentile
        weekday_refs = pd.concat([grp.shift(lag) for lag in (7, 14, 21, 28)], axis=1).mean(axis=1)
        prior_q75 = grp.transform(lambda s: s.shift(1).rolling(28, min_periods=3).quantile(0.75))
        prior_exp_med = grp.transform(lambda s: s.shift(1).expanding().median())

        causal_ref = weekday_refs.combine_first(prior_q75).combine_first(prior_exp_med).fillna(df["cleaned_sales"])
        # On censored days, true demand >= observed sales; blend with causal upper reference
        blended_ref = np.maximum(causal_ref, prior_q75.fillna(causal_ref))
        return np.where(
            df["is_stockout_censored"] == 1,
            np.maximum(df["cleaned_sales"], blended_ref),
            df["cleaned_sales"],
        )
