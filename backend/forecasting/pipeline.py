"""End-to-end demand forecasting workflow pipeline."""

from __future__ import annotations

from datetime import date

import pandas as pd

from data.features import FeatureEngineer
from forecasting.base import BaseForecaster, ForecastResult


class ForecastPipeline:
    """Coordinates feature preparation, quantile model training, and 7-day inference."""

    def __init__(
        self,
        forecaster: BaseForecaster | None = None,
        feature_engineer: FeatureEngineer | None = None,
    ) -> None:
        self.forecaster = forecaster
        self.feature_engineer = feature_engineer

    def train(self, sales_df: pd.DataFrame | None = None, products_df: pd.DataFrame | None = None) -> None:
        """Run observed preprocessing, feature engineering, chronological training, and evaluation."""
        del sales_df, products_df
        from forecasting.train import train_quantile_forecaster

        output = train_quantile_forecaster()
        if self.forecaster is not None and hasattr(self.forecaster, "quantile_model"):
            self.forecaster.quantile_model = output.forecaster

    def generate_forecasts(
        self,
        sales_df: pd.DataFrame | None = None,
        horizon_days: int = 7,
        as_of_date: date | None = None,
        products_df: pd.DataFrame | None = None,
    ) -> list[ForecastResult]:
        """Generate structured store-SKU 7-day probabilistic demand forecasts."""
        del sales_df, as_of_date, products_df
        from forecasting.predict import generate_seven_day_forecasts

        forecast_df = generate_seven_day_forecasts(horizon_days=horizon_days)
        results: list[ForecastResult] = []
        for (store_id, sku_id), group in forecast_df.groupby(["store_id", "sku_id"], sort=True):
            results.append(
                ForecastResult(
                    store_id=str(store_id),
                    sku_id=str(sku_id),
                    forecast_df=group.reset_index(drop=True),
                    model_name=str(group["model_version"].iloc[0]),
                )
            )
        return results
