"""Feature engineering transforms for demand forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters defining temporal and lag features."""

    lag_windows: tuple[int, ...] = (1, 7, 14, 28)
    rolling_windows: tuple[int, ...] = (7, 14, 28)


class FeatureEngineer:
    """Builds calendar, lag, rolling, and price/promo features for LightGBM."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()

    def build_calendar_features(self, df: pd.DataFrame, date_col: str = "observation_date") -> pd.DataFrame:
        """Add day-of-week, seasonality, and weekend indicator columns."""
        raise NotImplementedError("Calendar feature generation is not implemented yet.")

    def build_lag_features(self, df: pd.DataFrame, target_col: str = "units_sold") -> pd.DataFrame:
        """Add grouped lag and rolling demand statistics per store and SKU."""
        raise NotImplementedError("Lag and rolling feature generation is not implemented yet.")

    def build_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add discount depth, price ratio, and promotional flag interactions."""
        raise NotImplementedError("Price and promo feature generation is not implemented yet.")

    def transform(self, sales_df: pd.DataFrame, products_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Run the full feature engineering pipeline to produce model-ready rows."""
        raise NotImplementedError("Full feature transform pipeline is not implemented yet.")
