"""LightGBM-based demand forecasting implementation wrapping QuantileLightGBMForecaster."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import ForecastConfig
from forecasting.base import BaseForecaster
from forecasting.model import QuantileLightGBMForecaster, QuantileModelConfig


class LightGBMForecaster(BaseForecaster):
    """Adapter exposing QuantileLightGBMForecaster via the BaseForecaster contract."""

    def __init__(self, config: ForecastConfig) -> None:
        self.config = config
        self.quantile_model = QuantileLightGBMForecaster(
            QuantileModelConfig.from_forecast_config(config)
        )

    @property
    def model_name(self) -> str:
        """Return canonical model identifier."""
        return self.quantile_model.config.model_version

    def build_model_params(self) -> dict[str, Any]:
        """Map ForecastConfig values into LightGBM quantile regressor hyperparameters."""
        return {
            "objective": "quantile",
            "quantiles": self.quantile_model.config.quantiles,
            "learning_rate": self.config.learning_rate,
            "num_leaves": self.config.num_leaves,
            "n_estimators": self.config.n_estimators,
            "random_state": self.config.random_seed,
        }

    def fit(self, features_df: pd.DataFrame, target_col: str = "target_demand") -> None:
        """Fit P10/P50/P90 LightGBM quantile models on engineered features."""
        self.quantile_model.fit(features_df, target_col=target_col)

    def predict(self, features_df: pd.DataFrame, horizon_days: int = 7) -> pd.DataFrame:
        """Predict P10, P50, and P90 demand for engineered feature rows."""
        del horizon_days
        return self.quantile_model.predict_quantiles(features_df)

    def save(self, artifact_path: Path) -> Path:
        """Serialize the fitted LightGBM quantile models and metadata."""
        return self.quantile_model.save(artifact_path)

    @classmethod
    def load(cls, artifact_path: Path) -> LightGBMForecaster:
        """Restore a persisted LightGBMForecaster from disk."""
        loaded_qm = QuantileLightGBMForecaster.load(artifact_path)
        cfg = ForecastConfig(
            horizon_days=7,
            learning_rate=loaded_qm.config.learning_rate,
            num_leaves=loaded_qm.config.num_leaves,
            n_estimators=loaded_qm.config.n_estimators,
            random_seed=loaded_qm.config.random_seed,
        )
        wrapper = cls(cfg)
        wrapper.quantile_model = loaded_qm
        return wrapper
