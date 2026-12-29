"""Demand forecasting package for Zero-Waste Grocery."""

from __future__ import annotations

from typing import Any

from forecasting.base import BaseForecaster, ForecastRequest, ForecastResult
from forecasting.evaluation import QuantileEvaluationReport, evaluate_quantile_predictions
from forecasting.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, build_forecast_features
from forecasting.lgbm_forecaster import LightGBMForecaster
from forecasting.model import QuantileLightGBMForecaster, QuantileModelConfig
from forecasting.pipeline import ForecastPipeline
from forecasting.preprocessing import (
    ObservedDataPreprocessor,
    PreprocessingConfig,
    PreprocessingReport,
    PreprocessingResult,
    assert_no_ground_truth_columns,
)

__all__ = [
    "BaseForecaster",
    "CATEGORICAL_FEATURES",
    "FEATURE_COLUMNS",
    "ForecastPipeline",
    "ForecastRequest",
    "ForecastResult",
    "LightGBMForecaster",
    "ObservedDataPreprocessor",
    "PreprocessingConfig",
    "PreprocessingReport",
    "PreprocessingResult",
    "QuantileEvaluationReport",
    "QuantileLightGBMForecaster",
    "QuantileModelConfig",
    "assert_no_ground_truth_columns",
    "build_forecast_features",
    "evaluate_quantile_predictions",
    "generate_seven_day_forecasts",
    "train_quantile_forecaster",
]


def __getattr__(name: str) -> Any:
    """Lazily expose CLI entrypoints so `python -m forecasting.train|predict` avoids runpy warnings."""
    if name == "train_quantile_forecaster":
        from forecasting.train import train_quantile_forecaster

        return train_quantile_forecaster
    if name == "generate_seven_day_forecasts":
        from forecasting.predict import generate_seven_day_forecasts

        return generate_seven_day_forecasts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
