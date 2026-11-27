"""Abstract contracts and data models for demand forecasting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ForecastRequest:
    """Parameters defining a store-SKU demand forecast query."""

    store_id: str
    sku_id: str
    horizon_days: int
    as_of_date: date


@dataclass(frozen=True)
class ForecastResult:
    """Standardized forecast output returned by forecasting models."""

    store_id: str
    sku_id: str
    forecast_df: pd.DataFrame
    model_name: str
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseForecaster(ABC):
    """Abstract base class for demand forecasting models."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable identifier for the forecasting model."""

    @abstractmethod
    def fit(self, features_df: pd.DataFrame, target_col: str = "units_sold") -> None:
        """Train the forecasting model on engineered historical features."""

    @abstractmethod
    def predict(self, features_df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
        """Generate multi-day demand predictions for the requested horizon."""

    @abstractmethod
    def save(self, artifact_path: Path) -> Path:
        """Persist trained model weights and metadata to disk."""

    @classmethod
    @abstractmethod
    def load(cls, artifact_path: Path) -> BaseForecaster:
        """Load a serialized forecaster instance from disk."""
