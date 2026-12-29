"""Data ingestion, validation, preprocessing, and feature engineering package."""

from __future__ import annotations

from typing import Any

from data.features import FeatureEngineer
from data.loader import BaseDataLoader, CSVDataLoader
from data.preprocessor import DataPreprocessor
from data.products import (
    MYSURU_STORES,
    PRODUCT_CATALOG,
    ProductSpec,
    StoreSpec,
    get_products,
    get_products_df,
    get_stores,
    get_stores_df,
)
from data.schemas import (
    DatasetBundle,
    InventoryBatch,
    ProductRecord,
    SalesObservation,
)

__all__ = [
    "BaseDataLoader",
    "CSVDataLoader",
    "DataPreprocessor",
    "DatasetBundle",
    "FeatureEngineer",
    "InventoryBatch",
    "MYSURU_STORES",
    "PRODUCT_CATALOG",
    "ProductRecord",
    "ProductSpec",
    "RetailDataSimulator",
    "SalesObservation",
    "SimulationConfig",
    "SimulationResult",
    "StoreSpec",
    "get_products",
    "get_products_df",
    "get_stores",
    "get_stores_df",
]


def __getattr__(name: str) -> Any:
    """Lazily expose simulator symbols so `python -m data.simulator` avoids runpy warnings."""
    if name in {"RetailDataSimulator", "SimulationConfig", "SimulationResult"}:
        from data import simulator

        return getattr(simulator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
