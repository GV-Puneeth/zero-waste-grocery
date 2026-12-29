"""Data validation, cleaning, and normalization routines."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


class DataPreprocessor:
    """Standardizes schemas, dates, missing values, and outliers across tables."""

    REQUIRED_PRODUCT_COLUMNS = ("sku_id", "name", "category", "unit_cost", "base_price", "shelf_life_days")
    REQUIRED_INVENTORY_COLUMNS = ("batch_id", "sku_id", "store_id", "quantity_on_hand", "expiry_date")
    REQUIRED_SALES_COLUMNS = ("observation_date", "store_id", "sku_id", "units_sold", "price")

    @staticmethod
    def validate_columns(df: pd.DataFrame, required_columns: Iterable[str], dataset_name: str) -> None:
        """Verify that required columns exist on a DataFrame before processing."""
        missing = sorted(set(required_columns) - set(df.columns))
        if missing:
            raise ValueError(f"{dataset_name} is missing required columns: {', '.join(missing)}")

    def clean_products(self, products_df: pd.DataFrame) -> pd.DataFrame:
        """Validate and normalize product master records."""
        raise NotImplementedError("Product preprocessing is not implemented yet.")

    def clean_inventory(self, inventory_df: pd.DataFrame) -> pd.DataFrame:
        """Validate and normalize lot-level inventory snapshots."""
        raise NotImplementedError("Inventory preprocessing is not implemented yet.")

    def clean_sales(self, sales_df: pd.DataFrame) -> pd.DataFrame:
        """Validate, sort, and clean historical daily sales time series."""
        raise NotImplementedError("Sales preprocessing is not implemented yet.")
