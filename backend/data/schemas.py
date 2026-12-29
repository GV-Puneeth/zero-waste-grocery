"""Canonical domain data contracts for grocery inventory and sales."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class ProductRecord:
    """Master SKU metadata for a perishable or packaged grocery product."""

    sku_id: str
    name: str
    category: str
    unit_cost: float
    base_price: float
    shelf_life_days: int
    storage_temp_zone: str = "chilled"
    reorder_cycle_days: int = 3


@dataclass(frozen=True)
class InventoryBatch:
    """Lot-level stock record tracking expiration and current pricing."""

    batch_id: str
    sku_id: str
    store_id: str
    quantity_on_hand: float
    received_date: date
    expiry_date: date
    unit_cost: float
    current_price: float


@dataclass(frozen=True)
class SalesObservation:
    """Daily SKU-store demand and promotional observation."""

    observation_date: date
    store_id: str
    sku_id: str
    units_sold: float
    price: float
    promo_flag: bool = False


@dataclass(frozen=True)
class DatasetBundle:
    """Container bundling raw or preprocessed tabular datasets."""

    products: pd.DataFrame
    inventory: pd.DataFrame
    sales: pd.DataFrame
