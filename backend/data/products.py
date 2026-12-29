"""Mysuru store network and 14-SKU grocery product catalog definitions."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from data.schemas import ProductRecord


@dataclass(frozen=True)
class StoreSpec:
    """Metadata and demand profile for a simulated Mysuru grocery store."""

    store_id: str
    store_name: str
    neighborhood: str
    store_format: str
    demand_multiplier: float
    reorder_bias: float


@dataclass(frozen=True)
class ProductSpec:
    """Master specification for a grocery SKU used by the retail simulator."""

    sku_id: str
    name: str
    category: str
    unit: str
    purchase_price: float
    selling_price: float
    shelf_life_days: int
    storage_requirements: str
    storage_temp_zone: str
    base_daily_demand: float
    temp_sensitivity: float
    rain_sensitivity: float
    promo_elasticity: float
    reorder_cycle_days: int

    def to_product_record(self) -> ProductRecord:
        """Convert simulator catalog item to canonical ProductRecord schema."""
        return ProductRecord(
            sku_id=self.sku_id,
            name=self.name,
            category=self.category,
            unit_cost=self.purchase_price,
            base_price=self.selling_price,
            shelf_life_days=self.shelf_life_days,
            storage_temp_zone=self.storage_temp_zone,
            reorder_cycle_days=self.reorder_cycle_days,
        )


MYSURU_STORES: tuple[StoreSpec, ...] = (
    StoreSpec(
        store_id="STR-01",
        store_name="Mysuru Central",
        neighborhood="Devaraja Mohalla",
        store_format="Flagship Urban",
        demand_multiplier=1.35,
        reorder_bias=1.08,
    ),
    StoreSpec(
        store_id="STR-02",
        store_name="Kuvempunagar",
        neighborhood="Kuvempunagar",
        store_format="Residential Supermarket",
        demand_multiplier=1.18,
        reorder_bias=1.05,
    ),
    StoreSpec(
        store_id="STR-03",
        store_name="Vijayanagar",
        neighborhood="Vijayanagar 2nd Stage",
        store_format="Neighborhood Supermarket",
        demand_multiplier=1.08,
        reorder_bias=1.02,
    ),
    StoreSpec(
        store_id="STR-04",
        store_name="Hebbal",
        neighborhood="Hebbal Industrial Area",
        store_format="Express Market",
        demand_multiplier=0.92,
        reorder_bias=0.96,
    ),
    StoreSpec(
        store_id="STR-05",
        store_name="Saraswathipuram",
        neighborhood="Saraswathipuram",
        store_format="Neighborhood Market",
        demand_multiplier=1.12,
        reorder_bias=1.04,
    ),
    StoreSpec(
        store_id="STR-06",
        store_name="Jayalakshmipuram",
        neighborhood="Jayalakshmipuram",
        store_format="Urban Fresh Market",
        demand_multiplier=1.02,
        reorder_bias=1.00,
    ),
)


PRODUCT_CATALOG: tuple[ProductSpec, ...] = (
    # Dairy (5)
    ProductSpec(
        sku_id="SKU-001",
        name="Milk",
        category="Dairy",
        unit="500ml pouch",
        purchase_price=24.0,
        selling_price=28.0,
        shelf_life_days=2,
        storage_requirements="Chilled (2-4°C)",
        storage_temp_zone="chilled",
        base_daily_demand=46.0,
        temp_sensitivity=0.14,
        rain_sensitivity=-0.04,
        promo_elasticity=0.90,
        reorder_cycle_days=1,
    ),
    ProductSpec(
        sku_id="SKU-002",
        name="Curd",
        category="Dairy",
        unit="400g cup",
        purchase_price=28.0,
        selling_price=36.0,
        shelf_life_days=4,
        storage_requirements="Chilled (2-4°C)",
        storage_temp_zone="chilled",
        base_daily_demand=32.0,
        temp_sensitivity=0.22,
        rain_sensitivity=-0.08,
        promo_elasticity=1.15,
        reorder_cycle_days=2,
    ),
    ProductSpec(
        sku_id="SKU-003",
        name="Paneer",
        category="Dairy",
        unit="200g pack",
        purchase_price=72.0,
        selling_price=95.0,
        shelf_life_days=5,
        storage_requirements="Chilled (0-4°C)",
        storage_temp_zone="chilled",
        base_daily_demand=16.0,
        temp_sensitivity=0.05,
        rain_sensitivity=0.04,
        promo_elasticity=1.40,
        reorder_cycle_days=2,
    ),
    ProductSpec(
        sku_id="SKU-004",
        name="Butter",
        category="Dairy",
        unit="100g pack",
        purchase_price=46.0,
        selling_price=58.0,
        shelf_life_days=45,
        storage_requirements="Refrigerated (2-6°C)",
        storage_temp_zone="chilled",
        base_daily_demand=14.0,
        temp_sensitivity=0.03,
        rain_sensitivity=0.02,
        promo_elasticity=1.25,
        reorder_cycle_days=7,
    ),
    ProductSpec(
        sku_id="SKU-005",
        name="Cheese",
        category="Dairy",
        unit="200g block",
        purchase_price=98.0,
        selling_price=130.0,
        shelf_life_days=60,
        storage_requirements="Refrigerated (2-6°C)",
        storage_temp_zone="chilled",
        base_daily_demand=11.0,
        temp_sensitivity=0.02,
        rain_sensitivity=0.03,
        promo_elasticity=1.35,
        reorder_cycle_days=7,
    ),
    # Bakery (4)
    ProductSpec(
        sku_id="SKU-006",
        name="Bread",
        category="Bakery",
        unit="400g loaf",
        purchase_price=32.0,
        selling_price=45.0,
        shelf_life_days=3,
        storage_requirements="Ambient Cool & Dry (18-24°C)",
        storage_temp_zone="ambient",
        base_daily_demand=28.0,
        temp_sensitivity=-0.04,
        rain_sensitivity=0.06,
        promo_elasticity=1.10,
        reorder_cycle_days=1,
    ),
    ProductSpec(
        sku_id="SKU-007",
        name="Bun",
        category="Bakery",
        unit="4-piece pack",
        purchase_price=20.0,
        selling_price=30.0,
        shelf_life_days=2,
        storage_requirements="Ambient Cool & Dry (18-24°C)",
        storage_temp_zone="ambient",
        base_daily_demand=22.0,
        temp_sensitivity=-0.03,
        rain_sensitivity=0.08,
        promo_elasticity=1.20,
        reorder_cycle_days=1,
    ),
    ProductSpec(
        sku_id="SKU-008",
        name="Cake",
        category="Bakery",
        unit="300g box",
        purchase_price=110.0,
        selling_price=165.0,
        shelf_life_days=4,
        storage_requirements="Chilled Display (4-6°C)",
        storage_temp_zone="chilled",
        base_daily_demand=10.0,
        temp_sensitivity=-0.02,
        rain_sensitivity=0.05,
        promo_elasticity=1.50,
        reorder_cycle_days=2,
    ),
    ProductSpec(
        sku_id="SKU-009",
        name="Puffs",
        category="Bakery",
        unit="2-piece pack",
        purchase_price=14.0,
        selling_price=25.0,
        shelf_life_days=2,
        storage_requirements="Ambient Bakery Display (18-22°C)",
        storage_temp_zone="ambient",
        base_daily_demand=26.0,
        temp_sensitivity=-0.05,
        rain_sensitivity=0.14,
        promo_elasticity=1.30,
        reorder_cycle_days=1,
    ),
    # Produce (5)
    ProductSpec(
        sku_id="SKU-010",
        name="Tomato",
        category="Produce",
        unit="1kg",
        purchase_price=24.0,
        selling_price=38.0,
        shelf_life_days=5,
        storage_requirements="Cool Ventilated Crate (10-14°C)",
        storage_temp_zone="produce_cool",
        base_daily_demand=38.0,
        temp_sensitivity=0.06,
        rain_sensitivity=-0.06,
        promo_elasticity=1.25,
        reorder_cycle_days=2,
    ),
    ProductSpec(
        sku_id="SKU-011",
        name="Banana",
        category="Produce",
        unit="1kg bunch",
        purchase_price=34.0,
        selling_price=50.0,
        shelf_life_days=4,
        storage_requirements="Ambient Cool & Dry (14-18°C)",
        storage_temp_zone="ambient",
        base_daily_demand=32.0,
        temp_sensitivity=0.10,
        rain_sensitivity=-0.05,
        promo_elasticity=1.20,
        reorder_cycle_days=2,
    ),
    ProductSpec(
        sku_id="SKU-012",
        name="Apple",
        category="Produce",
        unit="1kg",
        purchase_price=125.0,
        selling_price=170.0,
        shelf_life_days=14,
        storage_requirements="Chilled Produce (2-5°C)",
        storage_temp_zone="chilled",
        base_daily_demand=18.0,
        temp_sensitivity=0.04,
        rain_sensitivity=-0.03,
        promo_elasticity=1.35,
        reorder_cycle_days=4,
    ),
    ProductSpec(
        sku_id="SKU-013",
        name="Spinach",
        category="Produce",
        unit="250g bunch",
        purchase_price=14.0,
        selling_price=24.0,
        shelf_life_days=2,
        storage_requirements="Crisper Chilled (2-4°C)",
        storage_temp_zone="chilled",
        base_daily_demand=24.0,
        temp_sensitivity=0.08,
        rain_sensitivity=-0.10,
        promo_elasticity=1.15,
        reorder_cycle_days=1,
    ),
    ProductSpec(
        sku_id="SKU-014",
        name="Potato",
        category="Produce",
        unit="1kg",
        purchase_price=24.0,
        selling_price=36.0,
        shelf_life_days=21,
        storage_requirements="Dry Dark Ventilated (12-16°C)",
        storage_temp_zone="ambient",
        base_daily_demand=35.0,
        temp_sensitivity=0.01,
        rain_sensitivity=0.02,
        promo_elasticity=1.05,
        reorder_cycle_days=5,
    ),
)


def get_stores() -> tuple[StoreSpec, ...]:
    """Return the six configured Mysuru grocery stores."""
    return MYSURU_STORES


def get_products() -> tuple[ProductSpec, ...]:
    """Return the fourteen configured grocery products."""
    return PRODUCT_CATALOG


def get_stores_df() -> pd.DataFrame:
    """Return the Mysuru store catalog as a DataFrame."""
    return pd.DataFrame(
        [
            {
                "store_id": store.store_id,
                "store_name": store.store_name,
                "neighborhood": store.neighborhood,
                "store_format": store.store_format,
                "demand_multiplier": store.demand_multiplier,
                "reorder_bias": store.reorder_bias,
            }
            for store in MYSURU_STORES
        ]
    )


def get_products_df() -> pd.DataFrame:
    """Return the 14-SKU grocery product catalog as a DataFrame."""
    return pd.DataFrame(
        [
            {
                "sku_id": item.sku_id,
                "name": item.name,
                "category": item.category,
                "unit": item.unit,
                "purchase_price": item.purchase_price,
                "selling_price": item.selling_price,
                "unit_cost": item.purchase_price,
                "base_price": item.selling_price,
                "shelf_life_days": item.shelf_life_days,
                "storage_requirements": item.storage_requirements,
                "storage_temp_zone": item.storage_temp_zone,
                "reorder_cycle_days": item.reorder_cycle_days,
            }
            for item in PRODUCT_CATALOG
        ]
    )
