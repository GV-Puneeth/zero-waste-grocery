"""Retail Data Simulator for Zero-Waste Grocery (Mysuru 6 stores x 14 SKUs x 24 months)."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import PROJECT_ROOT
from data.products import (
    ProductSpec,
    StoreSpec,
    get_products,
    get_products_df,
    get_stores,
    get_stores_df,
)
from database.connection import DatabaseConnection


@dataclass(frozen=True)
class SimulationConfig:
    """Reproducible configuration parameters for 24-month retail simulation."""

    end_date: date = date(2026, 11, 27)
    months: int = 24
    seed: int = 42
    output_dir: Path = PROJECT_ROOT / "backend" / "data" / "generated"

    @property
    def start_date(self) -> date:
        """Compute inclusive start date spanning the configured number of months."""
        start_ts = pd.Timestamp(self.end_date) - pd.DateOffset(months=self.months) + pd.Timedelta(days=1)
        return start_ts.date()


@dataclass
class _ActiveLot:
    """Internal mutable lot node tracked in FEFO order during daily simulation."""

    batch_id: str
    received_date: date
    expiry_date: date
    initial_qty: int
    remaining_qty: int
    sold_qty: int = 0
    spoiled_qty: int = 0


@dataclass(frozen=True)
class SimulationResult:
    """Complete container of strictly separated observed and ground-truth datasets."""

    config: SimulationConfig
    stores_df: pd.DataFrame
    products_df: pd.DataFrame
    weather_df: pd.DataFrame
    holidays_df: pd.DataFrame
    promotions_df: pd.DataFrame
    purchase_receipts_df: pd.DataFrame
    observed_sales_df: pd.DataFrame
    observed_inventory_df: pd.DataFrame
    observed_lots_df: pd.DataFrame
    active_batches_df: pd.DataFrame
    ground_truth_demand_df: pd.DataFrame
    ground_truth_lots_df: pd.DataFrame
    saved_paths: dict[str, Path]


class RetailDataSimulator:
    """Simulates 24 months of perishable grocery operations across six Mysuru stores."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()
        self.stores: tuple[StoreSpec, ...] = get_stores()
        self.products: tuple[ProductSpec, ...] = get_products()

    def _build_date_index(self) -> list[date]:
        """Generate ordered daily dates covering the configured 24-month window."""
        date_range = pd.date_range(start=self.config.start_date, end=self.config.end_date, freq="D")
        return [ts.date() for ts in date_range]

    @staticmethod
    def _weather_condition(temp_c: float, rainfall_mm: float) -> str:
        if rainfall_mm >= 18.0:
            return "Heavy Rain"
        if rainfall_mm >= 2.5:
            return "Rainy"
        if temp_c >= 31.5:
            return "Hot & Dry"
        if temp_c <= 23.5:
            return "Pleasant"
        return "Sunny"

    def generate_weather(self, dates: list[date], rng: np.random.Generator) -> pd.DataFrame:
        """Simulate realistic Mysuru daily weather across summer, monsoon, and winter."""
        records: list[dict[str, Any]] = []
        temp_noise = 0.0
        for current_date in dates:
            day_of_year = current_date.timetuple().tm_yday
            # Mysuru peaks in April (~day 105) and cools in Dec-Jan (~day 355/10).
            seasonal_temp = 26.2 + 4.8 * math.sin(2.0 * math.pi * (day_of_year - 35) / 365.0)
            temp_noise = 0.55 * temp_noise + float(rng.normal(0.0, 1.1))
            temp_c = round(float(np.clip(seasonal_temp + temp_noise, 18.0, 37.5)), 1)

            month = current_date.month
            if month in (6, 7, 8, 9):
                rain_prob, rain_scale = 0.52, 11.5
            elif month in (10, 11, 5):
                rain_prob, rain_scale = 0.34, 9.0
            elif month in (3, 4):
                rain_prob, rain_scale = 0.14, 5.5
            else:
                rain_prob, rain_scale = 0.05, 3.0

            if rng.random() < rain_prob:
                rainfall_mm = round(float(rng.exponential(rain_scale)), 1)
            else:
                rainfall_mm = 0.0

            base_humidity = 62.0 + (18.0 if month in (6, 7, 8, 9, 10) else -10.0 if month in (3, 4) else 0.0)
            humidity_pct = round(
                float(np.clip(base_humidity + (rainfall_mm * 0.6) + rng.normal(0.0, 5.0), 32.0, 96.0)),
                1,
            )
            records.append(
                {
                    "date": current_date.isoformat(),
                    "temp_c": temp_c,
                    "humidity_pct": humidity_pct,
                    "rainfall_mm": rainfall_mm,
                    "weather_condition": self._weather_condition(temp_c, rainfall_mm),
                }
            )
        return pd.DataFrame(records)

    def generate_holidays(self, dates: list[date]) -> pd.DataFrame:
        """Build Karnataka and Mysuru retail holiday calendar across simulated years."""
        fixed_annual = {
            (1, 1): ("New Year's Day", "Public", 1.18),
            (1, 14): ("Makara Sankranti", "Festival", 1.32),
            (1, 26): ("Republic Day", "National", 1.15),
            (5, 1): ("May Day", "Public", 1.10),
            (8, 15): ("Independence Day", "National", 1.18),
            (10, 2): ("Gandhi Jayanti", "National", 1.12),
            (11, 1): ("Karnataka Rajyotsava", "State", 1.25),
            (12, 25): ("Christmas", "Festival", 1.24),
        }
        # Approximate lunar/regional festival dates for 2024-2026 Mysuru retail calendar
        lunar_specific = {
            date(2024, 11, 1): ("Deepavali & Rajyotsava", "Major Festival", 1.48),
            date(2024, 11, 2): ("Deepavali Balipadyami", "Major Festival", 1.36),
            date(2025, 2, 26): ("Maha Shivaratri", "Festival", 1.20),
            date(2025, 3, 30): ("Ugadi", "Major Festival", 1.40),
            date(2025, 8, 27): ("Ganesh Chaturthi", "Major Festival", 1.38),
            date(2025, 10, 1): ("Mysuru Dasara Ayudha Puja", "Mysuru Major", 1.50),
            date(2025, 10, 2): ("Mysuru Dasara Vijayadashami", "Mysuru Major", 1.55),
            date(2025, 10, 20): ("Deepavali", "Major Festival", 1.45),
            date(2025, 10, 22): ("Deepavali Balipadyami", "Major Festival", 1.34),
            date(2026, 2, 15): ("Maha Shivaratri", "Festival", 1.20),
            date(2026, 3, 19): ("Ugadi", "Major Festival", 1.40),
            date(2026, 9, 14): ("Ganesh Chaturthi", "Major Festival", 1.38),
            date(2026, 10, 19): ("Mysuru Dasara Ayudha Puja", "Mysuru Major", 1.50),
            date(2026, 10, 20): ("Mysuru Dasara Vijayadashami", "Mysuru Major", 1.55),
            date(2026, 11, 8): ("Deepavali", "Major Festival", 1.45),
            date(2026, 11, 9): ("Deepavali Balipadyami", "Major Festival", 1.34),
        }

        records: list[dict[str, Any]] = []
        for current_date in dates:
            if current_date in lunar_specific:
                name, h_type, boost = lunar_specific[current_date]
            elif (current_date.month, current_date.day) in fixed_annual:
                name, h_type, boost = fixed_annual[(current_date.month, current_date.day)]
            else:
                continue
            records.append(
                {
                    "date": current_date.isoformat(),
                    "holiday_name": name,
                    "holiday_type": h_type,
                    "demand_boost_factor": boost,
                }
            )
        return pd.DataFrame(records)

    def generate_promotions(
        self,
        dates: list[date],
        holiday_lookup: dict[str, float],
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        """Create scheduled promotional discounts across stores, products, and weekends/festivals."""
        records: list[dict[str, Any]] = []
        promo_counter = 1
        discount_options = (0.10, 0.15, 0.20, 0.25)

        for current_date in dates:
            iso = current_date.isoformat()
            is_weekend = current_date.weekday() >= 5
            is_holiday = iso in holiday_lookup
            base_prob = 0.22 if is_holiday else (0.13 if is_weekend else 0.05)

            for store in self.stores:
                for product in self.products:
                    if rng.random() < base_prob:
                        discount = float(rng.choice(discount_options, p=(0.40, 0.35, 0.18, 0.07)))
                        promo_type = (
                            "Festival Special"
                            if is_holiday
                            else ("Weekend Saver" if is_weekend else "Midweek Fresh Deal")
                        )
                        records.append(
                            {
                                "promo_id": f"PRM-{promo_counter:06d}",
                                "date": iso,
                                "store_id": store.store_id,
                                "sku_id": product.sku_id,
                                "discount_pct": discount,
                                "promo_type": promo_type,
                            }
                        )
                        promo_counter += 1

        return pd.DataFrame(records)

    def _compute_expected_demand(
        self,
        current_date: date,
        store: StoreSpec,
        product: ProductSpec,
        temp_c: float,
        rainfall_mm: float,
        holiday_boost: float,
        discount_pct: float,
    ) -> float:
        """Compute expected daily latent customer demand combining calendar, weather, and promo."""
        weekday_weights = (0.92, 0.90, 0.94, 0.97, 1.08, 1.28, 1.32)
        weekly_factor = weekday_weights[current_date.weekday()]

        day_of_year = current_date.timetuple().tm_yday
        if product.category == "Dairy":
            seasonal_factor = 1.0 + 0.10 * math.sin(2.0 * math.pi * (day_of_year - 30) / 365.0)
        elif product.category == "Produce":
            seasonal_factor = 1.0 + 0.08 * math.cos(2.0 * math.pi * (day_of_year - 10) / 365.0)
        else:
            seasonal_factor = 1.0 + 0.07 * math.sin(2.0 * math.pi * (day_of_year - 250) / 365.0)

        # Gentle 2-year store growth trend (~6% over 24 months)
        days_since_start = (current_date - self.config.start_date).days
        trend_factor = 1.0 + (0.06 * (days_since_start / 730.0))

        weather_factor = (
            1.0
            + product.temp_sensitivity * ((temp_c - 26.0) / 10.0)
            + product.rain_sensitivity * min(rainfall_mm / 25.0, 1.0)
        )
        weather_factor = max(0.72, weather_factor)

        promo_factor = 1.0 + (product.promo_elasticity * discount_pct)
        expected = (
            product.base_daily_demand
            * store.demand_multiplier
            * weekly_factor
            * seasonal_factor
            * trend_factor
            * weather_factor
            * holiday_boost
            * promo_factor
        )
        return max(0.5, expected)

    @staticmethod
    def _sample_demand(expected: float, rng: np.random.Generator) -> int:
        """Sample non-negative integer customer demand with Gamma-Poisson overdispersion."""
        dispersion = 14.0
        gamma_rate = float(rng.gamma(shape=dispersion, scale=expected / dispersion))
        return int(rng.poisson(lam=max(0.05, gamma_rate)))

    def simulate(
        self,
        persist_csv: bool = True,
        persist_db: bool = True,
        db_path: Path | None = None,
    ) -> SimulationResult:
        """Run the full 24-month simulation and optionally persist CSVs and SQLite tables."""
        rng = np.random.default_rng(self.config.seed)
        dates = self._build_date_index()

        stores_df = get_stores_df()
        products_df = get_products_df()
        weather_df = self.generate_weather(dates, rng)
        holidays_df = self.generate_holidays(dates)

        holiday_lookup: dict[str, float] = {
            row["date"]: float(row["demand_boost_factor"])
            for _, row in holidays_df.iterrows()
        }
        promotions_df = self.generate_promotions(dates, holiday_lookup, rng)

        weather_lookup: dict[str, tuple[float, float]] = {
            row["date"]: (float(row["temp_c"]), float(row["rainfall_mm"]))
            for _, row in weather_df.iterrows()
        }
        promo_lookup: dict[tuple[str, str, str], tuple[float, str]] = {
            (row["date"], row["store_id"], row["sku_id"]): (float(row["discount_pct"]), str(row["promo_type"]))
            for _, row in promotions_df.iterrows()
        }

        receipt_rows: list[dict[str, Any]] = []
        observed_sales_rows: list[dict[str, Any]] = []
        observed_inventory_rows: list[dict[str, Any]] = []
        ground_truth_rows: list[dict[str, Any]] = []
        all_lots: list[tuple[str, str, _ActiveLot, float, float]] = []

        batch_seq = 1
        receipt_seq = 1
        first_date = dates[0]
        last_date = dates[-1]

        for store in self.stores:
            for product in self.products:
                lots: deque[_ActiveLot] = deque()

                # Seed initial inventory lots before day 1 so opening shelves are realistic
                init_qty = max(
                    4,
                    int(round(product.base_daily_demand * store.demand_multiplier * min(product.shelf_life_days, 3) * 0.75)),
                )
                seed_received_date = first_date - timedelta(days=1)
                seed_expiry_date = seed_received_date + timedelta(days=product.shelf_life_days)
                if seed_expiry_date <= first_date:
                    seed_expiry_date = first_date + timedelta(days=1)

                seed_lot = _ActiveLot(
                    batch_id=f"BAT-{batch_seq:07d}",
                    received_date=seed_received_date,
                    expiry_date=seed_expiry_date,
                    initial_qty=init_qty,
                    remaining_qty=init_qty,
                )
                batch_seq += 1
                lots.append(seed_lot)
                all_lots.append((store.store_id, product.sku_id, seed_lot, product.purchase_price, product.selling_price))

                true_closing_prev = init_qty
                observed_closing_prev = init_qty
                delayed_receipt_buffer: dict[date, int] = {}

                for day_idx, current_date in enumerate(dates):
                    iso_date = current_date.isoformat()
                    temp_c, rainfall_mm = weather_lookup[iso_date]
                    holiday_boost = holiday_lookup.get(iso_date, 1.0)
                    discount_pct, _ = promo_lookup.get((iso_date, store.store_id, product.sku_id), (0.0, ""))
                    promo_flag = int(discount_pct > 0.0)
                    effective_price = round(product.selling_price * (1.0 - discount_pct), 2)

                    # 1. Morning spoilage inspection (lots whose expiry_date <= current_date spoil)
                    true_spoilage = 0
                    while lots and lots[0].expiry_date <= current_date:
                        expired_lot = lots.popleft()
                        spoiled_now = expired_lot.remaining_qty
                        expired_lot.spoiled_qty += spoiled_now
                        expired_lot.remaining_qty = 0
                        true_spoilage += spoiled_now

                    opening_stock = true_closing_prev - true_spoilage

                    # 2. Replenishment decision & purchase receipt arrival
                    expected_demand = self._compute_expected_demand(
                        current_date=current_date,
                        store=store,
                        product=product,
                        temp_c=temp_c,
                        rainfall_mm=rainfall_mm,
                        holiday_boost=holiday_boost,
                        discount_pct=discount_pct,
                    )

                    # Target coverage balances realistic spoilage (~3-6%) and stockouts (~5-8%)
                    coverage_days = (
                        1.40
                        if product.shelf_life_days <= 2
                        else min(
                            float(product.reorder_cycle_days) + 0.85,
                            float(product.shelf_life_days) * 0.88,
                        )
                    )
                    target_stock = int(round(expected_demand * coverage_days * store.reorder_bias))
                    reorder_trigger = int(round(expected_demand * max(0.65, coverage_days * 0.58)))

                    received_qty = 0
                    if (day_idx % product.reorder_cycle_days == 0 and opening_stock <= target_stock) or opening_stock <= reorder_trigger:
                        # Add slight supplier ordering noise (sometimes under-delivers causing stockouts, or over-orders causing waste)
                        order_factor = float(rng.normal(1.0, 0.14))
                        ordered_qty = max(1, int(round((target_stock - opening_stock) * max(0.45, order_factor))))
                        fulfillment = float(rng.choice((0.85, 0.95, 1.0, 1.0, 1.0, 1.05), p=(0.06, 0.10, 0.68, 0.05, 0.05, 0.06)))
                        received_qty = max(1, int(round(ordered_qty * fulfillment)))

                        lot_expiry = current_date + timedelta(days=product.shelf_life_days)
                        new_lot = _ActiveLot(
                            batch_id=f"BAT-{batch_seq:07d}",
                            received_date=current_date,
                            expiry_date=lot_expiry,
                            initial_qty=received_qty,
                            remaining_qty=received_qty,
                        )
                        batch_seq += 1
                        lots.append(new_lot)
                        all_lots.append((store.store_id, product.sku_id, new_lot, product.purchase_price, product.selling_price))

                        # ~6% of receipts experience a 1-day ERP posting delay (only when not on last simulation day)
                        is_delayed_posting = (current_date < last_date) and (opening_stock >= int(expected_demand)) and (rng.random() < 0.06)
                        posted_date = current_date + timedelta(days=1) if is_delayed_posting else current_date
                        delayed_receipt_buffer[posted_date] = delayed_receipt_buffer.get(posted_date, 0) + received_qty

                        receipt_rows.append(
                            {
                                "receipt_id": f"RCP-{receipt_seq:07d}",
                                "receipt_date": iso_date,
                                "posted_date": posted_date.isoformat(),
                                "store_id": store.store_id,
                                "sku_id": product.sku_id,
                                "batch_id": new_lot.batch_id,
                                "ordered_qty": ordered_qty,
                                "received_qty": received_qty,
                                "unit_cost": product.purchase_price,
                                "expiry_date": lot_expiry.isoformat(),
                            }
                        )
                        receipt_seq += 1

                    # 3. True demand & FEFO sales consumption
                    true_available = opening_stock + received_qty
                    true_demand = self._sample_demand(expected_demand, rng)
                    true_units_sold = min(true_demand, true_available)
                    true_lost_demand = true_demand - true_units_sold

                    remaining_to_sell = true_units_sold
                    while remaining_to_sell > 0 and lots:
                        front_lot = lots[0]
                        sold_from_lot = min(remaining_to_sell, front_lot.remaining_qty)
                        front_lot.remaining_qty -= sold_from_lot
                        front_lot.sold_qty += sold_from_lot
                        remaining_to_sell -= sold_from_lot
                        if front_lot.remaining_qty == 0:
                            lots.popleft()

                    true_closing = true_available - true_units_sold
                    true_closing_prev = true_closing

                    # 4. Derive strictly separated OBSERVED records (stockout-censored + noisy/delayed)
                    stockout_flag = int(true_lost_demand > 0)
                    if stockout_flag:
                        # Stockout-censored: observed sales cannot exceed true_units_sold (< true_demand)
                        pos_under_scan = 1 if (true_units_sold > 2 and rng.random() < 0.04) else 0
                        observed_units_sold = max(0, true_units_sold - pos_under_scan)
                    else:
                        if true_units_sold > 0 and rng.random() < 0.08:
                            pos_noise = int(rng.choice((-1, 1)))
                            observed_units_sold = int(np.clip(true_units_sold + pos_noise, 0, true_available))
                        else:
                            observed_units_sold = true_units_sold

                    posted_receipts_today = delayed_receipt_buffer.pop(current_date, 0)
                    # Observed inventory tracks recorded receipts & sales, with weekly cycle-count reconciliation
                    # and minor shrink lag; strictly clamped >= 0 so impossible negative inventory never occurs.
                    raw_observed_closing = observed_closing_prev + posted_receipts_today - observed_units_sold
                    if day_idx % 7 == 6 or current_date == last_date:
                        # Periodic physical shelf audit reconciles toward true closing stock (exact on final day)
                        audit_noise = 0 if current_date == last_date else int(rng.choice((-1, 0, 0, 1)))
                        observed_closing = max(0, true_closing + audit_noise)
                    else:
                        observed_closing = max(0, raw_observed_closing)

                    observed_sales_rows.append(
                        {
                            "date": iso_date,
                            "store_id": store.store_id,
                            "sku_id": product.sku_id,
                            "observed_units_sold": observed_units_sold,
                            "stockout_flag": stockout_flag,
                            "base_price": product.selling_price,
                            "discount_pct": discount_pct,
                            "observed_price": effective_price,
                            "promo_flag": promo_flag,
                        }
                    )
                    observed_inventory_rows.append(
                        {
                            "date": iso_date,
                            "store_id": store.store_id,
                            "sku_id": product.sku_id,
                            "opening_stock_observed": observed_closing_prev,
                            "received_qty_posted": posted_receipts_today,
                            "closing_stock_observed": observed_closing,
                        }
                    )
                    observed_closing_prev = observed_closing

                    # 5. Strictly isolated GROUND TRUTH record
                    ground_truth_rows.append(
                        {
                            "date": iso_date,
                            "store_id": store.store_id,
                            "sku_id": product.sku_id,
                            "true_demand": true_demand,
                            "true_units_sold": true_units_sold,
                            "true_lost_demand": true_lost_demand,
                            "true_spoilage_units": true_spoilage,
                            "true_opening_stock": opening_stock,
                            "true_received_qty": received_qty,
                            "true_closing_stock": true_closing,
                            "true_waste_cost": round(true_spoilage * product.purchase_price, 2),
                            "true_lost_revenue": round(true_lost_demand * effective_price, 2),
                        }
                    )

        # Build lot-level observed vs ground-truth tables
        observed_lot_rows: list[dict[str, Any]] = []
        active_batch_rows: list[dict[str, Any]] = []
        gt_lot_rows: list[dict[str, Any]] = []

        for store_id, sku_id, lot, unit_cost, base_price in all_lots:
            status = "active" if lot.remaining_qty > 0 else ("expired" if lot.spoiled_qty > 0 else "depleted")
            observed_lot_rows.append(
                {
                    "batch_id": lot.batch_id,
                    "store_id": store_id,
                    "sku_id": sku_id,
                    "received_date": lot.received_date.isoformat(),
                    "expiry_date": lot.expiry_date.isoformat(),
                    "initial_qty": lot.initial_qty,
                    "observed_remaining_qty": lot.remaining_qty,
                    "unit_cost": unit_cost,
                    "current_price": base_price,
                    "status": status,
                }
            )
            if lot.remaining_qty > 0:
                active_batch_rows.append(
                    {
                        "batch_id": lot.batch_id,
                        "sku_id": sku_id,
                        "store_id": store_id,
                        "quantity_on_hand": float(lot.remaining_qty),
                        "received_date": lot.received_date.isoformat(),
                        "expiry_date": lot.expiry_date.isoformat(),
                        "unit_cost": unit_cost,
                        "current_price": base_price,
                    }
                )
            gt_lot_rows.append(
                {
                    "batch_id": lot.batch_id,
                    "store_id": store_id,
                    "sku_id": sku_id,
                    "received_date": lot.received_date.isoformat(),
                    "expiry_date": lot.expiry_date.isoformat(),
                    "initial_qty": lot.initial_qty,
                    "true_sold_qty": lot.sold_qty,
                    "true_spoiled_qty": lot.spoiled_qty,
                    "true_remaining_qty": lot.remaining_qty,
                }
            )

        result = SimulationResult(
            config=self.config,
            stores_df=stores_df,
            products_df=products_df,
            weather_df=weather_df,
            holidays_df=holidays_df,
            promotions_df=promotions_df,
            purchase_receipts_df=pd.DataFrame(receipt_rows),
            observed_sales_df=pd.DataFrame(observed_sales_rows),
            observed_inventory_df=pd.DataFrame(observed_inventory_rows),
            observed_lots_df=pd.DataFrame(observed_lot_rows),
            active_batches_df=pd.DataFrame(active_batch_rows),
            ground_truth_demand_df=pd.DataFrame(ground_truth_rows),
            ground_truth_lots_df=pd.DataFrame(gt_lot_rows),
            saved_paths={},
        )

        if persist_csv:
            saved_paths = self._write_csv_outputs(result)
            result = SimulationResult(
                config=result.config,
                stores_df=result.stores_df,
                products_df=result.products_df,
                weather_df=result.weather_df,
                holidays_df=result.holidays_df,
                promotions_df=result.promotions_df,
                purchase_receipts_df=result.purchase_receipts_df,
                observed_sales_df=result.observed_sales_df,
                observed_inventory_df=result.observed_inventory_df,
                observed_lots_df=result.observed_lots_df,
                active_batches_df=result.active_batches_df,
                ground_truth_demand_df=result.ground_truth_demand_df,
                ground_truth_lots_df=result.ground_truth_lots_df,
                saved_paths=saved_paths,
            )

        if persist_db:
            from config.settings import get_settings
            from database.db import save_simulation_to_db

            target_db = db_path or get_settings().database.sqlite_path
            save_simulation_to_db(result, DatabaseConnection(target_db))

        return result

    def _write_csv_outputs(self, result: SimulationResult) -> dict[str, Path]:
        """Save strictly separated observed and ground-truth CSV files under backend/data/generated/."""
        base_dir = Path(self.config.output_dir)
        observed_dir = base_dir / "observed"
        ground_truth_dir = base_dir / "ground_truth"
        observed_dir.mkdir(parents=True, exist_ok=True)
        ground_truth_dir.mkdir(parents=True, exist_ok=True)

        csv_map: dict[str, tuple[Path, pd.DataFrame]] = {
            "observed_stores": (observed_dir / "stores.csv", result.stores_df),
            "observed_products": (observed_dir / "products.csv", result.products_df),
            "observed_weather": (observed_dir / "weather_mysuru.csv", result.weather_df),
            "observed_holidays": (observed_dir / "holidays.csv", result.holidays_df),
            "observed_promotions": (observed_dir / "promotions.csv", result.promotions_df),
            "observed_purchase_receipts": (observed_dir / "purchase_receipts_observed.csv", result.purchase_receipts_df),
            "observed_sales": (observed_dir / "daily_sales_observed.csv", result.observed_sales_df),
            "observed_inventory": (observed_dir / "daily_inventory_observed.csv", result.observed_inventory_df),
            "observed_lots": (observed_dir / "inventory_lots_observed.csv", result.observed_lots_df),
            "observed_active_batches": (observed_dir / "inventory_batches_observed.csv", result.active_batches_df),
            "ground_truth_demand": (ground_truth_dir / "daily_ground_truth.csv", result.ground_truth_demand_df),
            "ground_truth_lots": (ground_truth_dir / "lot_outcomes_ground_truth.csv", result.ground_truth_lots_df),
        }

        saved_paths: dict[str, Path] = {}
        for key, (path, df) in csv_map.items():
            df.to_csv(path, index=False)
            saved_paths[key] = path

        manifest = {
            "seed": self.config.seed,
            "start_date": self.config.start_date.isoformat(),
            "end_date": self.config.end_date.isoformat(),
            "months": self.config.months,
            "stores_count": len(result.stores_df),
            "products_count": len(result.products_df),
            "observed_sales_rows": len(result.observed_sales_df),
            "ground_truth_rows": len(result.ground_truth_demand_df),
            "note": "Observed datasets are strictly separated from ground_truth/ which is reserved for evaluation only.",
        }
        manifest_path = base_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        saved_paths["manifest"] = manifest_path
        return saved_paths


def main() -> None:
    """CLI entrypoint to generate 24 months of Mysuru retail data and persist CSV + SQLite."""
    simulator = RetailDataSimulator()
    result = simulator.simulate(persist_csv=True, persist_db=True)
    gt = result.ground_truth_demand_df
    obs = result.observed_sales_df
    print(f"Stores: {len(result.stores_df)} | Products: {len(result.products_df)}")
    print(f"Date range: {result.config.start_date} -> {result.config.end_date}")
    print(f"Daily observed sales rows: {len(obs):,} | Total observed units sold: {int(obs['observed_units_sold'].sum()):,}")
    print(f"Total true demand: {int(gt['true_demand'].sum()):,} | Lost demand: {int(gt['true_lost_demand'].sum()):,} | True spoilage: {int(gt['true_spoilage_units'].sum()):,}")
    print(f"Active closing batches: {len(result.active_batches_df):,} | Total lots: {len(result.observed_lots_df):,}")


if __name__ == "__main__":
    main()
