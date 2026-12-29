"""Validation and reproducibility test suite for the Mysuru Retail Data Simulator."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from data.loader import CSVDataLoader
from data.simulator import RetailDataSimulator, SimulationConfig
from database.connection import DatabaseConnection
from database.db import (
    has_simulated_data,
    load_dashboard_snapshot,
    load_ground_truth_demand_for_evaluation,
    save_simulation_to_db,
)


EXPECTED_STORES = {
    "Mysuru Central",
    "Kuvempunagar",
    "Vijayanagar",
    "Hebbal",
    "Saraswathipuram",
    "Jayalakshmipuram",
}

EXPECTED_PRODUCTS = {
    "Milk",
    "Curd",
    "Paneer",
    "Butter",
    "Cheese",
    "Bread",
    "Bun",
    "Cake",
    "Puffs",
    "Tomato",
    "Banana",
    "Apple",
    "Spinach",
    "Potato",
}

EXPECTED_CATEGORIES = {"Dairy", "Bakery", "Produce"}

FORBIDDEN_GROUND_TRUTH_COLUMNS = {
    "true_demand",
    "true_units_sold",
    "true_lost_demand",
    "true_spoilage_units",
    "true_opening_stock",
    "true_received_qty",
    "true_closing_stock",
    "true_waste_cost",
    "true_lost_revenue",
    "true_sold_qty",
    "true_spoiled_qty",
    "true_remaining_qty",
}


class RetailDataSimulatorTests(unittest.TestCase):
    """End-to-end invariants for simulated Mysuru grocery retail datasets."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.output_dir = cls.tmp_path / "generated"
        cls.db_path = cls.tmp_path / "test_zero_waste.db"
        cls.config = SimulationConfig(
            end_date=date(2026, 11, 27),
            months=24,
            seed=42,
            output_dir=cls.output_dir,
        )
        cls.result = RetailDataSimulator(cls.config).simulate(
            persist_csv=True,
            persist_db=True,
            db_path=cls.db_path,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_exactly_six_mysuru_stores(self) -> None:
        stores_df = self.result.stores_df
        self.assertEqual(len(stores_df), 6)
        self.assertEqual(set(stores_df["store_name"]), EXPECTED_STORES)

    def test_exactly_fourteen_products_and_three_categories(self) -> None:
        products_df = self.result.products_df
        self.assertEqual(len(products_df), 14)
        self.assertEqual(set(products_df["name"]), EXPECTED_PRODUCTS)
        self.assertEqual(set(products_df["category"]), EXPECTED_CATEGORIES)
        self.assertTrue((products_df["selling_price"] > products_df["purchase_price"]).all())
        self.assertTrue((products_df["shelf_life_days"] >= 2).all())

    def test_twenty_four_months_of_historical_records(self) -> None:
        obs_sales = self.result.observed_sales_df
        dates = pd.to_datetime(obs_sales["date"])
        num_days = (dates.max() - dates.min()).days + 1
        self.assertGreaterEqual(num_days, 730)
        self.assertGreaterEqual(dates.dt.to_period("M").nunique(), 24)
        # Complete 6 stores x 14 products = 84 combinations every day
        self.assertEqual(len(obs_sales), 6 * 14 * num_days)
        self.assertEqual(len(self.result.ground_truth_demand_df), len(obs_sales))
        self.assertGreater(len(self.result.weather_df), 729)
        self.assertGreater(len(self.result.promotions_df), 0)
        self.assertGreater(len(self.result.holidays_df), 0)

    def test_no_impossible_negative_inventory_or_quantities(self) -> None:
        obs_inv = self.result.observed_inventory_df
        obs_sales = self.result.observed_sales_df
        obs_lots = self.result.observed_lots_df
        active = self.result.active_batches_df
        gt = self.result.ground_truth_demand_df

        self.assertTrue((obs_inv["opening_stock_observed"] >= 0).all())
        self.assertTrue((obs_inv["received_qty_posted"] >= 0).all())
        self.assertTrue((obs_inv["closing_stock_observed"] >= 0).all())
        self.assertTrue((obs_sales["observed_units_sold"] >= 0).all())
        self.assertTrue((obs_lots["observed_remaining_qty"] >= 0).all())
        self.assertTrue((active["quantity_on_hand"] > 0).all())
        self.assertTrue((gt["true_demand"] >= 0).all())
        self.assertTrue((gt["true_units_sold"] >= 0).all())
        self.assertTrue((gt["true_lost_demand"] >= 0).all())
        self.assertTrue((gt["true_spoilage_units"] >= 0).all())
        self.assertTrue((gt["true_closing_stock"] >= 0).all())

    def test_valid_inventory_lot_and_expiry_records(self) -> None:
        gt_lots = self.result.ground_truth_lots_df
        received = pd.to_datetime(gt_lots["received_date"])
        expiry = pd.to_datetime(gt_lots["expiry_date"])
        self.assertTrue((expiry > received).all())
        self.assertTrue((gt_lots["initial_qty"] > 0).all())

        # Conservation of mass per lot: initial == sold + spoiled + remaining
        lot_balance = gt_lots["true_sold_qty"] + gt_lots["true_spoiled_qty"] + gt_lots["true_remaining_qty"]
        self.assertTrue((lot_balance == gt_lots["initial_qty"]).all())

        # Active closing batches on hand must not be already expired
        active = self.result.active_batches_df
        active_expiry = pd.to_datetime(active["expiry_date"])
        self.assertTrue((active_expiry > pd.Timestamp(self.config.end_date)).all())

    def test_stockout_censored_sales_invariants(self) -> None:
        merged = self.result.observed_sales_df.merge(
            self.result.ground_truth_demand_df,
            on=["date", "store_id", "sku_id"],
            how="inner",
        )
        stockouts = merged[merged["stockout_flag"] == 1]
        self.assertGreater(len(stockouts), 0, "Expected realistic stockouts to occur in 24 months.")
        self.assertTrue((stockouts["true_lost_demand"] > 0).all())
        self.assertTrue((stockouts["true_units_sold"] < stockouts["true_demand"]).all())
        self.assertTrue((stockouts["observed_units_sold"] <= stockouts["true_units_sold"]).all())
        self.assertTrue((stockouts["observed_units_sold"] < stockouts["true_demand"]).all())

    def test_strict_observed_vs_ground_truth_separation(self) -> None:
        observed_dir = self.output_dir / "observed"
        gt_dir = self.output_dir / "ground_truth"
        self.assertTrue(observed_dir.exists())
        self.assertTrue(gt_dir.exists())

        # Observed CSVs and CSVDataLoader must never expose ground-truth fields
        for csv_path in observed_dir.glob("*.csv"):
            cols = set(pd.read_csv(csv_path, nrows=1).columns)
            self.assertEqual(cols & FORBIDDEN_GROUND_TRUTH_COLUMNS, set(), f"Leak found in {csv_path.name}")

        loader = CSVDataLoader(self.output_dir)
        bundle = loader.load_bundle()
        for df in (bundle.products, bundle.inventory, bundle.sales):
            self.assertEqual(set(df.columns) & FORBIDDEN_GROUND_TRUTH_COLUMNS, set())

        # Verify delayed receipts & noise create genuine operational gap vs ground truth
        receipts = self.result.purchase_receipts_df
        delayed_count = int((receipts["posted_date"] > receipts["receipt_date"]).sum())
        self.assertGreater(delayed_count, 0)

        merged = self.result.observed_sales_df.merge(
            self.result.ground_truth_demand_df,
            on=["date", "store_id", "sku_id"],
        )
        self.assertGreater(int((merged["observed_units_sold"] != merged["true_demand"]).sum()), 0)

    def test_reproducibility_with_random_seeds(self) -> None:
        cfg_same = SimulationConfig(
            end_date=date(2026, 11, 27),
            months=24,
            seed=42,
            output_dir=self.tmp_path / "rep_same",
        )
        res_same = RetailDataSimulator(cfg_same).simulate(persist_csv=False, persist_db=False)
        pd.testing.assert_frame_equal(self.result.observed_sales_df, res_same.observed_sales_df)
        pd.testing.assert_frame_equal(self.result.ground_truth_demand_df, res_same.ground_truth_demand_df)
        pd.testing.assert_frame_equal(self.result.active_batches_df, res_same.active_batches_df)

        cfg_diff = SimulationConfig(
            end_date=date(2026, 11, 27),
            months=24,
            seed=99,
            output_dir=self.tmp_path / "rep_diff",
        )
        res_diff = RetailDataSimulator(cfg_diff).simulate(persist_csv=False, persist_db=False)
        self.assertFalse(self.result.observed_sales_df.equals(res_diff.observed_sales_df))

    def test_sqlite_persistence_and_dashboard_snapshot(self) -> None:
        db = DatabaseConnection(self.db_path)
        self.assertTrue(has_simulated_data(db))

        snapshot = load_dashboard_snapshot(db, lookahead_days=3)
        self.assertEqual(snapshot["stores_count"], 6)
        self.assertEqual(snapshot["products_count"], 14)
        self.assertGreater(snapshot["total_inventory_units"], 0)
        self.assertGreater(snapshot["expiring_units"], 0)
        self.assertEqual(
            round(float(snapshot["store_inventory_df"]["total_units"].sum()), 4),
            round(float(snapshot["category_inventory_df"]["total_units"].sum()), 4),
        )

        # Ground-truth table exists separately for evaluation only
        gt_from_db = load_ground_truth_demand_for_evaluation(db)
        self.assertEqual(len(gt_from_db), len(self.result.ground_truth_demand_df))

        # Re-saving should be idempotent without duplicate rows
        counts = save_simulation_to_db(self.result, db)
        self.assertEqual(counts["stores"], 6)
        self.assertEqual(counts["products"], 14)

    def test_realistic_waste_and_stockouts_occur(self) -> None:
        gt = self.result.ground_truth_demand_df
        self.assertGreater(int(gt["true_spoilage_units"].sum()), 0)
        self.assertGreater(int(gt["true_lost_demand"].sum()), 0)


if __name__ == "__main__":
    unittest.main()
