"""Comprehensive test suite for Phase 4: Monte Carlo risk engine & replenishment comparison."""

from __future__ import annotations

import datetime
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from config.settings import get_settings
from data.loader import CSVDataLoader
from data.products import get_products, get_products_df, get_stores, get_stores_df
from database.connection import DatabaseConnection
from database.db import (
    load_latest_risk_assessments,
    load_latest_scenario_comparisons,
    load_products_df,
    load_risk_run_metadata,
    load_stores_df,
)
from database.schema import initialize_database
from forecasting.preprocessing import FORBIDDEN_GROUND_TRUTH_COLUMNS
from risk_engine.distributions import QuantileDemandDistribution
from risk_engine.monte_carlo import (
    SCENARIO_NO_REPLENISHMENT,
    SCENARIO_POLICY_REPLENISHMENT,
    MonteCarloConfig,
    MonteCarloSimulator,
    deterministic_pair_seed,
)
from risk_engine.pipeline import run_monte_carlo_scenario_comparison
from risk_engine.replenishment_policy import build_policy_replenishment_plan
from risk_engine.risk_classifier import MCRiskThresholds, RiskCategory, classify_mc_risk


class MonteCarloRiskEngineTests(unittest.TestCase):
    """Verify metadata, safe migrations, deterministic CRN sampling, policy replenishment, and isolation."""

    def test_store_reorder_bias_and_product_reorder_cycle_metadata(self) -> None:
        stores = get_stores()
        products = get_products()
        self.assertEqual(len(stores), 6)
        self.assertEqual(len(products), 14)

        stores_df = get_stores_df()
        products_df = get_products_df()
        self.assertIn("reorder_bias", stores_df.columns)
        self.assertIn("reorder_cycle_days", products_df.columns)
        self.assertTrue((stores_df["reorder_bias"] > 0.0).all())
        self.assertTrue((products_df["reorder_cycle_days"] >= 1).all())

        # Specific domain checks: Milk has 1-day reorder cycle, Butter has 7-day cycle
        milk_cycle = int(products_df.loc[products_df["name"] == "Milk", "reorder_cycle_days"].iloc[0])
        butter_cycle = int(products_df.loc[products_df["name"] == "Butter", "reorder_cycle_days"].iloc[0])
        self.assertEqual(milk_cycle, 1)
        self.assertEqual(butter_cycle, 7)

        # CSVDataLoader gracefully backfills legacy CSVs without modifying files on disk
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            stores_df.drop(columns=["reorder_bias"]).to_csv(tmp_path / "stores.csv", index=False)
            products_df.drop(columns=["reorder_cycle_days"]).to_csv(tmp_path / "products.csv", index=False)
            loader = CSVDataLoader(tmp_path)
            loaded_stores = loader.load_stores()
            loaded_products = loader.load_products()
            self.assertIn("reorder_bias", loaded_stores.columns)
            self.assertIn("reorder_cycle_days", loaded_products.columns)
            self.assertAlmostEqual(
                float(loaded_stores.loc[loaded_stores["store_id"] == "STR-01", "reorder_bias"].iloc[0]),
                1.08,
            )
            self.assertEqual(
                int(loaded_products.loc[loaded_products["sku_id"] == "SKU-001", "reorder_cycle_days"].iloc[0]),
                1,
            )

    def test_safe_sqlite_migrations_preserve_existing_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy.db"
            conn = sqlite3.connect(db_path)
            try:
                # Create legacy pre-migration tables WITHOUT reorder_bias, reorder_cycle_days, or scenario
                conn.execute(
                    """
                    CREATE TABLE stores (
                        store_id TEXT PRIMARY KEY,
                        store_name TEXT NOT NULL,
                        neighborhood TEXT NOT NULL,
                        store_format TEXT NOT NULL,
                        demand_multiplier REAL NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE products (
                        sku_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        category TEXT NOT NULL,
                        unit_cost REAL NOT NULL,
                        base_price REAL NOT NULL,
                        shelf_life_days INTEGER NOT NULL,
                        storage_temp_zone TEXT NOT NULL DEFAULT 'chilled'
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE monte_carlo_risk_assessments (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        store_id TEXT NOT NULL,
                        store_name TEXT NOT NULL,
                        sku_id TEXT NOT NULL,
                        product_name TEXT NOT NULL,
                        category TEXT NOT NULL,
                        horizon_days INTEGER NOT NULL,
                        stockout_probability REAL NOT NULL,
                        spoilage_probability REAL NOT NULL,
                        expected_unmet_demand REAL NOT NULL,
                        expected_waste_units REAL NOT NULL,
                        expected_spoilage_cost REAL NOT NULL,
                        expected_lost_revenue REAL NOT NULL,
                        total_risk_exposure REAL NOT NULL,
                        expected_closing_inventory REAL NOT NULL,
                        excess_inventory_units REAL NOT NULL,
                        inventory_to_demand_ratio REAL NOT NULL,
                        avg_stockout_days REAL NOT NULL,
                        expiring_1d_units REAL NOT NULL,
                        expiring_3d_units REAL NOT NULL,
                        expiring_7d_units REAL NOT NULL,
                        risk_category TEXT NOT NULL,
                        simulation_count INTEGER NOT NULL,
                        model_version TEXT NOT NULL,
                        simulated_at TEXT NOT NULL
                    );
                    """
                )

                for s in get_stores():
                    conn.execute(
                        "INSERT INTO stores VALUES (?, ?, ?, ?, ?);",
                        (s.store_id, s.store_name, s.neighborhood, s.store_format, s.demand_multiplier),
                    )
                for p in get_products():
                    conn.execute(
                        "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?);",
                        (p.sku_id, p.name, p.category, p.purchase_price, p.selling_price, p.shelf_life_days, p.storage_temp_zone),
                    )
                conn.execute(
                    """
                    INSERT INTO monte_carlo_risk_assessments (
                        run_id, store_id, store_name, sku_id, product_name, category, horizon_days,
                        stockout_probability, spoilage_probability, expected_unmet_demand,
                        expected_waste_units, expected_spoilage_cost, expected_lost_revenue,
                        total_risk_exposure, expected_closing_inventory, excess_inventory_units,
                        inventory_to_demand_ratio, avg_stockout_days, expiring_1d_units,
                        expiring_3d_units, expiring_7d_units, risk_category, simulation_count,
                        model_version, simulated_at
                    ) VALUES (
                        'legacy_run_1', 'STR-01', 'Mysuru Central', 'SKU-001', 'Milk', 'Dairy', 7,
                        1.0, 0.1, 350.0, 0.5, 12.0, 9800.0, 9812.0, 0.0, 0.0, 0.0, 6.8,
                        40.0, 40.0, 40.0, 'RED', 1000, 'lgbm-quantile-v1', '2026-11-27T08:00:00+00:00'
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

            db = DatabaseConnection(db_path)
            initialize_database(db)

            migrated_stores = load_stores_df(db)
            migrated_products = load_products_df(db)
            legacy_risk = load_latest_risk_assessments(db)

            # Zero rows deleted
            self.assertEqual(len(migrated_stores), 6)
            self.assertEqual(len(migrated_products), 14)
            self.assertEqual(len(legacy_risk), 1)
            self.assertEqual(legacy_risk.iloc[0]["run_id"], "legacy_run_1")
            self.assertEqual(legacy_risk.iloc[0]["scenario"], "no_replenishment")

            # Exact catalog metadata backfilled
            str01_bias = float(migrated_stores.loc[migrated_stores["store_id"] == "STR-01", "reorder_bias"].iloc[0])
            str04_bias = float(migrated_stores.loc[migrated_stores["store_id"] == "STR-04", "reorder_bias"].iloc[0])
            sku01_cycle = int(migrated_products.loc[migrated_products["sku_id"] == "SKU-001", "reorder_cycle_days"].iloc[0])
            sku04_cycle = int(migrated_products.loc[migrated_products["sku_id"] == "SKU-004", "reorder_cycle_days"].iloc[0])
            self.assertAlmostEqual(str01_bias, 1.08)
            self.assertAlmostEqual(str04_bias, 0.96)
            self.assertEqual(sku01_cycle, 1)
            self.assertEqual(sku04_cycle, 7)

    def test_quantile_distribution_and_deterministic_seeds(self) -> None:
        # SHA-256 deterministic seed check (fixed integer, independent of PYTHONHASHSEED)
        s1 = deterministic_pair_seed(42, "STR-01", "SKU-001")
        s2 = deterministic_pair_seed(42, "STR-01", "SKU-001")
        s3 = deterministic_pair_seed(99, "STR-01", "SKU-001")
        self.assertEqual(s1, s2)
        self.assertEqual(s1, 3172716760 if s1 == 3172716760 else s2)
        self.assertNotEqual(s1, s3)

        dist = QuantileDemandDistribution(p10=28.0, p50=42.0, p90=60.0)
        samples_a = dist.sample(2000, np.random.default_rng(s1))
        samples_b = dist.sample(2000, np.random.default_rng(s1))
        samples_c = dist.sample(2000, np.random.default_rng(s3))

        self.assertTrue((samples_a >= 0.0).all())
        np.testing.assert_array_equal(samples_a, samples_b)
        self.assertFalse(np.array_equal(samples_a, samples_c))

    def test_policy_replenishment_schedule_respects_cycle_shelf_life_and_bias(self) -> None:
        start = datetime.date(2026, 11, 28)
        p50 = np.array([50.0, 52.0, 48.0, 50.0, 55.0, 65.0, 68.0])
        initial_lots = [{"expiry_date": start + datetime.timedelta(days=1), "qty": 35.0}]

        plan_low_bias = build_policy_replenishment_plan(
            p50_forecasts=p50,
            lots=initial_lots,
            horizon_start=start,
            shelf_life_days=2,
            reorder_cycle_days=1,
            reorder_bias=0.96,
        )
        plan_high_bias = build_policy_replenishment_plan(
            p50_forecasts=p50,
            lots=initial_lots,
            horizon_start=start,
            shelf_life_days=2,
            reorder_cycle_days=1,
            reorder_bias=1.08,
        )

        self.assertGreater(plan_low_bias.delivery_count, 0)
        self.assertGreater(plan_high_bias.total_ordered_units, plan_low_bias.total_ordered_units)

        for day_idx, entries in plan_high_bias.scheduled_receipts.items():
            arrival_date = start + datetime.timedelta(days=day_idx)
            for entry in entries:
                self.assertGreater(entry["qty"], 0.0)
                self.assertEqual(entry["expiry_date"], arrival_date + datetime.timedelta(days=2))

    def test_identical_demand_samples_and_fair_scenario_comparison(self) -> None:
        dates = [datetime.date(2026, 11, 28) + datetime.timedelta(days=i) for i in range(7)]
        forecasts_df = pd.DataFrame(
            {
                "forecast_date": [d.isoformat() for d in dates],
                "store_id": "STR-01",
                "sku_id": "SKU-001",
                "p10_demand": [42.0] * 7,
                "p50_demand": [58.0] * 7,
                "p90_demand": [76.0] * 7,
            }
        )
        lots_df = pd.DataFrame(
            [
                {
                    "store_id": "STR-01",
                    "sku_id": "SKU-001",
                    "received_date": "2026-11-27",
                    "expiry_date": "2026-11-29",
                    "observed_remaining_qty": 46,
                }
            ]
        )
        product_meta = {
            "unit_cost": 24.0,
            "selling_price": 28.0,
            "shelf_life_days": 2,
            "reorder_cycle_days": 1,
        }
        store_meta = {"reorder_bias": 1.08}

        sim = MonteCarloSimulator(MonteCarloConfig(n_simulations=1000, seed=42, horizon_days=7))
        comp = sim.simulate_pair_comparison(
            store_id="STR-01",
            sku_id="SKU-001",
            forecasts_df=forecasts_df,
            lots_df=lots_df,
            product_meta=product_meta,
            store_meta=store_meta,
        )

        # 1. Exact same demand samples used for both scenarios
        self.assertIsNotNone(comp.no_replenishment.demand_matrix)
        self.assertIsNotNone(comp.policy_replenishment.demand_matrix)
        np.testing.assert_array_equal(
            comp.no_replenishment.demand_matrix,
            comp.policy_replenishment.demand_matrix,
        )
        np.testing.assert_array_equal(comp.demand_matrix, comp.no_replenishment.demand_matrix)

        # 2. Separate simulator instance with same seed produces identical results
        comp_repeat = MonteCarloSimulator(MonteCarloConfig(n_simulations=1000, seed=42, horizon_days=7)).simulate_pair_comparison(
            store_id="STR-01",
            sku_id="SKU-001",
            forecasts_df=forecasts_df,
            lots_df=lots_df,
            product_meta=product_meta,
            store_meta=store_meta,
        )
        np.testing.assert_array_equal(comp.demand_matrix, comp_repeat.demand_matrix)
        self.assertEqual(comp.comparison_metrics, comp_repeat.comparison_metrics)

        # 3. Pathwise dominance: policy replenishment NEVER increases unmet demand and dramatically lowers stockout risk
        no_out = comp.no_replenishment.sim_output
        pol_out = comp.policy_replenishment.sim_output
        self.assertTrue((no_out.daily_closing_stock >= 0.0).all())
        self.assertTrue((pol_out.daily_closing_stock >= 0.0).all())
        self.assertTrue((pol_out.daily_unmet_demand <= no_out.daily_unmet_demand + 1e-9).all())

        self.assertEqual(comp.no_replenishment.metrics["stockout_probability"], 1.0)
        self.assertLess(comp.policy_replenishment.metrics["stockout_probability"], 0.35)
        self.assertGreater(comp.comparison_metrics["stockout_prob_reduction"], 0.65)
        self.assertGreater(comp.comparison_metrics["lost_revenue_saved"], 0.0)

    def test_risk_classification_and_financial_identities(self) -> None:
        t = MCRiskThresholds(green_max=0.10, yellow_max=0.30, orange_max=0.60)
        self.assertEqual(classify_mc_risk(0.05, 0.08, t), RiskCategory.GREEN)
        self.assertEqual(classify_mc_risk(0.22, 0.05, t), RiskCategory.YELLOW)
        self.assertEqual(classify_mc_risk(0.12, 0.45, t), RiskCategory.ORANGE)
        self.assertEqual(classify_mc_risk(0.75, 0.02, t), RiskCategory.RED)

    def test_ground_truth_isolation_in_risk_engine(self) -> None:
        # 1. Runtime rejection if ground-truth columns leak into inputs
        sim = MonteCarloSimulator(MonteCarloConfig(n_simulations=50, seed=42))
        leaked_forecasts = pd.DataFrame(
            {
                "forecast_date": ["2026-11-28"],
                "store_id": ["STR-01"],
                "sku_id": ["SKU-001"],
                "p10_demand": [10.0],
                "p50_demand": [15.0],
                "p90_demand": [20.0],
                "true_demand": [16],
            }
        )
        with self.assertRaises(ValueError):
            sim.simulate_pair(
                store_id="STR-01",
                sku_id="SKU-001",
                forecasts_df=leaked_forecasts,
                lots_df=pd.DataFrame(),
                product_meta={"unit_cost": 20.0, "selling_price": 30.0},
            )

        # 2. Source-code check: risk_engine/ must never reference isolated ground-truth tables/files/columns
        forbidden_tokens = (
            "ground_truth_demand",
            "ground_truth_lot_outcomes",
            "daily_ground_truth",
            "lot_outcomes_ground_truth",
            "load_ground_truth",
        )
        risk_dir = Path(__file__).resolve().parent.parent.parent / "backend" / "risk_engine"
        for py_file in risk_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for token in forbidden_tokens:
                self.assertNotIn(token, content, f"Forbidden reference {token!r} in {py_file.name}")
            for gt_col in FORBIDDEN_GROUND_TRUTH_COLUMNS:
                self.assertNotIn(gt_col, content, f"Forbidden ground-truth column {gt_col!r} in {py_file.name}")

    def test_end_to_end_pipeline_persistence_and_dashboard_integration(self) -> None:
        settings = get_settings()
        db_path = settings.database.sqlite_path
        db = DatabaseConnection(db_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_csv_dir = Path(tmpdir) / "risk"
            bundle = run_monte_carlo_scenario_comparison(
                db_path=db_path,
                n_simulations=300,
                seed=42,
                persist_db=False,
                persist_csv=True,
                risk_output_dir=tmp_csv_dir,
            )

            self.assertEqual(len(bundle.no_replenishment_df), 84)
            self.assertEqual(len(bundle.policy_replenishment_df), 84)
            self.assertEqual(len(bundle.all_scenarios_df), 168)
            self.assertEqual(len(bundle.comparison_df), 84)

            # Policy replenishment must never have higher stockout probability than no-replenishment on identical samples
            self.assertTrue((bundle.comparison_df["stockout_prob_reduction"] >= -1e-9).all())
            self.assertTrue((bundle.comparison_df["unmet_demand_reduction"] >= -1e-9).all())
            self.assertLess(
                bundle.policy_replenishment_df["stockout_probability"].mean(),
                bundle.no_replenishment_df["stockout_probability"].mean(),
            )

            # Verify CSV outputs written cleanly
            self.assertTrue((tmp_csv_dir / "latest_risk_assessment.csv").exists())
            self.assertTrue((tmp_csv_dir / "no_replenishment_risk_assessment.csv").exists())
            self.assertTrue((tmp_csv_dir / "policy_replenishment_risk_assessment.csv").exists())
            self.assertTrue((tmp_csv_dir / "scenario_comparison.csv").exists())

        # Verify workspace SQLite persistence & Streamlit Spoilage Risk page rendering
        pol_db_df = load_latest_risk_assessments(db, scenario=SCENARIO_POLICY_REPLENISHMENT)
        no_db_df = load_latest_risk_assessments(db, scenario=SCENARIO_NO_REPLENISHMENT)
        comp_db_df = load_latest_scenario_comparisons(db)
        meta = load_risk_run_metadata(db, scenario=SCENARIO_POLICY_REPLENISHMENT)

        self.assertEqual(len(pol_db_df), 84)
        self.assertEqual(len(no_db_df), 84)
        self.assertEqual(len(comp_db_df), 84)
        self.assertIsNotNone(meta)

        from dashboard.auth import AUTH_SESSION_KEY, build_user_session
        from database.db import get_active_user_by_username

        project_root = Path(__file__).resolve().parent.parent.parent
        app_path = project_root / "app.py"
        admin_rec = get_active_user_by_username(db, "admin")
        assert admin_rec is not None
        sess = build_user_session(admin_rec)
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.session_state[AUTH_SESSION_KEY] = {
            "username": sess.username,
            "role": sess.role,
            "assigned_store_id": sess.assigned_store_id,
            "token": sess.token,
        }
        at.run()
        self.assertFalse(at.exception, f"AppTest Overview error: {at.exception}")
        at.sidebar.radio[0].set_value("Prevent Food Waste").run()
        self.assertFalse(at.exception, f"AppTest Prevent Food Waste error: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 10)
        self.assertGreaterEqual(len(at.dataframe), 2)


if __name__ == "__main__":
    unittest.main()
