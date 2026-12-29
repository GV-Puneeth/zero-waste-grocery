"""Validation tests for Phase 3: LightGBM probabilistic demand forecasting."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from data.simulator import RetailDataSimulator, SimulationConfig
from database.connection import DatabaseConnection
from database.db import load_latest_forecast_run, load_latest_forecasts_df
from forecasting.features import FEATURE_COLUMNS, build_forecast_features
from forecasting.model import QuantileLightGBMForecaster, QuantileModelConfig
from forecasting.predict import generate_seven_day_forecasts
from forecasting.preprocessing import (
    FORBIDDEN_GROUND_TRUTH_COLUMNS,
    ObservedDataPreprocessor,
)
from forecasting.train import chronological_split, train_quantile_forecaster


class ForecastingPipelineTests(unittest.TestCase):
    """End-to-end verification of leak-free preprocessing, quantile training, and 7-day forecasts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.sim_dir = cls.tmp_path / "generated"
        cls.db_path = cls.tmp_path / "forecast_test.db"
        cls.artifact_dir = cls.tmp_path / "models" / "lightgbm_quantile"
        cls.forecast_dir = cls.tmp_path / "forecasts"

        cls.sim_result = RetailDataSimulator(
            SimulationConfig(end_date=date(2026, 11, 27), months=24, seed=42, output_dir=cls.sim_dir)
        ).simulate(persist_csv=True, persist_db=True, db_path=cls.db_path)

        cls.preprocessor = ObservedDataPreprocessor()
        cls.prep_result = cls.preprocessor.preprocess(
            sales_df=cls.sim_result.observed_sales_df,
            inventory_df=cls.sim_result.observed_inventory_df,
            stores_df=cls.sim_result.stores_df,
            products_df=cls.sim_result.products_df,
            weather_df=cls.sim_result.weather_df,
            holidays_df=cls.sim_result.holidays_df,
            promotions_df=cls.sim_result.promotions_df,
        )
        cls.feature_df = build_forecast_features(cls.prep_result.data, drop_warmup_rows=True)

        cls.train_out = train_quantile_forecaster(
            db_path=cls.db_path,
            csv_dir=cls.sim_dir,
            artifact_dir=cls.artifact_dir,
            forecast_output_dir=cls.forecast_dir,
            model_config=QuantileModelConfig(n_estimators=150, early_stopping_rounds=20),
            persist_db=True,
        )
        cls.forecasts_df = generate_seven_day_forecasts(
            horizon_days=7,
            db_path=cls.db_path,
            csv_dir=cls.sim_dir,
            artifact_dir=cls.artifact_dir,
            forecast_output_dir=cls.forecast_dir,
            run_id=cls.train_out.run_id,
            persist_csv=True,
            persist_db=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_preprocessing_and_feature_generation(self) -> None:
        for col in FEATURE_COLUMNS:
            self.assertIn(col, self.feature_df.columns, f"Missing engineered feature: {col}")
            self.assertFalse(self.feature_df[col].isna().any(), f"NaNs found in feature: {col}")

        report = self.prep_result.report
        self.assertEqual(report.store_count, 6)
        self.assertEqual(report.product_count, 14)
        self.assertGreater(report.censored_rows, 0)

        # Verify stockout-censored target adjustment is at least observed sales
        censored = self.prep_result.data[self.prep_result.data["is_stockout_censored"] == 1]
        self.assertTrue((censored["target_demand"] >= censored["cleaned_sales"]).all())
        self.assertTrue((censored["sample_weight"] < 1.0).all())

    def test_no_future_data_leakage_in_features(self) -> None:
        cutoff = pd.Timestamp("2026-06-01")
        sales_perturbed = self.sim_result.observed_sales_df.copy()
        inv_perturbed = self.sim_result.observed_inventory_df.copy()

        sales_dates = pd.to_datetime(sales_perturbed["date"])
        inv_dates = pd.to_datetime(inv_perturbed["date"])
        sales_perturbed.loc[sales_dates > cutoff, "observed_units_sold"] = 99999
        sales_perturbed.loc[sales_dates > cutoff, "stockout_flag"] = 1
        inv_perturbed.loc[inv_dates > cutoff, "closing_stock_observed"] = 0

        prep_perturbed = self.preprocessor.preprocess(
            sales_df=sales_perturbed,
            inventory_df=inv_perturbed,
            stores_df=self.sim_result.stores_df,
            products_df=self.sim_result.products_df,
            weather_df=self.sim_result.weather_df,
            holidays_df=self.sim_result.holidays_df,
            promotions_df=self.sim_result.promotions_df,
        )
        feat_perturbed = build_forecast_features(prep_perturbed.data, drop_warmup_rows=True)

        orig_pre = self.feature_df[pd.to_datetime(self.feature_df["date"]) <= cutoff].reset_index(drop=True)
        pert_pre = feat_perturbed[pd.to_datetime(feat_perturbed["date"]) <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(orig_pre[list(FEATURE_COLUMNS)], pert_pre[list(FEATURE_COLUMNS)])

    def test_ground_truth_isolation(self) -> None:
        # 1. Runtime rejection if ground-truth columns are passed to preprocessing/features
        leaked_sales = self.sim_result.observed_sales_df.copy()
        leaked_sales["true_demand"] = self.sim_result.ground_truth_demand_df["true_demand"]
        with self.assertRaises(ValueError):
            self.preprocessor.preprocess(
                sales_df=leaked_sales,
                inventory_df=self.sim_result.observed_inventory_df,
                stores_df=self.sim_result.stores_df,
                products_df=self.sim_result.products_df,
            )

        # 2. Source-code check: forecasting/ must never query/read ground-truth tables or CSVs
        forbidden_tokens = (
            "ground_truth_demand",
            "ground_truth_lot_outcomes",
            "daily_ground_truth",
            "lot_outcomes_ground_truth",
            "load_ground_truth",
        )
        forecasting_dir = Path(__file__).resolve().parent.parent.parent / "backend" / "forecasting"
        for py_file in forecasting_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for token in forbidden_tokens:
                self.assertNotIn(token, content, f"Forbidden reference to {token} in {py_file.name}")
            if py_file.name == "preprocessing.py":
                continue  # defines FORBIDDEN_GROUND_TRUTH_COLUMNS guard list
            for gt_col in FORBIDDEN_GROUND_TRUTH_COLUMNS:
                self.assertNotIn(gt_col, content, f"Forbidden column {gt_col} in {py_file.name}")

    def test_chronological_splitting(self) -> None:
        splits = chronological_split(self.feature_df)
        train_dates = pd.to_datetime(splits.train_df["date"])
        val_dates = pd.to_datetime(splits.val_df["date"])
        test_dates = pd.to_datetime(splits.test_df["date"])

        self.assertLess(train_dates.max(), val_dates.min())
        self.assertLess(val_dates.max(), test_dates.min())
        self.assertEqual(set(train_dates) & set(val_dates), set())
        self.assertEqual(set(val_dates) & set(test_dates), set())

    def test_model_training_artifact_reload_and_quantile_invariants(self) -> None:
        loaded = QuantileLightGBMForecaster.load(self.artifact_dir)
        preds = loaded.predict_quantiles(self.train_out.splits.test_df)

        self.assertEqual(list(preds.columns), ["p10_demand", "p50_demand", "p90_demand"])
        self.assertTrue((preds["p10_demand"] >= 0.0).all())
        self.assertTrue((preds["p10_demand"] <= preds["p50_demand"]).all())
        self.assertTrue((preds["p50_demand"] <= preds["p90_demand"]).all())

        ev = self.train_out.evaluation_report
        self.assertGreater(ev.eligible_test_rows, 0)
        self.assertGreater(ev.mae, 0.0)
        self.assertLess(ev.wmape, ev.baseline_wmape)
        self.assertGreater(ev.coverage_80pct, 0.50)

    def test_seven_day_forecast_coverage_and_invariants(self) -> None:
        df = self.forecasts_df
        required_cols = {
            "forecast_date",
            "store_id",
            "store_name",
            "sku_id",
            "product_name",
            "p10_demand",
            "p50_demand",
            "p90_demand",
            "model_version",
            "generated_at",
        }
        self.assertTrue(required_cols.issubset(df.columns))

        # 6 stores x 14 products x 7 days = 588 rows
        self.assertEqual(df["store_id"].nunique(), 6)
        self.assertEqual(df["sku_id"].nunique(), 14)
        self.assertEqual(df["forecast_date"].nunique(), 7)
        self.assertEqual(len(df), 6 * 14 * 7)

        # Strictly after last observed date (2026-11-27 -> 2026-11-28 .. 2026-12-04)
        self.assertEqual(df["forecast_date"].min(), "2026-11-28")
        self.assertEqual(df["forecast_date"].max(), "2026-12-04")

        self.assertTrue(np.isfinite(df[["p10_demand", "p50_demand", "p90_demand"]].to_numpy()).all())
        self.assertTrue((df["p10_demand"] >= 0.0).all())
        self.assertTrue((df["p10_demand"] <= df["p50_demand"]).all())
        self.assertTrue((df["p50_demand"] <= df["p90_demand"]).all())

        # SQLite persistence check
        db = DatabaseConnection(self.db_path)
        run_meta = load_latest_forecast_run(db)
        self.assertIsNotNone(run_meta)
        db_forecasts = load_latest_forecasts_df(db)
        self.assertEqual(len(db_forecasts), 588)

    def test_dashboard_demand_forecasting_page_integration(self) -> None:
        from dashboard.auth import AUTH_SESSION_KEY, build_user_session
        from database.db import get_active_user_by_username

        project_root = Path(__file__).resolve().parent.parent.parent
        app_path = project_root / "app.py"
        admin_rec = get_active_user_by_username(DatabaseConnection(self.db_path), "admin")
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
        at.sidebar.radio[0].set_value("Demand & Stock").run()
        self.assertFalse(at.exception, f"AppTest Demand & Stock error: {at.exception}")
        # Ensure live forecast metrics and forecast tables are rendered (not placeholder-only)
        self.assertGreaterEqual(len(at.metric), 9)
        self.assertGreaterEqual(len(at.dataframe), 3)


if __name__ == "__main__":
    unittest.main()
