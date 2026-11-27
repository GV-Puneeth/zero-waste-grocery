"""End-to-end Monte Carlo risk pipeline for the Zero-Waste Grocery project.

This pipeline:
  1. Loads the latest 7-day LightGBM demand forecasts from SQLite (observed data only).
  2. Loads all active observed inventory lots from SQLite.
  3. Loads product metadata (prices, shelf-life) from SQLite.
  4. Runs MonteCarloSimulator.simulate_all() to simulate 1,000+ demand scenarios.
  5. Computes risk metrics for each of the 84 store × product pairs.
  6. Classifies each pair as GREEN / YELLOW / ORANGE / RED.
  7. Persists results to SQLite (monte_carlo_risk_assessments table) and CSV.
  8. Returns a DataFrame of 84 risk assessment records.

Usage
-----
CLI:
    python -m risk_engine.pipeline

Programmatic:
    from risk_engine.pipeline import run_monte_carlo_risk_pipeline
    risk_df = run_monte_carlo_risk_pipeline(n_simulations=1000)

Ground-Truth Isolation
----------------------
This pipeline NEVER reads from:
  - daily_ground_truth.csv
  - lot_outcomes_ground_truth.csv
  - ground_truth_demand SQLite table
  - ground_truth_lot_outcomes SQLite table
  - Any column containing simulated true demand, spoilage, or lost sales

Ground-truth data is reserved exclusively for evaluation/backtesting.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path

import pandas as pd

from config.settings import get_settings
from database.db import (
    get_database,
    initialize_database,
    load_all_active_inventory_lots,
    load_latest_forecasts_df,
    load_products_df,
    load_stores_df,
    save_risk_assessments,
)
from database.connection import DatabaseConnection
from risk_engine.monte_carlo import MonteCarloConfig, MonteCarloSimulator
from risk_engine.risk_classifier import (
    MCRiskThresholds,
    RiskAssessmentRecord,
    RiskCategory,
    classify_mc_risk,
)

logger = logging.getLogger(__name__)

_RISK_CSV_FILENAME = "latest_risk_assessment.csv"


def run_monte_carlo_risk_pipeline(
    db_path: Path | None = None,
    n_simulations: int = 1_000,
    seed: int = 42,
    horizon_days: int = 7,
    persist_db: bool = True,
    persist_csv: bool = True,
    thresholds: MCRiskThresholds | None = None,
) -> pd.DataFrame:
    """Run the complete Monte Carlo risk assessment pipeline.

    Parameters
    ----------
    db_path:
        Path to SQLite database. Uses settings default if None.
    n_simulations:
        Number of Monte Carlo scenarios per store-product pair (≥1000 recommended).
    seed:
        Base random seed for reproducibility.
    horizon_days:
        Forecast horizon in days (must be 7 to match LightGBM outputs).
    persist_db:
        If True, save results to the SQLite monte_carlo_risk_assessments table.
    persist_csv:
        If True, save results to storage/risk/latest_risk_assessment.csv.
    thresholds:
        Custom MCRiskThresholds. Uses GREEN<10%/YELLOW<30%/ORANGE<60%/RED otherwise.

    Returns
    -------
    pd.DataFrame with one row per (store_id, sku_id) pair — 84 rows for a full run.
    """
    settings = get_settings()
    db = get_database(db_path)
    initialize_database(db)

    logger.info("Phase 4 Monte Carlo Risk Pipeline starting (%d simulations)...", n_simulations)

    # --- Load observed inputs (never ground truth) ---
    forecasts_df = load_latest_forecasts_df(db)
    if forecasts_df.empty:
        raise RuntimeError(
            "No demand forecasts found in SQLite. "
            "Run the Phase 3 forecasting pipeline first:\n"
            "  .venv/bin/python -m forecasting.pipeline"
        )

    inventory_lots_df = load_all_active_inventory_lots(db)
    products_df = load_products_df(db)
    stores_df = load_stores_df(db)

    logger.info(
        "Loaded %d forecast rows, %d inventory lots, %d products, %d stores.",
        len(forecasts_df),
        len(inventory_lots_df),
        len(products_df),
        len(stores_df),
    )

    # --- Monte Carlo simulation ---
    config = MonteCarloConfig(
        n_simulations=n_simulations,
        seed=seed,
        horizon_days=horizon_days,
    )
    simulator = MonteCarloSimulator(config)

    mc_results = simulator.simulate_all(
        forecasts_df=forecasts_df,
        inventory_lots_df=inventory_lots_df,
        products_df=products_df,
        stores_df=stores_df,
    )

    logger.info("Simulated %d store × product pairs.", len(mc_results))

    # --- Build risk assessment records ---
    run_id = _make_run_id()
    model_version = _extract_model_version(forecasts_df)
    thresholds = thresholds or MCRiskThresholds()

    # Build lookup for store/product names
    store_name_map = _build_name_map(stores_df, "store_id", "store_name")
    product_name_map = _build_name_map(products_df, "sku_id", "name")
    product_category_map = _build_name_map(products_df, "sku_id", "category")

    records: list[RiskAssessmentRecord] = []

    for (store_id, sku_id), result in mc_results.items():
        metrics = result.metrics
        risk_cat = classify_mc_risk(
            stockout_probability=metrics["stockout_probability"],
            spoilage_probability=metrics["spoilage_probability"],
            thresholds=thresholds,
        )

        record = RiskAssessmentRecord(
            run_id=run_id,
            store_id=store_id,
            store_name=store_name_map.get(store_id, store_id),
            sku_id=sku_id,
            product_name=product_name_map.get(sku_id, sku_id),
            category=product_category_map.get(sku_id, "Unknown"),
            horizon_days=horizon_days,
            stockout_probability=metrics["stockout_probability"],
            spoilage_probability=metrics["spoilage_probability"],
            expected_unmet_demand=metrics["expected_unmet_demand"],
            expected_waste_units=metrics["expected_waste_units"],
            expected_spoilage_cost=metrics["expected_spoilage_cost"],
            expected_lost_revenue=metrics["expected_lost_revenue"],
            total_risk_exposure=metrics["total_risk_exposure"],
            expected_closing_inventory=metrics["expected_closing_inventory"],
            excess_inventory_units=metrics["excess_inventory_units"],
            inventory_to_demand_ratio=metrics["inventory_to_demand_ratio"],
            avg_stockout_days=metrics["avg_stockout_days"],
            expiring_1d_units=metrics["expiring_1d_units"],
            expiring_3d_units=metrics["expiring_3d_units"],
            expiring_7d_units=metrics["expiring_7d_units"],
            risk_category=risk_cat,
            simulation_count=n_simulations,
            model_version=model_version,
        )
        records.append(record)

    # Convert to DataFrame
    risk_df = pd.DataFrame([r.to_dict() for r in records])

    logger.info(
        "Risk categories: GREEN=%d YELLOW=%d ORANGE=%d RED=%d",
        (risk_df["risk_category"] == "GREEN").sum(),
        (risk_df["risk_category"] == "YELLOW").sum(),
        (risk_df["risk_category"] == "ORANGE").sum(),
        (risk_df["risk_category"] == "RED").sum(),
    )

    # --- Persist to SQLite ---
    if persist_db:
        rows_saved = save_risk_assessments(db, run_id, risk_df)
        logger.info("Saved %d risk records to SQLite (run_id=%s).", rows_saved, run_id)

    # --- Persist to CSV ---
    if persist_csv:
        risk_dir = settings.paths.storage_dir / "risk"
        risk_dir.mkdir(parents=True, exist_ok=True)
        csv_path = risk_dir / _RISK_CSV_FILENAME
        risk_df.to_csv(csv_path, index=False)
        logger.info("Saved risk assessment CSV to %s.", csv_path)

    return risk_df


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _make_run_id() -> str:
    """Generate a timestamped run ID."""
    now = datetime.datetime.now(datetime.timezone.utc)
    return f"mc_{now.strftime('%Y%m%dT%H%M%SZ')}"


def _extract_model_version(forecasts_df: pd.DataFrame) -> str:
    """Extract model version string from forecasts DataFrame."""
    if "model_version" in forecasts_df.columns and not forecasts_df["model_version"].empty:
        version = forecasts_df["model_version"].dropna().iloc[0] if not forecasts_df["model_version"].isna().all() else ""
        return str(version) if version else "unknown"
    return "unknown"


def _build_name_map(df: pd.DataFrame, id_col: str, name_col: str) -> dict[str, str]:
    """Build a {id: name} lookup dict from a DataFrame."""
    if df.empty or id_col not in df.columns or name_col not in df.columns:
        return {}
    return dict(zip(df[id_col], df[name_col]))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 70)
    print("Zero-Waste Grocery — Phase 4: Monte Carlo Risk Pipeline")
    print("=" * 70)

    risk_df = run_monte_carlo_risk_pipeline(
        n_simulations=1_000,
        seed=42,
        persist_db=True,
        persist_csv=True,
    )

    print(f"\n✅ Pipeline complete — {len(risk_df)} risk records generated.")
    print("\nRisk Category Summary:")
    print(risk_df["risk_category"].value_counts().to_string())
    print("\nTop 10 Highest-Risk Store × Product Pairs (by Total Risk Exposure):")
    display_cols = [
        "store_name", "product_name", "category",
        "risk_category", "stockout_probability", "spoilage_probability",
        "expected_spoilage_cost", "expected_lost_revenue", "total_risk_exposure",
    ]
    top10 = risk_df.nlargest(10, "total_risk_exposure")[display_cols]
    print(top10.to_string(index=False))
    print("\nResults saved to:")
    settings = get_settings()
    print(f"  CSV: {settings.paths.storage_dir / 'risk' / _RISK_CSV_FILENAME}")
    print(f"  DB:  {settings.database.sqlite_path} → monte_carlo_risk_assessments")
    sys.exit(0)
