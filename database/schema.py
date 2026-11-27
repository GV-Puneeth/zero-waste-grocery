"""SQLite DDL schema definitions, safe migrations, and initialization helper."""

from __future__ import annotations

import sqlite3

from database.connection import DatabaseConnection

SCHEMA_STATEMENTS: tuple[str, ...] = (
    # --- Observed Operational Tables ---
    """
    CREATE TABLE IF NOT EXISTS stores (
        store_id TEXT PRIMARY KEY,
        store_name TEXT NOT NULL,
        neighborhood TEXT NOT NULL,
        store_format TEXT NOT NULL,
        demand_multiplier REAL NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS products (
        sku_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        unit TEXT NOT NULL DEFAULT 'unit',
        purchase_price REAL NOT NULL DEFAULT 0.0,
        selling_price REAL NOT NULL DEFAULT 0.0,
        unit_cost REAL NOT NULL,
        base_price REAL NOT NULL,
        shelf_life_days INTEGER NOT NULL,
        storage_requirements TEXT NOT NULL DEFAULT '',
        storage_temp_zone TEXT NOT NULL DEFAULT 'chilled'
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS weather_records (
        date TEXT PRIMARY KEY,
        temp_c REAL NOT NULL,
        humidity_pct REAL NOT NULL,
        rainfall_mm REAL NOT NULL,
        weather_condition TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS holidays (
        date TEXT PRIMARY KEY,
        holiday_name TEXT NOT NULL,
        holiday_type TEXT NOT NULL,
        demand_boost_factor REAL NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS promotions (
        promo_id TEXT PRIMARY KEY,
        date TEXT NOT NULL,
        store_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        discount_pct REAL NOT NULL,
        promo_type TEXT NOT NULL,
        FOREIGN KEY (store_id) REFERENCES stores (store_id),
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS purchase_receipts (
        receipt_id TEXT PRIMARY KEY,
        receipt_date TEXT NOT NULL,
        posted_date TEXT NOT NULL,
        store_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        batch_id TEXT NOT NULL,
        ordered_qty INTEGER NOT NULL,
        received_qty INTEGER NOT NULL,
        unit_cost REAL NOT NULL,
        expiry_date TEXT NOT NULL,
        FOREIGN KEY (store_id) REFERENCES stores (store_id),
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS inventory_batches (
        batch_id TEXT PRIMARY KEY,
        sku_id TEXT NOT NULL,
        store_id TEXT NOT NULL,
        quantity_on_hand REAL NOT NULL,
        received_date TEXT NOT NULL,
        expiry_date TEXT NOT NULL,
        unit_cost REAL NOT NULL,
        current_price REAL NOT NULL,
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS inventory_lots_observed (
        batch_id TEXT PRIMARY KEY,
        store_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        received_date TEXT NOT NULL,
        expiry_date TEXT NOT NULL,
        initial_qty INTEGER NOT NULL,
        observed_remaining_qty INTEGER NOT NULL,
        unit_cost REAL NOT NULL,
        current_price REAL NOT NULL,
        status TEXT NOT NULL,
        FOREIGN KEY (store_id) REFERENCES stores (store_id),
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS observed_sales (
        date TEXT NOT NULL,
        store_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        observed_units_sold INTEGER NOT NULL,
        stockout_flag INTEGER NOT NULL,
        base_price REAL NOT NULL,
        discount_pct REAL NOT NULL,
        observed_price REAL NOT NULL,
        promo_flag INTEGER NOT NULL,
        PRIMARY KEY (date, store_id, sku_id),
        FOREIGN KEY (store_id) REFERENCES stores (store_id),
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS observed_inventory (
        date TEXT NOT NULL,
        store_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        opening_stock_observed INTEGER NOT NULL,
        received_qty_posted INTEGER NOT NULL,
        closing_stock_observed INTEGER NOT NULL,
        PRIMARY KEY (date, store_id, sku_id),
        FOREIGN KEY (store_id) REFERENCES stores (store_id),
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
    # --- Downstream Pipeline & Agent Tables ---
    """
    CREATE TABLE IF NOT EXISTS demand_forecasts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        store_id TEXT NOT NULL,
        store_name TEXT NOT NULL DEFAULT '',
        sku_id TEXT NOT NULL,
        product_name TEXT NOT NULL DEFAULT '',
        forecast_date TEXT NOT NULL,
        predicted_units REAL NOT NULL,
        p10_demand REAL NOT NULL DEFAULT 0.0,
        p50_demand REAL NOT NULL DEFAULT 0.0,
        p90_demand REAL NOT NULL DEFAULT 0.0,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL DEFAULT '',
        generated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS forecast_runs (
        run_id TEXT PRIMARY KEY,
        model_version TEXT NOT NULL,
        trained_at TEXT NOT NULL,
        train_start TEXT NOT NULL,
        train_end TEXT NOT NULL,
        val_start TEXT NOT NULL,
        val_end TEXT NOT NULL,
        test_start TEXT NOT NULL,
        test_end TEXT NOT NULL,
        mae REAL NOT NULL,
        rmse REAL NOT NULL,
        wmape REAL NOT NULL,
        pinball_p10 REAL NOT NULL,
        pinball_p50 REAL NOT NULL,
        pinball_p90 REAL NOT NULL,
        mean_pinball_loss REAL NOT NULL,
        coverage_80pct REAL NOT NULL,
        baseline_mae REAL NOT NULL,
        baseline_rmse REAL NOT NULL,
        baseline_wmape REAL NOT NULL,
        eligible_test_rows INTEGER NOT NULL,
        censored_test_rows INTEGER NOT NULL,
        artifact_path TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS waste_risk_assessments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        batch_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        store_id TEXT NOT NULL,
        days_to_expiry INTEGER NOT NULL,
        quantity_on_hand REAL NOT NULL,
        forecasted_demand_until_expiry REAL NOT NULL,
        projected_unsold_units REAL NOT NULL,
        estimated_waste_cost REAL NOT NULL,
        risk_score REAL NOT NULL,
        risk_level TEXT NOT NULL,
        assessed_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_recommendations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        agent_role TEXT NOT NULL,
        store_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        batch_id TEXT NOT NULL,
        action_type TEXT NOT NULL,
        summary TEXT NOT NULL,
        rationale TEXT NOT NULL,
        parameters_json TEXT NOT NULL DEFAULT '{}',
        expected_waste_reduction_units REAL NOT NULL DEFAULT 0.0,
        expected_recovery_value REAL NOT NULL DEFAULT 0.0,
        confidence REAL NOT NULL DEFAULT 0.0,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS evaluation_runs (
        run_id TEXT PRIMARY KEY,
        evaluated_at TEXT NOT NULL,
        mae REAL,
        rmse REAL,
        wmape REAL,
        waste_reduction_pct REAL,
        recovered_revenue REAL,
        donated_units REAL
    );
    """,
    # --- Phase 4: Monte Carlo Risk Assessment Results (Observed Data Only) ---
    """
    CREATE TABLE IF NOT EXISTS monte_carlo_risk_assessments (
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
        simulated_at TEXT NOT NULL,
        FOREIGN KEY (store_id) REFERENCES stores (store_id),
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
    # --- Strictly Isolated Ground-Truth Tables (Evaluation / Backtesting Only) ---
    """
    CREATE TABLE IF NOT EXISTS ground_truth_demand (
        date TEXT NOT NULL,
        store_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        true_demand INTEGER NOT NULL,
        true_units_sold INTEGER NOT NULL,
        true_lost_demand INTEGER NOT NULL,
        true_spoilage_units INTEGER NOT NULL,
        true_opening_stock INTEGER NOT NULL,
        true_received_qty INTEGER NOT NULL,
        true_closing_stock INTEGER NOT NULL,
        true_waste_cost REAL NOT NULL,
        true_lost_revenue REAL NOT NULL,
        PRIMARY KEY (date, store_id, sku_id),
        FOREIGN KEY (store_id) REFERENCES stores (store_id),
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS ground_truth_lot_outcomes (
        batch_id TEXT PRIMARY KEY,
        store_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        received_date TEXT NOT NULL,
        expiry_date TEXT NOT NULL,
        initial_qty INTEGER NOT NULL,
        true_sold_qty INTEGER NOT NULL,
        true_spoiled_qty INTEGER NOT NULL,
        true_remaining_qty INTEGER NOT NULL,
        FOREIGN KEY (store_id) REFERENCES stores (store_id),
        FOREIGN KEY (sku_id) REFERENCES products (sku_id)
    );
    """,
)

INDEX_STATEMENTS: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_observed_sales_date_store ON observed_sales (date, store_id);",
    "CREATE INDEX IF NOT EXISTS idx_observed_inventory_date_store ON observed_inventory (date, store_id);",
    "CREATE INDEX IF NOT EXISTS idx_inventory_batches_expiry ON inventory_batches (expiry_date, store_id);",
    "CREATE INDEX IF NOT EXISTS idx_promotions_date_store ON promotions (date, store_id);",
    "CREATE INDEX IF NOT EXISTS idx_gt_demand_date_store ON ground_truth_demand (date, store_id);",
    "CREATE INDEX IF NOT EXISTS idx_mc_risk_run_id ON monte_carlo_risk_assessments (run_id);",
    "CREATE INDEX IF NOT EXISTS idx_mc_risk_store_sku ON monte_carlo_risk_assessments (store_id, sku_id);",
)

_PRODUCT_EXTRA_COLUMNS: dict[str, str] = {
    "unit": "TEXT NOT NULL DEFAULT 'unit'",
    "purchase_price": "REAL NOT NULL DEFAULT 0.0",
    "selling_price": "REAL NOT NULL DEFAULT 0.0",
    "storage_requirements": "TEXT NOT NULL DEFAULT ''",
}

_DEMAND_FORECAST_EXTRA_COLUMNS: dict[str, str] = {
    "store_name": "TEXT NOT NULL DEFAULT ''",
    "product_name": "TEXT NOT NULL DEFAULT ''",
    "p10_demand": "REAL NOT NULL DEFAULT 0.0",
    "p50_demand": "REAL NOT NULL DEFAULT 0.0",
    "p90_demand": "REAL NOT NULL DEFAULT 0.0",
    "model_version": "TEXT NOT NULL DEFAULT ''",
}


def _ensure_columns(conn: sqlite3.Connection, table_name: str, extra_cols: dict[str, str]) -> None:
    """Idempotently add columns to an existing SQLite table."""
    existing_cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table_name});").fetchall()}
    for col_name, col_def in extra_cols.items():
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};")


def initialize_database(db: DatabaseConnection) -> None:
    """Create core SQLite tables, indexes, and idempotent schema updates."""
    with db.connect() as conn:
        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)
        _ensure_columns(conn, "products", _PRODUCT_EXTRA_COLUMNS)
        _ensure_columns(conn, "demand_forecasts", _DEMAND_FORECAST_EXTRA_COLUMNS)
        for index_sql in INDEX_STATEMENTS:
            conn.execute(index_sql)
