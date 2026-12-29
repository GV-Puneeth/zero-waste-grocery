"""SQLite persistence and observed-data query layer for Zero-Waste Grocery."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from config.settings import get_settings
from database.connection import DatabaseConnection
from database.schema import (
    ensure_database_initialized,
    hash_password,
    initialize_database,
    reset_database_init_cache,
    verify_password,
)

if TYPE_CHECKING:
    from data.simulator import SimulationResult


_SIMULATOR_TABLES_CLEAR_ORDER: tuple[str, ...] = (
    "ground_truth_lot_outcomes",
    "ground_truth_demand",
    "observed_inventory",
    "observed_sales",
    "inventory_lots_observed",
    "inventory_batches",
    "purchase_receipts",
    "promotions",
    "holidays",
    "weather_records",
    "products",
    "stores",
)


def get_database(db_path: Path | None = None) -> DatabaseConnection:
    """Create a DatabaseConnection using configured or explicit SQLite path."""
    target = Path(db_path) if db_path is not None else get_settings().database.sqlite_path
    return DatabaseConnection(target)


def _insert_dataframe(
    conn: Any,
    table_name: str,
    df: pd.DataFrame,
    columns: Iterable[str],
) -> int:
    """Bulk-insert DataFrame rows into SQLite inside an active transaction."""
    cols = list(columns)
    if df.empty:
        return 0
    placeholders = ", ".join("?" for _ in cols)
    col_list = ", ".join(cols)
    sql = f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders});"
    records = df[cols].itertuples(index=False, name=None)
    conn.executemany(sql, records)
    return len(df)


def save_simulation_to_db(result: SimulationResult, db: DatabaseConnection) -> dict[str, int]:
    """Persist simulated observed and ground-truth tables atomically in SQLite."""
    initialize_database(db)

    stores_df = result.stores_df.copy()
    if "reorder_bias" not in stores_df.columns:
        stores_df["reorder_bias"] = 1.0

    products_df = result.products_df.copy()
    if "reorder_cycle_days" not in products_df.columns:
        products_df["reorder_cycle_days"] = 3

    table_inserts: tuple[tuple[str, pd.DataFrame, tuple[str, ...]], ...] = (
        (
            "stores",
            stores_df,
            ("store_id", "store_name", "neighborhood", "store_format", "demand_multiplier", "reorder_bias"),
        ),
        (
            "products",
            products_df,
            (
                "sku_id",
                "name",
                "category",
                "unit",
                "purchase_price",
                "selling_price",
                "unit_cost",
                "base_price",
                "shelf_life_days",
                "storage_requirements",
                "storage_temp_zone",
                "reorder_cycle_days",
            ),
        ),
        (
            "weather_records",
            result.weather_df,
            ("date", "temp_c", "humidity_pct", "rainfall_mm", "weather_condition"),
        ),
        (
            "holidays",
            result.holidays_df,
            ("date", "holiday_name", "holiday_type", "demand_boost_factor"),
        ),
        (
            "promotions",
            result.promotions_df,
            ("promo_id", "date", "store_id", "sku_id", "discount_pct", "promo_type"),
        ),
        (
            "purchase_receipts",
            result.purchase_receipts_df,
            (
                "receipt_id",
                "receipt_date",
                "posted_date",
                "store_id",
                "sku_id",
                "batch_id",
                "ordered_qty",
                "received_qty",
                "unit_cost",
                "expiry_date",
            ),
        ),
        (
            "inventory_batches",
            result.active_batches_df,
            (
                "batch_id",
                "sku_id",
                "store_id",
                "quantity_on_hand",
                "received_date",
                "expiry_date",
                "unit_cost",
                "current_price",
            ),
        ),
        (
            "inventory_lots_observed",
            result.observed_lots_df,
            (
                "batch_id",
                "store_id",
                "sku_id",
                "received_date",
                "expiry_date",
                "initial_qty",
                "observed_remaining_qty",
                "unit_cost",
                "current_price",
                "status",
            ),
        ),
        (
            "observed_sales",
            result.observed_sales_df,
            (
                "date",
                "store_id",
                "sku_id",
                "observed_units_sold",
                "stockout_flag",
                "base_price",
                "discount_pct",
                "observed_price",
                "promo_flag",
            ),
        ),
        (
            "observed_inventory",
            result.observed_inventory_df,
            (
                "date",
                "store_id",
                "sku_id",
                "opening_stock_observed",
                "received_qty_posted",
                "closing_stock_observed",
            ),
        ),
        (
            "ground_truth_demand",
            result.ground_truth_demand_df,
            (
                "date",
                "store_id",
                "sku_id",
                "true_demand",
                "true_units_sold",
                "true_lost_demand",
                "true_spoilage_units",
                "true_opening_stock",
                "true_received_qty",
                "true_closing_stock",
                "true_waste_cost",
                "true_lost_revenue",
            ),
        ),
        (
            "ground_truth_lot_outcomes",
            result.ground_truth_lots_df,
            (
                "batch_id",
                "store_id",
                "sku_id",
                "received_date",
                "expiry_date",
                "initial_qty",
                "true_sold_qty",
                "true_spoiled_qty",
                "true_remaining_qty",
            ),
        ),
    )

    counts: dict[str, int] = {}
    with db.connect() as conn:
        for table_name in _SIMULATOR_TABLES_CLEAR_ORDER:
            conn.execute(f"DELETE FROM {table_name};")
        for table_name, df, cols in table_inserts:
            counts[table_name] = _insert_dataframe(conn, table_name, df, cols)
    return counts


def _query_df(db: DatabaseConnection, sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    """Execute a strictly read-only SQL query (`PRAGMA query_only = ON`) and return a DataFrame."""
    ensure_database_initialized(db)
    try:
        with db.connect(read_only=True) as conn:
            return pd.read_sql_query(sql, conn, params=params)
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "no such table" in msg or "no such column" in msg:
            reset_database_init_cache(db.db_path)
            ensure_database_initialized(db)
            with db.connect(read_only=True) as conn:
                return pd.read_sql_query(sql, conn, params=params)
        raise


def has_simulated_data(db: DatabaseConnection) -> bool:
    """Return True when simulated observed stores, products, and sales exist in SQLite."""
    if not db.db_path.exists():
        return False
    with db.connect(read_only=True) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
        if not {"stores", "products", "observed_sales"}.issubset(tables):
            return False
        store_count = conn.execute("SELECT COUNT(*) FROM stores;").fetchone()[0]
        sales_count = conn.execute("SELECT COUNT(*) FROM observed_sales;").fetchone()[0]
    return bool(store_count > 0 and sales_count > 0)


# ---------------------------------------------------------------------------
# Strictly Observed Data Loaders (Safe for Dashboard, Forecasting & Agents)
# ---------------------------------------------------------------------------


def load_stores_df(
    db: DatabaseConnection,
    store_id: str | None = None,
) -> pd.DataFrame:
    """Load Mysuru grocery store metadata (optionally restricted at SQL level to one store)."""
    if store_id:
        return _query_df(
            db,
            "SELECT * FROM stores WHERE store_id = ? ORDER BY store_id;",
            (store_id,),
        )
    return _query_df(db, "SELECT * FROM stores ORDER BY store_id;")


def load_products_df(db: DatabaseConnection) -> pd.DataFrame:
    """Load the 14 grocery products catalog."""
    return _query_df(db, "SELECT * FROM products ORDER BY sku_id;")


def load_observed_daily_sales_df(
    db: DatabaseConnection,
    store_id: str | None = None,
) -> pd.DataFrame:
    """Load aggregated daily observed sales (with optional store filter)."""
    if store_id:
        sql = """
            SELECT
                s.date,
                SUM(s.observed_units_sold) AS units_sold,
                SUM(s.observed_units_sold * s.observed_price) AS observed_revenue,
                SUM(s.stockout_flag) AS stockout_skus
            FROM observed_sales s
            WHERE s.store_id = ?
            GROUP BY s.date
            ORDER BY s.date;
        """
        df = _query_df(db, sql, (store_id,))
    else:
        sql = """
            SELECT
                s.date,
                SUM(s.observed_units_sold) AS units_sold,
                SUM(s.observed_units_sold * s.observed_price) AS observed_revenue,
                SUM(s.stockout_flag) AS stockout_skus
            FROM observed_sales s
            GROUP BY s.date
            ORDER BY s.date;
        """
        df = _query_df(db, sql)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_observed_sales_detail_df(
    db: DatabaseConnection,
    store_id: str | None = None,
    limit_days: int = 90,
) -> pd.DataFrame:
    """Load recent observed sales joined with store, product, weather, and promo metadata."""
    filters = ["s.date >= date((SELECT MAX(date) FROM observed_sales), ?)"]
    params: list[Any] = [f"-{int(limit_days)} day"]
    if store_id:
        filters.append("s.store_id = ?")
        params.append(store_id)
    where_clause = " AND ".join(filters)
    sql = f"""
        SELECT
            s.date,
            s.store_id,
            st.store_name,
            s.sku_id,
            p.name AS product_name,
            p.category,
            s.observed_units_sold,
            s.stockout_flag,
            s.observed_price,
            s.discount_pct,
            s.promo_flag,
            w.temp_c,
            w.rainfall_mm,
            w.weather_condition
        FROM observed_sales s
        JOIN stores st ON st.store_id = s.store_id
        JOIN products p ON p.sku_id = s.sku_id
        LEFT JOIN weather_records w ON w.date = s.date
        WHERE {where_clause}
        ORDER BY s.date DESC, s.store_id, s.sku_id;
    """
    return _query_df(db, sql, tuple(params))


def load_store_inventory_summary_df(
    db: DatabaseConnection,
    store_id: str | None = None,
) -> pd.DataFrame:
    """Load latest observed total inventory and value grouped by Mysuru store."""
    where_sql = "WHERE st.store_id = ?" if store_id else ""
    params: tuple[Any, ...] = (store_id,) if store_id else ()
    sql = f"""
        SELECT
            st.store_id,
            st.store_name,
            st.neighborhood,
            COALESCE(SUM(b.quantity_on_hand), 0) AS total_units,
            COALESCE(SUM(b.quantity_on_hand * b.unit_cost), 0.0) AS inventory_cost_value,
            COUNT(b.batch_id) AS active_lots
        FROM stores st
        LEFT JOIN inventory_batches b ON b.store_id = st.store_id
        {where_sql}
        GROUP BY st.store_id, st.store_name, st.neighborhood
        ORDER BY total_units DESC;
    """
    return _query_df(db, sql, params)


def load_category_inventory_summary_df(
    db: DatabaseConnection,
    store_id: str | None = None,
) -> pd.DataFrame:
    """Load current active observed inventory grouped by product category."""
    if store_id:
        sql = """
            SELECT
                p.category,
                COALESCE(SUM(b.quantity_on_hand), 0) AS total_units,
                COALESCE(SUM(b.quantity_on_hand * b.unit_cost), 0.0) AS inventory_cost_value,
                COUNT(DISTINCT p.sku_id) AS sku_count,
                COUNT(b.batch_id) AS active_lots
            FROM products p
            LEFT JOIN inventory_batches b ON b.sku_id = p.sku_id AND b.store_id = ?
            GROUP BY p.category
            ORDER BY total_units DESC;
        """
        return _query_df(db, sql, (store_id,))

    sql = """
        SELECT
            p.category,
            COALESCE(SUM(b.quantity_on_hand), 0) AS total_units,
            COALESCE(SUM(b.quantity_on_hand * b.unit_cost), 0.0) AS inventory_cost_value,
            COUNT(DISTINCT p.sku_id) AS sku_count,
            COUNT(b.batch_id) AS active_lots
        FROM products p
        LEFT JOIN inventory_batches b ON b.sku_id = p.sku_id
        GROUP BY p.category
        ORDER BY total_units DESC;
    """
    return _query_df(db, sql)


def load_nearing_expiry_batches_df(
    db: DatabaseConnection,
    lookahead_days: int = 3,
    store_id: str | None = None,
) -> pd.DataFrame:
    """Load active observable inventory batches expiring within lookahead_days."""
    params: list[Any] = [int(lookahead_days)]
    store_filter = ""
    if store_id:
        store_filter = "AND b.store_id = ?"
        params.append(store_id)

    sql = f"""
        WITH ref_date AS (
            SELECT COALESCE(MAX(date), date('now')) AS as_of_date FROM observed_sales
        )
        SELECT
            b.batch_id,
            b.store_id,
            st.store_name,
            b.sku_id,
            p.name AS product_name,
            p.category,
            b.quantity_on_hand,
            b.received_date,
            b.expiry_date,
            CAST(julianday(b.expiry_date) - julianday(ref.as_of_date) AS INTEGER) AS days_to_expiry,
            ROUND(b.quantity_on_hand * b.unit_cost, 2) AS at_risk_cost_value,
            p.storage_requirements
        FROM inventory_batches b
        CROSS JOIN ref_date ref
        JOIN stores st ON st.store_id = b.store_id
        JOIN products p ON p.sku_id = b.sku_id
        WHERE b.quantity_on_hand > 0
          AND CAST(julianday(b.expiry_date) - julianday(ref.as_of_date) AS INTEGER) <= ?
          {store_filter}
        ORDER BY days_to_expiry ASC, b.quantity_on_hand DESC;
    """
    return _query_df(db, sql, tuple(params))


def load_dashboard_snapshot(
    db: DatabaseConnection,
    lookahead_days: int = 3,
    store_id: str | None = None,
) -> dict[str, Any]:
    """Load aggregated observed operational KPIs and DataFrames for the Streamlit dashboard.

    When `store_id` is supplied, every operational query is restricted at the SQLite query level.
    """
    stores_df = load_stores_df(db, store_id=store_id)
    products_df = load_products_df(db)
    daily_sales_df = load_observed_daily_sales_df(db, store_id=store_id)
    store_inv_df = load_store_inventory_summary_df(db, store_id=store_id)
    category_inv_df = load_category_inventory_summary_df(db, store_id=store_id)
    expiring_df = load_nearing_expiry_batches_df(db, lookahead_days=lookahead_days, store_id=store_id)

    total_inventory_units = float(store_inv_df["total_units"].sum()) if not store_inv_df.empty else 0.0
    latest_date = daily_sales_df["date"].max().date().isoformat() if not daily_sales_df.empty else "N/A"
    latest_daily_sales = float(daily_sales_df["units_sold"].iloc[-1]) if not daily_sales_df.empty else 0.0
    avg_daily_sales = float(daily_sales_df["units_sold"].mean()) if not daily_sales_df.empty else 0.0
    expiring_units = float(expiring_df["quantity_on_hand"].sum()) if not expiring_df.empty else 0.0
    expiring_sku_count = int(expiring_df["sku_id"].nunique()) if not expiring_df.empty else 0

    return {
        "stores_count": len(stores_df),
        "products_count": len(products_df),
        "total_inventory_units": total_inventory_units,
        "latest_date": latest_date,
        "latest_daily_sales": latest_daily_sales,
        "avg_daily_sales": avg_daily_sales,
        "expiring_batches_count": len(expiring_df),
        "expiring_sku_count": expiring_sku_count,
        "expiring_units": expiring_units,
        "stores_df": stores_df,
        "products_df": products_df,
        "daily_sales_df": daily_sales_df,
        "store_inventory_df": store_inv_df,
        "category_inventory_df": category_inv_df,
        "nearing_expiry_df": expiring_df,
    }


def load_observed_forecast_inputs(db: DatabaseConnection) -> dict[str, pd.DataFrame]:
    """Load strictly observed tables required for demand forecasting.

    Ground-truth tables are explicitly excluded.
    """
    return {
        "stores": load_stores_df(db),
        "products": load_products_df(db),
        "sales": _query_df(db, "SELECT * FROM observed_sales ORDER BY store_id, sku_id, date;"),
        "inventory": _query_df(db, "SELECT * FROM observed_inventory ORDER BY store_id, sku_id, date;"),
        "weather": _query_df(db, "SELECT * FROM weather_records ORDER BY date;"),
        "holidays": _query_df(db, "SELECT * FROM holidays ORDER BY date;"),
        "promotions": _query_df(db, "SELECT * FROM promotions ORDER BY date, store_id, sku_id;"),
    }


def save_forecast_run(db: DatabaseConnection, run_record: dict[str, Any]) -> None:
    """Persist LightGBM training/evaluation run metadata to forecast_runs."""
    initialize_database(db)
    cols = (
        "run_id",
        "model_version",
        "trained_at",
        "train_start",
        "train_end",
        "val_start",
        "val_end",
        "test_start",
        "test_end",
        "mae",
        "rmse",
        "wmape",
        "pinball_p10",
        "pinball_p50",
        "pinball_p90",
        "mean_pinball_loss",
        "coverage_80pct",
        "baseline_mae",
        "baseline_rmse",
        "baseline_wmape",
        "eligible_test_rows",
        "censored_test_rows",
        "artifact_path",
    )
    placeholders = ", ".join("?" for _ in cols)
    sql = f"INSERT OR REPLACE INTO forecast_runs ({', '.join(cols)}) VALUES ({placeholders});"
    values = tuple(run_record[col] for col in cols)
    with db.connect() as conn:
        conn.execute(sql, values)


def save_7day_forecasts(
    db: DatabaseConnection,
    run_id: str,
    forecasts_df: pd.DataFrame,
    model_name: str = "lightgbm_quantile",
) -> int:
    """Persist generated 7-day P10/P50/P90 forecasts to demand_forecasts."""
    initialize_database(db)
    if forecasts_df.empty:
        return 0
    prepared = forecasts_df.copy()
    prepared["run_id"] = run_id
    prepared["model_name"] = model_name
    prepared["predicted_units"] = prepared["p50_demand"]
    prepared["forecast_date"] = pd.to_datetime(prepared["forecast_date"]).dt.strftime("%Y-%m-%d")
    prepared["generated_at"] = prepared["generated_at"].astype(str)

    cols = (
        "run_id",
        "store_id",
        "store_name",
        "sku_id",
        "product_name",
        "forecast_date",
        "predicted_units",
        "p10_demand",
        "p50_demand",
        "p90_demand",
        "model_name",
        "model_version",
        "generated_at",
    )
    with db.connect() as conn:
        conn.execute("DELETE FROM demand_forecasts WHERE run_id = ?;", (run_id,))
        return _insert_dataframe(conn, "demand_forecasts", prepared, cols)


def load_latest_forecast_run(db: DatabaseConnection) -> dict[str, Any] | None:
    """Fetch metadata for the most recent LightGBM training run, if present."""
    if not db.db_path.exists():
        return None
    with db.connect(read_only=True) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
        if "forecast_runs" not in tables:
            return None
        row = conn.execute("SELECT * FROM forecast_runs ORDER BY trained_at DESC LIMIT 1;").fetchone()
        return dict(row) if row is not None else None


def load_latest_forecasts_df(
    db: DatabaseConnection,
    store_id: str | None = None,
    sku_id: str | None = None,
) -> pd.DataFrame:
    """Load the latest generated 7-day probabilistic demand forecasts."""
    if not db.db_path.exists():
        return pd.DataFrame()
    with db.connect(read_only=True) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
        if "demand_forecasts" not in tables:
            return pd.DataFrame()

    filters = ["f.run_id = (SELECT run_id FROM demand_forecasts ORDER BY generated_at DESC, id DESC LIMIT 1)"]
    params: list[Any] = []
    if store_id:
        filters.append("f.store_id = ?")
        params.append(store_id)
    if sku_id:
        filters.append("f.sku_id = ?")
        params.append(sku_id)
    where_clause = " AND ".join(filters)

    sql = f"""
        SELECT
            f.run_id,
            f.forecast_date,
            f.store_id,
            COALESCE(NULLIF(f.store_name, ''), st.store_name) AS store_name,
            f.sku_id,
            COALESCE(NULLIF(f.product_name, ''), p.name) AS product_name,
            p.category,
            f.p10_demand,
            f.p50_demand,
            f.p90_demand,
            f.model_version,
            f.generated_at
        FROM demand_forecasts f
        LEFT JOIN stores st ON st.store_id = f.store_id
        LEFT JOIN products p ON p.sku_id = f.sku_id
        WHERE {where_clause}
        ORDER BY f.forecast_date ASC, f.store_id ASC, f.sku_id ASC;
    """
    df = _query_df(db, sql, tuple(params))
    if not df.empty:
        df["forecast_date"] = pd.to_datetime(df["forecast_date"])
    return df


# ---------------------------------------------------------------------------
# Strictly Isolated Ground-Truth Loader (Evaluation & Backtesting ONLY)
# ---------------------------------------------------------------------------


def load_ground_truth_demand_for_evaluation(db: DatabaseConnection) -> pd.DataFrame:
    """Load ground-truth demand/waste/lost-sales for evaluation and backtesting ONLY.

    Never call this from forecasting models, Gemini agents, or operational dashboard views.
    """
    return _query_df(db, "SELECT * FROM ground_truth_demand ORDER BY date, store_id, sku_id;")


# ---------------------------------------------------------------------------
# Phase 4: Monte Carlo Risk Assessment & Scenario Comparison Persistence
# ---------------------------------------------------------------------------


_MC_RISK_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "store_id",
    "store_name",
    "sku_id",
    "product_name",
    "category",
    "horizon_days",
    "reorder_cycle_days",
    "reorder_bias",
    "scheduled_receipt_units",
    "replenishment_deliveries",
    "stockout_probability",
    "spoilage_probability",
    "expected_unmet_demand",
    "expected_waste_units",
    "expected_spoilage_cost",
    "expected_lost_revenue",
    "total_risk_exposure",
    "expected_closing_inventory",
    "excess_inventory_units",
    "inventory_to_demand_ratio",
    "avg_stockout_days",
    "expiring_1d_units",
    "expiring_3d_units",
    "expiring_7d_units",
    "risk_category",
    "simulation_count",
    "model_version",
    "simulated_at",
)

_MC_COMPARISON_COLUMNS: tuple[str, ...] = (
    "run_id",
    "store_id",
    "store_name",
    "sku_id",
    "product_name",
    "category",
    "horizon_days",
    "reorder_cycle_days",
    "reorder_bias",
    "scheduled_receipt_units",
    "replenishment_deliveries",
    "no_repl_stockout_prob",
    "policy_stockout_prob",
    "stockout_prob_reduction",
    "no_repl_spoilage_prob",
    "policy_spoilage_prob",
    "spoilage_prob_delta",
    "no_repl_unmet_demand",
    "policy_unmet_demand",
    "unmet_demand_reduction",
    "no_repl_waste_units",
    "policy_waste_units",
    "waste_units_delta",
    "no_repl_spoilage_cost",
    "policy_spoilage_cost",
    "spoilage_cost_delta",
    "no_repl_lost_revenue",
    "policy_lost_revenue",
    "lost_revenue_saved",
    "no_repl_total_exposure",
    "policy_total_exposure",
    "net_exposure_reduction",
    "no_repl_risk_category",
    "policy_risk_category",
    "simulation_count",
    "model_version",
    "simulated_at",
)


def save_risk_assessments(
    db: DatabaseConnection,
    run_id: str,
    risk_df: pd.DataFrame,
) -> int:
    """Persist Monte Carlo risk assessment records to SQLite without deleting prior runs."""
    initialize_database(db)
    if risk_df.empty:
        return 0

    df = risk_df.copy()
    df["run_id"] = run_id
    defaults: dict[str, Any] = {
        "scenario": "no_replenishment",
        "reorder_cycle_days": 3,
        "reorder_bias": 1.0,
        "scheduled_receipt_units": 0.0,
        "replenishment_deliveries": 0,
    }
    for col, default_val in defaults.items():
        if col not in df.columns:
            df[col] = default_val

    with db.connect() as conn:
        conn.execute("DELETE FROM monte_carlo_risk_assessments WHERE run_id = ?;", (run_id,))
        return _insert_dataframe(conn, "monte_carlo_risk_assessments", df, _MC_RISK_COLUMNS)


def save_scenario_comparisons(
    db: DatabaseConnection,
    run_id: str,
    comparison_df: pd.DataFrame,
) -> int:
    """Persist paired No-Replenishment vs Policy-Replenishment comparison rows to SQLite."""
    initialize_database(db)
    if comparison_df.empty:
        return 0

    df = comparison_df.copy()
    df["run_id"] = run_id

    with db.connect() as conn:
        conn.execute("DELETE FROM monte_carlo_scenario_comparisons WHERE run_id = ?;", (run_id,))
        return _insert_dataframe(conn, "monte_carlo_scenario_comparisons", df, _MC_COMPARISON_COLUMNS)


def load_latest_risk_assessments(
    db: DatabaseConnection,
    store_id: str | None = None,
    category: str | None = None,
    scenario: str | None = "policy_replenishment",
) -> pd.DataFrame:
    """Load the most recent Monte Carlo risk assessment run results.

    Parameters
    ----------
    db:
        DatabaseConnection to the Zero-Waste SQLite database.
    store_id:
        Optional filter to restrict to a single store.
    category:
        Optional filter to restrict to a product category.
    scenario:
        Scenario filter ('policy_replenishment', 'no_replenishment', or 'all'/None for all scenarios).
        Automatically falls back to 'no_replenishment' if the latest run only has legacy rows.
    """
    if not db.db_path.exists():
        return pd.DataFrame()

    latest_run_sql = """
        SELECT run_id FROM monte_carlo_risk_assessments
        ORDER BY simulated_at DESC, id DESC
        LIMIT 1;
    """
    run_df = _query_df(db, latest_run_sql)
    if run_df.empty:
        return pd.DataFrame()

    latest_run_id = str(run_df.iloc[0]["run_id"])

    def _fetch_for_scenario(target_scenario: str | None) -> pd.DataFrame:
        filters = ["run_id = ?"]
        params: list[Any] = [latest_run_id]
        if target_scenario and target_scenario != "all":
            filters.append("scenario = ?")
            params.append(target_scenario)
        if store_id:
            filters.append("store_id = ?")
            params.append(store_id)
        if category:
            filters.append("category = ?")
            params.append(category)
        where_clause = " AND ".join(filters)
        sql = f"""
            SELECT * FROM monte_carlo_risk_assessments
            WHERE {where_clause}
            ORDER BY total_risk_exposure DESC, store_id ASC, sku_id ASC;
        """
        return _query_df(db, sql, tuple(params))

    df = _fetch_for_scenario(scenario)
    if df.empty and scenario == "policy_replenishment":
        df = _fetch_for_scenario("no_replenishment")
    return df


def load_latest_scenario_comparisons(
    db: DatabaseConnection,
    store_id: str | None = None,
    category: str | None = None,
) -> pd.DataFrame:
    """Load the latest paired No-Replenishment vs Policy-Replenishment comparison records."""
    if not db.db_path.exists():
        return pd.DataFrame()

    latest_run_sql = """
        SELECT run_id FROM monte_carlo_scenario_comparisons
        ORDER BY simulated_at DESC, id DESC
        LIMIT 1;
    """
    run_df = _query_df(db, latest_run_sql)
    if run_df.empty:
        return pd.DataFrame()

    latest_run_id = str(run_df.iloc[0]["run_id"])
    filters = ["run_id = ?"]
    params: list[Any] = [latest_run_id]
    if store_id:
        filters.append("store_id = ?")
        params.append(store_id)
    if category:
        filters.append("category = ?")
        params.append(category)

    where_clause = " AND ".join(filters)
    sql = f"""
        SELECT * FROM monte_carlo_scenario_comparisons
        WHERE {where_clause}
        ORDER BY net_exposure_reduction DESC, store_id ASC, sku_id ASC;
    """
    return _query_df(db, sql, tuple(params))


def load_risk_run_metadata(
    db: DatabaseConnection,
    scenario: str = "policy_replenishment",
    store_id: str | None = None,
) -> dict | None:
    """Return metadata about the latest Monte Carlo risk run for the requested scenario."""
    if not db.db_path.exists():
        return None

    run_df = _query_df(
        db,
        "SELECT run_id FROM monte_carlo_risk_assessments ORDER BY simulated_at DESC, id DESC LIMIT 1;",
    )
    if run_df.empty:
        return None
    latest_run_id = str(run_df.iloc[0]["run_id"])

    def _query_meta(target_scenario: str) -> pd.DataFrame:
        extra_where = "AND store_id = ?" if store_id else ""
        params: tuple[Any, ...] = (
            (latest_run_id, target_scenario, store_id)
            if store_id
            else (latest_run_id, target_scenario)
        )
        sql = f"""
            SELECT
                run_id,
                scenario,
                COUNT(*) AS record_count,
                MIN(simulated_at) AS simulated_at,
                SUM(CASE WHEN risk_category = 'RED' THEN 1 ELSE 0 END) AS red_count,
                SUM(CASE WHEN risk_category = 'ORANGE' THEN 1 ELSE 0 END) AS orange_count,
                SUM(CASE WHEN risk_category = 'YELLOW' THEN 1 ELSE 0 END) AS yellow_count,
                SUM(CASE WHEN risk_category = 'GREEN' THEN 1 ELSE 0 END) AS green_count,
                simulation_count
            FROM monte_carlo_risk_assessments
            WHERE run_id = ? AND scenario = ? {extra_where}
            GROUP BY run_id, scenario, simulation_count;
        """
        return _query_df(db, sql, params)

    df = _query_meta(scenario)
    if df.empty and scenario == "policy_replenishment":
        df = _query_meta("no_replenishment")
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def load_all_active_inventory_lots(
    db: DatabaseConnection,
    store_id: str | None = None,
) -> pd.DataFrame:
    """Load active observed inventory lots with positive remaining quantity (SQL store-scoped).

    Returns columns: batch_id, store_id, sku_id, received_date, expiry_date,
    initial_qty, observed_remaining_qty, unit_cost, current_price, status.

    Strictly observed data — never reads from ground_truth tables.
    """
    store_filter = "AND l.store_id = ?" if store_id else ""
    params: tuple[Any, ...] = (store_id,) if store_id else ()
    sql = f"""
        SELECT
            l.batch_id,
            l.store_id,
            l.sku_id,
            l.received_date,
            l.expiry_date,
            l.initial_qty,
            l.observed_remaining_qty,
            l.unit_cost,
            l.current_price,
            l.status
        FROM inventory_lots_observed l
        WHERE l.observed_remaining_qty > 0
          AND l.status NOT IN ('expired', 'depleted')
          {store_filter}
        ORDER BY l.store_id ASC, l.sku_id ASC, l.expiry_date ASC;
    """
    df = _query_df(db, sql, params)
    if not df.empty:
        df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
        df["received_date"] = pd.to_datetime(df["received_date"]).dt.date
    return df


# ---------------------------------------------------------------------------
# Phase 5: Human-Supervised Agent Recommendation Persistence
# ---------------------------------------------------------------------------

_AGENT_REC_COLUMNS: tuple[str, ...] = (
    "recommendation_id",
    "run_id",
    "agent_role",
    "store_id",
    "sku_id",
    "batch_id",
    "action_type",
    "summary",
    "rationale",
    "parameters_json",
    "expected_waste_reduction_units",
    "expected_recovery_value",
    "confidence",
    "approval_status",
    "approved_by",
    "reviewed_at",
    "review_notes",
    "generation_source",
    "validation_flags_json",
    "created_at",
)


def save_agent_recommendations(
    db: DatabaseConnection,
    run_id: str,
    recommendations: Sequence[Any],
) -> int:
    """Persist human-supervised agent recommendations (strictly initialized as PENDING)."""
    import hashlib
    import json

    initialize_database(db)
    recs = list(recommendations)
    if not recs:
        return 0

    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(recs):
        status_val = getattr(rec.approval_status, "value", str(rec.approval_status))
        if status_val != "PENDING":
            raise ValueError(
                f"All newly persisted recommendations must start as PENDING (got {status_val!r})."
            )
        role_val = getattr(rec.agent_role, "value", str(rec.agent_role))
        rec_id = getattr(rec, "recommendation_id", "") or (
            f"REC-{role_val[:3].upper()}-"
            + hashlib.sha256(f"{run_id}:{idx}:{rec.store_id}:{rec.sku_id}:{rec.batch_id}".encode("utf-8")).hexdigest()[:10]
        )
        rows.append(
            {
                "recommendation_id": rec_id,
                "run_id": run_id,
                "agent_role": role_val,
                "store_id": str(rec.store_id),
                "sku_id": str(rec.sku_id),
                "batch_id": str(rec.batch_id),
                "action_type": str(rec.action_type),
                "summary": str(rec.summary),
                "rationale": str(rec.rationale),
                "parameters_json": json.dumps(dict(rec.parameters), sort_keys=True),
                "expected_waste_reduction_units": float(rec.expected_waste_reduction_units),
                "expected_recovery_value": float(rec.expected_recovery_value),
                "confidence": float(rec.confidence),
                "approval_status": "PENDING",
                "approved_by": "",
                "reviewed_at": "",
                "review_notes": "",
                "generation_source": str(getattr(rec, "generation_source", "deterministic_fallback")),
                "validation_flags_json": json.dumps(list(getattr(rec, "validation_flags", ()))),
                "created_at": rec.created_at.isoformat()
                if hasattr(rec.created_at, "isoformat")
                else str(rec.created_at),
            }
        )

    df = pd.DataFrame(rows)
    with db.connect() as conn:
        conn.execute("DELETE FROM agent_recommendations WHERE run_id = ?;", (run_id,))
        return _insert_dataframe(conn, "agent_recommendations", df, _AGENT_REC_COLUMNS)


def load_latest_agent_recommendations(
    db: DatabaseConnection,
    store_id: str | None = None,
    agent_role: str | None = None,
    approval_status: str | None = None,
) -> pd.DataFrame:
    """Load recommendations from the latest advisory run joined with store & product names."""
    if not db.db_path.exists():
        return pd.DataFrame()

    run_df = _query_df(
        db,
        "SELECT run_id FROM agent_recommendations ORDER BY created_at DESC, id DESC LIMIT 1;",
    )
    if run_df.empty:
        return pd.DataFrame()

    latest_run_id = str(run_df.iloc[0]["run_id"])
    filters = ["r.run_id = ?"]
    params: list[Any] = [latest_run_id]
    if store_id:
        filters.append("r.store_id = ?")
        params.append(store_id)
    if agent_role:
        filters.append("r.agent_role = ?")
        params.append(agent_role)
    if approval_status:
        filters.append("UPPER(TRIM(r.approval_status)) = ?")
        params.append(str(approval_status).strip().upper())

    where_clause = " AND ".join(filters)
    sql = f"""
        SELECT
            r.recommendation_id,
            r.run_id,
            r.agent_role,
            r.store_id,
            COALESCE(st.store_name, r.store_id) AS store_name,
            r.sku_id,
            COALESCE(p.name, r.sku_id) AS product_name,
            COALESCE(p.category, '') AS category,
            r.batch_id,
            r.action_type,
            r.summary,
            r.rationale,
            r.parameters_json,
            r.expected_waste_reduction_units,
            r.expected_recovery_value,
            r.confidence,
            UPPER(TRIM(r.approval_status)) AS approval_status,
            r.approved_by,
            r.reviewed_at,
            r.review_notes,
            r.generation_source,
            r.validation_flags_json,
            r.created_at
        FROM agent_recommendations r
        LEFT JOIN stores st ON st.store_id = r.store_id
        LEFT JOIN products p ON p.sku_id = r.sku_id
        WHERE {where_clause}
        ORDER BY r.expected_recovery_value DESC, r.agent_role ASC, r.id ASC;
    """
    return _query_df(db, sql, tuple(params))


def load_agent_run_summary(
    db: DatabaseConnection,
    store_id: str | None = None,
) -> dict[str, Any] | None:
    """Return summary counts and expected recovery totals for the latest agent advisory run."""
    if not db.db_path.exists():
        return None

    run_df = _query_df(
        db,
        "SELECT run_id FROM agent_recommendations ORDER BY created_at DESC, id DESC LIMIT 1;",
    )
    if run_df.empty:
        return None
    latest_run_id = str(run_df.iloc[0]["run_id"])

    store_where = "AND store_id = ?" if store_id else ""
    params: tuple[Any, ...] = (latest_run_id, store_id) if store_id else (latest_run_id,)
    sql = f"""
        SELECT
            run_id,
            COUNT(*) AS total_count,
            SUM(CASE WHEN approval_status = 'PENDING' THEN 1 ELSE 0 END) AS pending_count,
            SUM(CASE WHEN approval_status = 'APPROVED' THEN 1 ELSE 0 END) AS approved_count,
            SUM(CASE WHEN approval_status = 'REJECTED' THEN 1 ELSE 0 END) AS rejected_count,
            SUM(CASE WHEN generation_source = 'gemini_verified' THEN 1 ELSE 0 END) AS gemini_verified_count,
            SUM(CASE WHEN generation_source != 'gemini_verified' THEN 1 ELSE 0 END) AS fallback_count,
            COALESCE(SUM(expected_waste_reduction_units), 0.0) AS total_waste_reduction_units,
            COALESCE(SUM(expected_recovery_value), 0.0) AS total_recovery_value,
            MIN(created_at) AS created_at
        FROM agent_recommendations
        WHERE run_id = ? {store_where}
        GROUP BY run_id;
    """
    df = _query_df(db, sql, params)
    return df.iloc[0].to_dict() if not df.empty else None


def update_recommendation_approval(
    db: DatabaseConnection,
    recommendation_id: str,
    approval_status: str,
    approved_by: str = "Store Manager",
    review_notes: str = "",
    store_id: str | None = None,
) -> bool:
    """Record a human approval/rejection decision WITHOUT executing operational transactions.

    Operational inventory, purchase receipts, promotions, and batches remain strictly
    unmodified; this updates governance status on `agent_recommendations` only.
    When `store_id` is provided, SQL-level scoping prevents cross-store modification.
    """
    from datetime import datetime, timezone

    normalized_status = str(approval_status).strip().upper()
    if normalized_status not in {"PENDING", "APPROVED", "REJECTED"}:
        raise ValueError(f"Invalid approval_status: {approval_status!r}")

    initialize_database(db)
    reviewed_ts = (
        datetime.now(timezone.utc).isoformat() if normalized_status != "PENDING" else ""
    )
    reviewer = str(approved_by).strip() if normalized_status != "PENDING" else ""
    notes = str(review_notes).strip()

    with db.connect() as conn:
        if store_id:
            cur = conn.execute(
                """
                UPDATE agent_recommendations
                SET approval_status = ?,
                    approved_by = ?,
                    reviewed_at = ?,
                    review_notes = ?
                WHERE recommendation_id = ? AND store_id = ?;
                """,
                (normalized_status, reviewer, reviewed_ts, notes, recommendation_id, store_id),
            )
        else:
            cur = conn.execute(
                """
                UPDATE agent_recommendations
                SET approval_status = ?,
                    approved_by = ?,
                    reviewed_at = ?,
                    review_notes = ?
                WHERE recommendation_id = ?;
                """,
                (normalized_status, reviewer, reviewed_ts, notes, recommendation_id),
            )
        return bool(cur.rowcount and cur.rowcount > 0)


# ---------------------------------------------------------------------------
# Role-Based Authentication & User Account Queries
# ---------------------------------------------------------------------------


def get_active_user_by_username(
    db: DatabaseConnection,
    username: str,
) -> dict[str, Any] | None:
    """Fetch an approved, active user account joined with Mysuru store metadata (excludes password_hash)."""
    cleaned = str(username or "").strip().lower()
    if not cleaned:
        return None
    sql = """
        SELECT
            u.user_id,
            u.username,
            u.email,
            u.display_name,
            u.role,
            u.assigned_store_id,
            st.store_name AS assigned_store_name,
            u.account_status,
            u.is_active,
            u.created_at,
            u.approved_at,
            u.approved_by
        FROM app_users u
        LEFT JOIN stores st ON st.store_id = u.assigned_store_id
        WHERE lower(u.username) = ? AND u.is_active = 1 AND u.account_status = 'APPROVED'
        LIMIT 1;
    """
    df = _query_df(db, sql, (cleaned,))
    if df.empty:
        return None
    record = df.iloc[0].to_dict()
    if record.get("role") == "store_user" and not record.get("assigned_store_id"):
        return None
    return record


def authenticate_user_with_status(
    db: DatabaseConnection,
    username: str,
    password: str,
) -> tuple[dict[str, Any] | None, str]:
    """Verify credentials against PBKDF2 hash and report approval state without leaking status to wrong passwords."""
    cleaned = str(username or "").strip().lower()
    if not cleaned or not password:
        return None, "invalid_credentials"
    ensure_database_initialized(db)
    with db.connect(read_only=True) as conn:
        row = conn.execute(
            """
            SELECT
                u.user_id,
                u.username,
                u.email,
                u.password_hash,
                u.display_name,
                u.role,
                u.assigned_store_id,
                st.store_name AS assigned_store_name,
                u.account_status,
                u.is_active
            FROM app_users u
            LEFT JOIN stores st ON st.store_id = u.assigned_store_id
            WHERE lower(u.username) = ?
            LIMIT 1;
            """,
            (cleaned,),
        ).fetchone()
    if row is None:
        return None, "invalid_credentials"
    if not verify_password(password, str(row["password_hash"])):
        return None, "invalid_credentials"

    acct_status = str(row["account_status"] or "APPROVED").upper()
    if acct_status == "PENDING":
        return None, "pending"
    if acct_status == "REJECTED" or int(row["is_active"] or 0) != 1:
        return None, "rejected"
    if str(row["role"]) == "store_user" and not row["assigned_store_id"]:
        return None, "rejected"

    return (
        {
            "user_id": int(row["user_id"]),
            "username": str(row["username"]),
            "email": str(row["email"] or ""),
            "display_name": str(row["display_name"]),
            "role": str(row["role"]),
            "assigned_store_id": str(row["assigned_store_id"]) if row["assigned_store_id"] else None,
            "assigned_store_name": str(row["assigned_store_name"]) if row["assigned_store_name"] else None,
            "account_status": acct_status,
        },
        "ok",
    )


def authenticate_user(
    db: DatabaseConnection,
    username: str,
    password: str,
) -> dict[str, Any] | None:
    """Verify credentials against PBKDF2-HMAC-SHA256 hash and return safe profile only when APPROVED."""
    profile, status_code = authenticate_user_with_status(db, username=username, password=password)
    return profile if status_code == "ok" else None


def list_app_users_df(
    db: DatabaseConnection,
    account_status: str | None = None,
) -> pd.DataFrame:
    """Return user directory metadata without exposing password hashes."""
    where_sql = ""
    params: tuple[Any, ...] = ()
    if account_status:
        where_sql = "WHERE u.account_status = ?"
        params = (str(account_status).strip().upper(),)

    sql = f"""
        SELECT
            u.user_id,
            u.username,
            u.email,
            u.display_name,
            u.role,
            u.assigned_store_id,
            COALESCE(st.store_name, '') AS assigned_store_name,
            u.account_status,
            u.is_active,
            u.created_at,
            u.approved_at,
            u.approved_by
        FROM app_users u
        LEFT JOIN stores st ON st.store_id = u.assigned_store_id
        {where_sql}
        ORDER BY
            CASE u.account_status WHEN 'PENDING' THEN 0 WHEN 'APPROVED' THEN 1 ELSE 2 END,
            CASE WHEN u.role = 'admin' THEN 0 ELSE 1 END,
            u.created_at DESC,
            u.username ASC;
    """
    return _query_df(db, sql, params)


def count_pending_user_registrations(db: DatabaseConnection) -> int:
    """Return count of store user accounts currently awaiting administrator approval."""
    df = _query_df(
        db,
        "SELECT COUNT(*) AS cnt FROM app_users WHERE account_status = 'PENDING';",
    )
    return int(df.iloc[0]["cnt"]) if not df.empty else 0


def register_store_user(
    db: DatabaseConnection,
    full_name: str,
    email: str,
    username: str,
    password: str,
    confirm_password: str,
    assigned_store_id: str,
) -> dict[str, Any]:
    """Register a new Store User account in PENDING status (never allows admin self-registration)."""
    import re
    from datetime import datetime, timezone
    from data.products import MYSURU_STORES

    clean_name = str(full_name or "").strip()
    clean_email = str(email or "").strip().lower()
    clean_username = str(username or "").strip().lower()
    clean_store = str(assigned_store_id or "").strip()

    if len(clean_name) < 2:
        raise ValueError("Please enter your full name (at least 2 characters).")
    if not clean_email or not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", clean_email):
        raise ValueError("Please enter a valid email address.")
    if not re.match(r"^[a-z0-9_.-]{3,32}$", clean_username):
        raise ValueError(
            "Username must be 3–32 characters using lowercase letters, numbers, dots, hyphens, or underscores."
        )
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if password != confirm_password:
        raise ValueError("Password and Confirm Password do not match.")
    if not clean_store:
        raise ValueError("Please select your assigned Mysuru store.")

    ensure_database_initialized(db)
    pwd_hash = hash_password(password)
    now_iso = datetime.now(timezone.utc).isoformat()

    try:
        with db.connect() as conn:
            store_rows = {
                str(r[0]) for r in conn.execute("SELECT store_id FROM stores;").fetchall()
            }
            valid_stores = store_rows if store_rows else {s.store_id for s in MYSURU_STORES}
            if clean_store not in valid_stores:
                raise ValueError(f"Invalid store selection: {clean_store!r}.")

            dup_user = conn.execute(
                "SELECT 1 FROM app_users WHERE lower(username) = ? LIMIT 1;",
                (clean_username,),
            ).fetchone()
            if dup_user is not None:
                raise ValueError(f"Username '{clean_username}' is already registered.")

            dup_email = conn.execute(
                "SELECT 1 FROM app_users WHERE lower(email) = ? AND length(trim(email)) > 0 LIMIT 1;",
                (clean_email,),
            ).fetchone()
            if dup_email is not None:
                raise ValueError(f"An account with email '{clean_email}' already exists.")

            cur = conn.execute(
                """
                INSERT INTO app_users (
                    username, email, password_hash, display_name, role, assigned_store_id,
                    account_status, is_active, created_at, approved_at, approved_by
                ) VALUES (?, ?, ?, ?, 'store_user', ?, 'PENDING', 0, ?, '', '');
                """,
                (clean_username, clean_email, pwd_hash, clean_name, clean_store, now_iso),
            )
            new_id = int(cur.lastrowid or 0)
    except sqlite3.IntegrityError as exc:
        err_lower = str(exc).lower()
        if "username" in err_lower:
            raise ValueError(f"Username '{clean_username}' is already registered.") from None
        if "email" in err_lower or "idx_app_users_unique_email" in err_lower:
            raise ValueError(f"An account with email '{clean_email}' already exists.") from None
        raise ValueError(
            "Unable to complete registration because that username or email is already in use."
        ) from None

    return {
        "user_id": new_id,
        "username": clean_username,
        "email": clean_email,
        "display_name": clean_name,
        "role": "store_user",
        "assigned_store_id": clean_store,
        "account_status": "PENDING",
        "is_active": 0,
        "created_at": now_iso,
    }


def review_user_registration(
    db: DatabaseConnection,
    user_id: int,
    decision: str,
    reviewed_by: str,
) -> bool:
    """Approve or reject a user account registration (requires an active admin reviewer)."""
    from datetime import datetime, timezone

    norm_decision = str(decision or "").strip().upper()
    if norm_decision not in {"APPROVED", "REJECTED"}:
        raise ValueError("decision must be 'APPROVED' or 'REJECTED'.")

    reviewer_clean = str(reviewed_by or "").strip().lower()
    if not reviewer_clean:
        raise PermissionError("Administrator username is required to review accounts.")

    initialize_database(db)
    now_iso = datetime.now(timezone.utc).isoformat()
    new_active = 1 if norm_decision == "APPROVED" else 0

    with db.connect() as conn:
        admin_check = conn.execute(
            """
            SELECT 1 FROM app_users
            WHERE lower(username) = ? AND role = 'admin' AND is_active = 1 AND account_status = 'APPROVED'
            LIMIT 1;
            """,
            (reviewer_clean,),
        ).fetchone()
        if admin_check is None:
            raise PermissionError("Only an active Administrator can approve or reject user accounts.")

        cur = conn.execute(
            """
            UPDATE app_users
            SET account_status = ?,
                is_active = ?,
                approved_at = ?,
                approved_by = ?
            WHERE user_id = ? AND role = 'store_user';
            """,
            (norm_decision, new_active, now_iso, reviewer_clean, int(user_id)),
        )
        return bool(cur.rowcount and cur.rowcount > 0)


def upsert_app_user(
    db: DatabaseConnection,
    username: str,
    password: str,
    display_name: str,
    role: str,
    assigned_store_id: str | None = None,
    is_active: bool = True,
    email: str = "",
    account_status: str | None = None,
) -> None:
    """Create or update an application user account with a fresh PBKDF2 password hash."""
    from datetime import datetime, timezone

    cleaned_user = str(username or "").strip().lower()
    clean_email = str(email or "").strip().lower()
    norm_role = str(role or "").strip().lower()
    if not cleaned_user:
        raise ValueError("username must not be empty.")
    if norm_role not in {"admin", "store_user"}:
        raise ValueError("role must be 'admin' or 'store_user'.")
    store_val = str(assigned_store_id).strip() if assigned_store_id else None
    if norm_role == "admin" and store_val is not None:
        raise ValueError("admin users must have assigned_store_id=None.")
    if norm_role == "store_user" and not store_val:
        raise ValueError("store_user accounts require a non-empty assigned_store_id.")

    resolved_status = (
        str(account_status).strip().upper()
        if account_status
        else ("APPROVED" if is_active else "REJECTED")
    )
    if resolved_status not in {"PENDING", "APPROVED", "REJECTED"}:
        raise ValueError("account_status must be 'PENDING', 'APPROVED', or 'REJECTED'.")
    effective_active = 1 if (is_active and resolved_status == "APPROVED") else 0

    initialize_database(db)
    pwd_hash = hash_password(password)
    now_iso = datetime.now(timezone.utc).isoformat()
    approved_ts = now_iso if resolved_status == "APPROVED" else ""
    approved_who = "admin_provision" if resolved_status == "APPROVED" else ""

    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO app_users (
                username, email, password_hash, display_name, role, assigned_store_id,
                account_status, is_active, created_at, approved_at, approved_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(username) DO UPDATE SET
                email = CASE WHEN excluded.email != '' THEN excluded.email ELSE app_users.email END,
                password_hash = excluded.password_hash,
                display_name = excluded.display_name,
                role = excluded.role,
                assigned_store_id = excluded.assigned_store_id,
                account_status = excluded.account_status,
                is_active = excluded.is_active,
                approved_at = CASE WHEN excluded.approved_at != '' THEN excluded.approved_at ELSE app_users.approved_at END,
                approved_by = CASE WHEN excluded.approved_by != '' THEN excluded.approved_by ELSE app_users.approved_by END;
            """,
            (
                cleaned_user,
                clean_email,
                pwd_hash,
                display_name.strip(),
                norm_role,
                store_val,
                resolved_status,
                effective_active,
                now_iso,
                approved_ts,
                approved_who,
            ),
        )

