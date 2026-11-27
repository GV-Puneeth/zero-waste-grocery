"""SQLite persistence and observed-data query layer for Zero-Waste Grocery."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from config.settings import get_settings
from database.connection import DatabaseConnection
from database.schema import initialize_database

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

    table_inserts: tuple[tuple[str, pd.DataFrame, tuple[str, ...]], ...] = (
        (
            "stores",
            result.stores_df,
            ("store_id", "store_name", "neighborhood", "store_format", "demand_multiplier"),
        ),
        (
            "products",
            result.products_df,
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
    """Execute a read-only SQL query and return results as a DataFrame."""
    with db.connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def has_simulated_data(db: DatabaseConnection) -> bool:
    """Return True when simulated observed stores, products, and sales exist in SQLite."""
    if not db.db_path.exists():
        return False
    with db.connect() as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
        if not {"stores", "products", "observed_sales"}.issubset(tables):
            return False
        store_count = conn.execute("SELECT COUNT(*) FROM stores;").fetchone()[0]
        sales_count = conn.execute("SELECT COUNT(*) FROM observed_sales;").fetchone()[0]
    return bool(store_count > 0 and sales_count > 0)


# ---------------------------------------------------------------------------
# Strictly Observed Data Loaders (Safe for Dashboard, Forecasting & Agents)
# ---------------------------------------------------------------------------


def load_stores_df(db: DatabaseConnection) -> pd.DataFrame:
    """Load the six Mysuru grocery stores from observed store metadata."""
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


def load_store_inventory_summary_df(db: DatabaseConnection) -> pd.DataFrame:
    """Load latest observed total inventory and value grouped by Mysuru store."""
    sql = """
        SELECT
            st.store_id,
            st.store_name,
            st.neighborhood,
            COALESCE(SUM(b.quantity_on_hand), 0) AS total_units,
            COALESCE(SUM(b.quantity_on_hand * b.unit_cost), 0.0) AS inventory_cost_value,
            COUNT(b.batch_id) AS active_lots
        FROM stores st
        LEFT JOIN inventory_batches b ON b.store_id = st.store_id
        GROUP BY st.store_id, st.store_name, st.neighborhood
        ORDER BY total_units DESC;
    """
    return _query_df(db, sql)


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
    """Load aggregated observed operational KPIs and DataFrames for the Streamlit dashboard."""
    stores_df = load_stores_df(db)
    products_df = load_products_df(db)
    daily_sales_df = load_observed_daily_sales_df(db, store_id=store_id)
    store_inv_df = load_store_inventory_summary_df(db)
    category_inv_df = load_category_inventory_summary_df(db, store_id=store_id)
    expiring_df = load_nearing_expiry_batches_df(db, lookahead_days=lookahead_days, store_id=store_id)

    total_inventory_units = float(
        store_inv_df.loc[store_inv_df["store_id"] == store_id, "total_units"].sum()
        if store_id
        else store_inv_df["total_units"].sum()
    )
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
    with db.connect() as conn:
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
    with db.connect() as conn:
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
# Phase 4: Monte Carlo Risk Assessment Persistence
# ---------------------------------------------------------------------------


_MC_RISK_COLUMNS: tuple[str, ...] = (
    "run_id",
    "store_id",
    "store_name",
    "sku_id",
    "product_name",
    "category",
    "horizon_days",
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


def save_risk_assessments(
    db: DatabaseConnection,
    run_id: str,
    risk_df: pd.DataFrame,
) -> int:
    """Persist Monte Carlo risk assessment records to SQLite.

    Parameters
    ----------
    db:
        DatabaseConnection to the Zero-Waste SQLite database.
    run_id:
        Unique run identifier (e.g. 'mc_20261127T130000Z').
    risk_df:
        DataFrame with one row per (store_id, sku_id) pair.
        Must contain all columns defined in _MC_RISK_COLUMNS.

    Returns
    -------
    Number of rows inserted.
    """
    initialize_database(db)
    if risk_df.empty:
        return 0

    df = risk_df.copy()
    df["run_id"] = run_id

    with db.connect() as conn:
        return _insert_dataframe(conn, "monte_carlo_risk_assessments", df, _MC_RISK_COLUMNS)


def load_latest_risk_assessments(
    db: DatabaseConnection,
    store_id: str | None = None,
    category: str | None = None,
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

    Returns
    -------
    DataFrame of risk assessment records (empty if none exist).
    """
    # Identify the latest run_id by most recent simulated_at
    latest_run_sql = """
        SELECT run_id FROM monte_carlo_risk_assessments
        ORDER BY simulated_at DESC
        LIMIT 1;
    """
    run_df = _query_df(db, latest_run_sql)
    if run_df.empty:
        return pd.DataFrame()

    latest_run_id = run_df.iloc[0]["run_id"]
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
        SELECT * FROM monte_carlo_risk_assessments
        WHERE {where_clause}
        ORDER BY total_risk_exposure DESC, store_id ASC, sku_id ASC;
    """
    return _query_df(db, sql, tuple(params))


def load_risk_run_metadata(db: DatabaseConnection) -> dict | None:
    """Return metadata about the latest Monte Carlo risk run, or None if none exists."""
    sql = """
        SELECT
            run_id,
            COUNT(*) AS record_count,
            MIN(simulated_at) AS simulated_at,
            SUM(CASE WHEN risk_category = 'RED' THEN 1 ELSE 0 END) AS red_count,
            SUM(CASE WHEN risk_category = 'ORANGE' THEN 1 ELSE 0 END) AS orange_count,
            SUM(CASE WHEN risk_category = 'YELLOW' THEN 1 ELSE 0 END) AS yellow_count,
            SUM(CASE WHEN risk_category = 'GREEN' THEN 1 ELSE 0 END) AS green_count,
            simulation_count
        FROM monte_carlo_risk_assessments
        WHERE run_id = (
            SELECT run_id FROM monte_carlo_risk_assessments
            ORDER BY simulated_at DESC LIMIT 1
        )
        GROUP BY run_id, simulation_count;
    """
    df = _query_df(db, sql)
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def load_all_active_inventory_lots(db: DatabaseConnection) -> pd.DataFrame:
    """Load all active observed inventory lots with positive remaining quantity.

    Returns columns: batch_id, store_id, sku_id, received_date, expiry_date,
    initial_qty, observed_remaining_qty, unit_cost, current_price, status.

    Strictly observed data — never reads from ground_truth tables.
    """
    sql = """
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
        ORDER BY l.store_id ASC, l.sku_id ASC, l.expiry_date ASC;
    """
    df = _query_df(db, sql)
    if not df.empty:
        df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
        df["received_date"] = pd.to_datetime(df["received_date"]).dt.date
    return df

