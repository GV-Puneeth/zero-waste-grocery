"""SQLite DDL schema definitions, safe migrations, and initialization helper."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from database.connection import DatabaseConnection

_PBKDF2_ITERATIONS = 260_000
_SCHEMA_USER_VERSION = 6
_DB_INIT_LOCK = threading.RLock()
_INITIALIZED_DB_SIGNATURES: dict[Path, tuple[int, int, float, int, str]] = {}


def hash_password(password: str, salt_hex: str | None = None) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    if not password:
        raise ValueError("Password must not be empty.")
    salt_str = salt_hex if salt_hex is not None else secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_str),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt_str}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a PBKDF2-HMAC-SHA256 hash in constant time."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt_bytes = bytes.fromhex(parts[2])
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        iterations,
    ).hex()
    return hmac.compare_digest(candidate, parts[3])

SCHEMA_STATEMENTS: tuple[str, ...] = (
    # --- Observed Operational Tables ---
    """
    CREATE TABLE IF NOT EXISTS stores (
        store_id TEXT PRIMARY KEY,
        store_name TEXT NOT NULL,
        neighborhood TEXT NOT NULL,
        store_format TEXT NOT NULL,
        demand_multiplier REAL NOT NULL,
        reorder_bias REAL NOT NULL DEFAULT 1.0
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
        storage_temp_zone TEXT NOT NULL DEFAULT 'chilled',
        reorder_cycle_days INTEGER NOT NULL DEFAULT 3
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
        recommendation_id TEXT NOT NULL DEFAULT '',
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
        approval_status TEXT NOT NULL DEFAULT 'PENDING',
        approved_by TEXT NOT NULL DEFAULT '',
        reviewed_at TEXT NOT NULL DEFAULT '',
        review_notes TEXT NOT NULL DEFAULT '',
        generation_source TEXT NOT NULL DEFAULT 'deterministic_fallback',
        validation_flags_json TEXT NOT NULL DEFAULT '[]',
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
        scenario TEXT NOT NULL DEFAULT 'no_replenishment',
        store_id TEXT NOT NULL,
        store_name TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        product_name TEXT NOT NULL,
        category TEXT NOT NULL,
        horizon_days INTEGER NOT NULL,
        reorder_cycle_days INTEGER NOT NULL DEFAULT 3,
        reorder_bias REAL NOT NULL DEFAULT 1.0,
        scheduled_receipt_units REAL NOT NULL DEFAULT 0.0,
        replenishment_deliveries INTEGER NOT NULL DEFAULT 0,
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
    """
    CREATE TABLE IF NOT EXISTS monte_carlo_scenario_comparisons (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        store_id TEXT NOT NULL,
        store_name TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        product_name TEXT NOT NULL,
        category TEXT NOT NULL,
        horizon_days INTEGER NOT NULL,
        reorder_cycle_days INTEGER NOT NULL,
        reorder_bias REAL NOT NULL,
        scheduled_receipt_units REAL NOT NULL,
        replenishment_deliveries INTEGER NOT NULL,
        no_repl_stockout_prob REAL NOT NULL,
        policy_stockout_prob REAL NOT NULL,
        stockout_prob_reduction REAL NOT NULL,
        no_repl_spoilage_prob REAL NOT NULL,
        policy_spoilage_prob REAL NOT NULL,
        spoilage_prob_delta REAL NOT NULL,
        no_repl_unmet_demand REAL NOT NULL,
        policy_unmet_demand REAL NOT NULL,
        unmet_demand_reduction REAL NOT NULL,
        no_repl_waste_units REAL NOT NULL,
        policy_waste_units REAL NOT NULL,
        waste_units_delta REAL NOT NULL,
        no_repl_spoilage_cost REAL NOT NULL,
        policy_spoilage_cost REAL NOT NULL,
        spoilage_cost_delta REAL NOT NULL,
        no_repl_lost_revenue REAL NOT NULL,
        policy_lost_revenue REAL NOT NULL,
        lost_revenue_saved REAL NOT NULL,
        no_repl_total_exposure REAL NOT NULL,
        policy_total_exposure REAL NOT NULL,
        net_exposure_reduction REAL NOT NULL,
        no_repl_risk_category TEXT NOT NULL,
        policy_risk_category TEXT NOT NULL,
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
    # --- Role-Based Access Control Users Table ---
    """
    CREATE TABLE IF NOT EXISTS app_users (
        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        email TEXT NOT NULL DEFAULT '',
        password_hash TEXT NOT NULL,
        display_name TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('admin', 'store_user')),
        assigned_store_id TEXT,
        account_status TEXT NOT NULL DEFAULT 'APPROVED' CHECK (account_status IN ('PENDING', 'APPROVED', 'REJECTED')),
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        approved_at TEXT NOT NULL DEFAULT '',
        approved_by TEXT NOT NULL DEFAULT '',
        CHECK (
            (role = 'admin' AND assigned_store_id IS NULL)
            OR (role = 'store_user' AND assigned_store_id IS NOT NULL AND length(trim(assigned_store_id)) > 0)
        )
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
    "CREATE INDEX IF NOT EXISTS idx_mc_risk_scenario ON monte_carlo_risk_assessments (run_id, scenario);",
    "CREATE INDEX IF NOT EXISTS idx_mc_comp_run_id ON monte_carlo_scenario_comparisons (run_id);",
    "CREATE INDEX IF NOT EXISTS idx_mc_comp_store_sku ON monte_carlo_scenario_comparisons (store_id, sku_id);",
    "CREATE INDEX IF NOT EXISTS idx_agent_recs_run_id ON agent_recommendations (run_id);",
    "CREATE INDEX IF NOT EXISTS idx_agent_recs_rec_id ON agent_recommendations (recommendation_id);",
    "CREATE INDEX IF NOT EXISTS idx_agent_recs_status ON agent_recommendations (approval_status, store_id);",
    "CREATE INDEX IF NOT EXISTS idx_app_users_role_store ON app_users (role, assigned_store_id);",
    "CREATE INDEX IF NOT EXISTS idx_app_users_status ON app_users (account_status, created_at);",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_app_users_unique_email ON app_users (lower(email)) WHERE length(trim(email)) > 0;",
)

_PRODUCT_EXTRA_COLUMNS: dict[str, str] = {
    "unit": "TEXT NOT NULL DEFAULT 'unit'",
    "purchase_price": "REAL NOT NULL DEFAULT 0.0",
    "selling_price": "REAL NOT NULL DEFAULT 0.0",
    "storage_requirements": "TEXT NOT NULL DEFAULT ''",
    "reorder_cycle_days": "INTEGER NOT NULL DEFAULT 3",
}

_STORE_EXTRA_COLUMNS: dict[str, str] = {
    "reorder_bias": "REAL NOT NULL DEFAULT 1.0",
}

_DEMAND_FORECAST_EXTRA_COLUMNS: dict[str, str] = {
    "store_name": "TEXT NOT NULL DEFAULT ''",
    "product_name": "TEXT NOT NULL DEFAULT ''",
    "p10_demand": "REAL NOT NULL DEFAULT 0.0",
    "p50_demand": "REAL NOT NULL DEFAULT 0.0",
    "p90_demand": "REAL NOT NULL DEFAULT 0.0",
    "model_version": "TEXT NOT NULL DEFAULT ''",
}

_MC_RISK_EXTRA_COLUMNS: dict[str, str] = {
    "scenario": "TEXT NOT NULL DEFAULT 'no_replenishment'",
    "reorder_cycle_days": "INTEGER NOT NULL DEFAULT 3",
    "reorder_bias": "REAL NOT NULL DEFAULT 1.0",
    "scheduled_receipt_units": "REAL NOT NULL DEFAULT 0.0",
    "replenishment_deliveries": "INTEGER NOT NULL DEFAULT 0",
}

_AGENT_RECOMMENDATION_EXTRA_COLUMNS: dict[str, str] = {
    "recommendation_id": "TEXT NOT NULL DEFAULT ''",
    "approval_status": "TEXT NOT NULL DEFAULT 'PENDING'",
    "approved_by": "TEXT NOT NULL DEFAULT ''",
    "reviewed_at": "TEXT NOT NULL DEFAULT ''",
    "review_notes": "TEXT NOT NULL DEFAULT ''",
    "generation_source": "TEXT NOT NULL DEFAULT 'deterministic_fallback'",
    "validation_flags_json": "TEXT NOT NULL DEFAULT '[]'",
}

_APP_USERS_EXTRA_COLUMNS: dict[str, str] = {
    "email": "TEXT NOT NULL DEFAULT ''",
    "account_status": "TEXT NOT NULL DEFAULT 'APPROVED'",
    "approved_at": "TEXT NOT NULL DEFAULT ''",
    "approved_by": "TEXT NOT NULL DEFAULT ''",
}


def _ensure_columns(conn: sqlite3.Connection, table_name: str, extra_cols: dict[str, str]) -> None:
    """Idempotently add columns to an existing SQLite table."""
    existing_cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table_name});").fetchall()}
    for col_name, col_def in extra_cols.items():
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};")


def _backfill_catalog_metadata(conn: sqlite3.Connection) -> None:
    """Backfill store reorder_bias and product reorder_cycle_days in-place without deleting rows.

    Only updates known Mysuru catalog IDs that still hold migration-default values
    (reorder_bias == 1.0 across non-1.0 stores, or reorder_cycle_days == 3 where no
    catalog product uses 3), preserving any custom overrides in tests or future edits.
    """
    from data.products import MYSURU_STORES, PRODUCT_CATALOG

    non_default_stores = conn.execute(
        "SELECT COUNT(*) FROM stores WHERE store_id IN ('STR-01','STR-02','STR-03','STR-04','STR-05') "
        "AND ABS(reorder_bias - 1.0) > 1e-9;"
    ).fetchone()[0]
    if non_default_stores == 0:
        conn.executemany(
            "UPDATE stores SET reorder_bias = ? WHERE store_id = ?;",
            [(store.reorder_bias, store.store_id) for store in MYSURU_STORES],
        )

    conn.executemany(
        "UPDATE products SET reorder_cycle_days = ? WHERE sku_id = ? AND reorder_cycle_days = 3;",
        [(product.reorder_cycle_days, product.sku_id) for product in PRODUCT_CATALOG],
    )


def _seed_default_app_users(conn: sqlite3.Connection) -> None:
    """Idempotently provision user accounts according to runtime environment policy.

    - In `APP_ENV=production`:
      * NEVER uses default bootstrap passwords or seeds demo accounts.
      * Requires an explicit `ZW_ADMIN_PASSWORD` (>= 12 chars, non-default) when
        bootstrapping a database that does not yet have an active Administrator.
    - In non-production (`development` / `test`):
      * Preserves convenient local demo and store manager accounts without overwriting existing rows.
    """
    from data.products import MYSURU_STORES

    app_env = os.getenv("APP_ENV", "development").strip().lower()
    is_production = app_env == "production"
    known_dev_defaults = {
        "ZW_Admin#2026",
        "ZW_DemoCentral#2026",
        *(f"ZW_Store0{i}#2026" for i in range(1, 10)),
    }

    existing_rows = conn.execute(
        "SELECT lower(username), role, is_active, account_status FROM app_users;"
    ).fetchall()
    existing_usernames = {str(r[0]) for r in existing_rows}
    has_active_admin = any(
        str(r[1]) == "admin" and int(r[2] or 0) == 1 and str(r[3] or "").upper() == "APPROVED"
        for r in existing_rows
    )

    default_specs: list[tuple[str, str, str, str, str, str | None]] = []

    if is_production:
        explicit_admin_pwd = (os.getenv("ZW_ADMIN_PASSWORD") or "").strip()
        admin_username = (os.getenv("ZW_ADMIN_USERNAME") or "admin").strip().lower()
        if not has_active_admin and admin_username not in existing_usernames:
            if len(explicit_admin_pwd) < 12 or explicit_admin_pwd in known_dev_defaults:
                raise RuntimeError(
                    "APP_ENV=production requires an explicit, non-default ZW_ADMIN_PASSWORD "
                    "(at least 12 characters) to bootstrap the Administrator account."
                )
            default_specs.append(
                (
                    admin_username,
                    f"{admin_username}@zerowastegrocery.local",
                    explicit_admin_pwd,
                    "Mysuru Network Admin",
                    "admin",
                    None,
                )
            )
        # Optional explicit per-store provisioning in production (never uses default passwords or demo users)
        for store in MYSURU_STORES:
            slug = store.store_name.lower().replace(" ", "_")
            env_key = f"ZW_PASSWORD_{store.store_id.replace('-', '_')}"
            explicit_store_pwd = (os.getenv(env_key) or "").strip()
            if explicit_store_pwd:
                if len(explicit_store_pwd) < 12 or explicit_store_pwd in known_dev_defaults:
                    raise RuntimeError(
                        f"APP_ENV=production requires {env_key} to be at least 12 characters and non-default."
                    )
                default_specs.append(
                    (
                        slug,
                        f"{slug}@zerowastegrocery.local",
                        explicit_store_pwd,
                        f"{store.store_name} Manager",
                        "store_user",
                        store.store_id,
                    )
                )
    else:
        admin_username = (os.getenv("DEMO_ADMIN_USERNAME") or "admin").strip().lower()
        admin_pwd = (
            os.getenv("DEMO_ADMIN_PASSWORD")
            or os.getenv("ZW_ADMIN_PASSWORD")
            or "ZW_Admin#2026"
        )
        demo_user_username = (os.getenv("DEMO_USER_USERNAME") or "demo_mysuru_central").strip().lower()
        demo_user_pwd = (
            os.getenv("DEMO_USER_PASSWORD")
            or os.getenv("ZW_DEMO_USER_PASSWORD")
            or "ZW_DemoCentral#2026"
        )
        demo_store_id = (os.getenv("DEMO_USER_STORE_ID") or "STR-01").strip() or "STR-01"

        default_specs.extend(
            [
                (
                    admin_username,
                    f"{admin_username}@zerowastegrocery.local",
                    admin_pwd,
                    "Mysuru Network Admin",
                    "admin",
                    None,
                ),
                (
                    demo_user_username,
                    f"{demo_user_username}@zerowastegrocery.local",
                    demo_user_pwd,
                    "Demo Manager (Mysuru Central)",
                    "store_user",
                    demo_store_id,
                ),
            ]
        )
        if admin_username != "admin":
            default_specs.insert(
                0,
                (
                    "admin",
                    "admin@zerowastegrocery.local",
                    os.getenv("ZW_ADMIN_PASSWORD") or "ZW_Admin#2026",
                    "Mysuru Network Admin",
                    "admin",
                    None,
                ),
            )

        for store in MYSURU_STORES:
            slug = store.store_name.lower().replace(" ", "_")
            env_key = f"ZW_PASSWORD_{store.store_id.replace('-', '_')}"
            store_num = store.store_id.split("-")[-1]
            pwd = (
                os.getenv(env_key)
                or os.getenv("ZW_STORE_USER_PASSWORD")
                or f"ZW_Store{store_num}#2026"
            )
            default_specs.append(
                (
                    slug,
                    f"{slug}@zerowastegrocery.local",
                    pwd,
                    f"{store.store_name} Manager",
                    "store_user",
                    store.store_id,
                )
            )

    now_iso = datetime.now(timezone.utc).isoformat()
    to_insert: list[tuple[str, str, str, str, str, str | None, str, int, str, str, str]] = []
    for username, email, raw_pwd, display_name, role, assigned_store_id in default_specs:
        if username.lower() not in existing_usernames:
            existing_usernames.add(username.lower())
            to_insert.append(
                (
                    username.lower(),
                    email.lower(),
                    hash_password(raw_pwd),
                    display_name,
                    role,
                    assigned_store_id,
                    "APPROVED",
                    1,
                    now_iso,
                    now_iso,
                    "system_seed",
                )
            )

    if to_insert:
        conn.executemany(
            """
            INSERT OR IGNORE INTO app_users (
                username, email, password_hash, display_name, role, assigned_store_id,
                account_status, is_active, created_at, approved_at, approved_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            to_insert,
        )

    # Backfill approval metadata cleanly on pre-existing seeded accounts without altering user decisions
    conn.execute(
        """
        UPDATE app_users
        SET approved_at = created_at,
            approved_by = 'system_seed'
        WHERE account_status = 'APPROVED' AND is_active = 1 AND approved_at = '';
        """
    )


def _compute_db_file_signature(db_path: Path) -> tuple[int, int, float, int, str] | None:
    """Build a file-identity tuple `(st_dev, st_ino, birthtime, user_version, app_env)`.

    Reads the 4-byte SQLite header `user_version` at byte offset 60 without opening a SQLite
    connection or lock, reliably detecting file deletion, atomic replacement, or in-place
    overwrites on both macOS and Linux filesystems.
    """
    if not db_path.exists():
        return None
    try:
        st = db_path.stat()
        if st.st_size < 64:
            return None
        with db_path.open("rb") as fh:
            header = fh.read(64)
        if len(header) < 64 or header[:16] != b"SQLite format 3\x00":
            return None
        user_version = int.from_bytes(header[60:64], byteorder="big", signed=False)
    except OSError:
        return None
    if user_version != _SCHEMA_USER_VERSION:
        return None
    birth = float(getattr(st, "st_birthtime", 0.0))
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    return (int(st.st_dev), int(st.st_ino), birth, user_version, app_env)


def reset_database_init_cache(db_path: Path | None = None) -> None:
    """Clear cached initialization state (for a specific DB path or all paths)."""
    with _DB_INIT_LOCK:
        if db_path is None:
            _INITIALIZED_DB_SIGNATURES.clear()
        else:
            _INITIALIZED_DB_SIGNATURES.pop(Path(db_path).resolve(), None)


def ensure_database_initialized(db: DatabaseConnection) -> bool:
    """Initialize schema & migrations at most once per DB file identity (re-runs if file is replaced).

    Returns True when DDL/migration statements executed, or False when skipped via fast cache.
    """
    resolved = db.db_path.resolve()
    with _DB_INIT_LOCK:
        sig = _compute_db_file_signature(resolved)
        if sig is not None and _INITIALIZED_DB_SIGNATURES.get(resolved) == sig:
            return False
        initialize_database(db, force=True)
        return True


def initialize_database(db: DatabaseConnection, *, force: bool = False) -> None:
    """Create core SQLite tables, indexes, and idempotent schema updates without data loss."""
    resolved = db.db_path.resolve()
    with _DB_INIT_LOCK:
        if not force:
            sig = _compute_db_file_signature(resolved)
            if sig is not None and _INITIALIZED_DB_SIGNATURES.get(resolved) == sig:
                return

        with db.connect() as conn:
            for statement in SCHEMA_STATEMENTS:
                conn.execute(statement)
            _ensure_columns(conn, "stores", _STORE_EXTRA_COLUMNS)
            _ensure_columns(conn, "products", _PRODUCT_EXTRA_COLUMNS)
            _ensure_columns(conn, "demand_forecasts", _DEMAND_FORECAST_EXTRA_COLUMNS)
            _ensure_columns(conn, "monte_carlo_risk_assessments", _MC_RISK_EXTRA_COLUMNS)
            _ensure_columns(conn, "agent_recommendations", _AGENT_RECOMMENDATION_EXTRA_COLUMNS)
            _ensure_columns(conn, "app_users", _APP_USERS_EXTRA_COLUMNS)
            _backfill_catalog_metadata(conn)
            _seed_default_app_users(conn)
            for index_sql in INDEX_STATEMENTS:
                conn.execute(index_sql)
            conn.execute(f"PRAGMA user_version = {_SCHEMA_USER_VERSION};")

        post_sig = _compute_db_file_signature(resolved)
        if post_sig is not None:
            _INITIALIZED_DB_SIGNATURES[resolved] = post_sig
