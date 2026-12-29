"""Leak-free observed operational context builder for Phase 5 agents.

Loads strictly observed operational tables, LightGBM 7-day quantile forecasts,
and Phase 4 Monte Carlo risk & replenishment comparison outputs from SQLite.
Enforces `assert_no_ground_truth_columns` on every dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from data.products import get_products
from database.connection import DatabaseConnection
from database.db import (
    load_all_active_inventory_lots,
    load_latest_forecasts_df,
    load_latest_risk_assessments,
    load_latest_scenario_comparisons,
    load_observed_sales_detail_df,
    load_products_df,
    load_stores_df,
)
from forecasting.preprocessing import assert_no_ground_truth_columns


@dataclass
class NetworkAgentContext:
    """Complete observed-only operational context shared across the 5 specialized agents.

    Operational tables in SQLite are strictly read-only. Mutable dictionaries here
    only pass in-memory upstream agent signals (e.g. Demand posture, Freshness triage,
    and Transfer batch reservations) within a single advisory run.
    """

    run_id: str
    as_of_date: date
    scope_store_id: str | None
    stores_df: pd.DataFrame
    products_df: pd.DataFrame
    active_lots_df: pd.DataFrame
    recent_sales_df: pd.DataFrame
    forecasts_df: pd.DataFrame
    policy_risk_df: pd.DataFrame
    no_repl_risk_df: pd.DataFrame
    scenario_comparison_df: pd.DataFrame

    # Ephemeral inter-agent coordination state (never mutates operational inventory)
    demand_signals: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    freshness_triage: dict[str, dict[str, Any]] = field(default_factory=dict)
    outbound_transfer_by_batch: dict[str, float] = field(default_factory=dict)
    inbound_transfer_by_store_sku: dict[tuple[str, str], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Verify zero ground-truth columns exist in any context DataFrame."""
        for name, df in (
            ("stores_df", self.stores_df),
            ("products_df", self.products_df),
            ("active_lots_df", self.active_lots_df),
            ("recent_sales_df", self.recent_sales_df),
            ("forecasts_df", self.forecasts_df),
            ("policy_risk_df", self.policy_risk_df),
            ("no_repl_risk_df", self.no_repl_risk_df),
            ("scenario_comparison_df", self.scenario_comparison_df),
        ):
            if not df.empty:
                assert_no_ground_truth_columns(df, name)

    def store_name(self, store_id: str) -> str:
        match = self.stores_df.loc[self.stores_df["store_id"] == store_id, "store_name"]
        return str(match.iloc[0]) if not match.empty else store_id

    def product_row(self, sku_id: str) -> dict[str, Any]:
        match = self.products_df.loc[self.products_df["sku_id"] == sku_id]
        if match.empty:
            raise KeyError(f"Unknown SKU ID: {sku_id}")
        return match.iloc[0].to_dict()


def build_network_agent_context(
    db: DatabaseConnection,
    run_id: str,
    store_id: str | None = None,
) -> NetworkAgentContext:
    """Construct a validated, strictly observed `NetworkAgentContext` from SQLite.

    Note: Even when `store_id` is specified for single-store focus, full 6-store
    observed lots and risks are loaded into `active_lots_df` / `policy_risk_df` so
    `TransferAgent` can evaluate valid Mysuru inter-store donor/receiver pairs.
    """
    stores_df = load_stores_df(db)
    products_df = load_products_df(db).copy()

    # Attach static catalog promo_elasticity metadata (from ProductSpec, not ground truth)
    elasticity_map = {p.sku_id: float(p.promo_elasticity) for p in get_products()}
    if "promo_elasticity" not in products_df.columns:
        products_df["promo_elasticity"] = products_df["sku_id"].map(elasticity_map).fillna(1.15)

    active_lots_df = load_all_active_inventory_lots(db)
    recent_sales_df = load_observed_sales_detail_df(db, store_id=None, limit_days=28)
    forecasts_df = load_latest_forecasts_df(db)
    policy_risk_df = load_latest_risk_assessments(db, scenario="policy_replenishment")
    no_repl_risk_df = load_latest_risk_assessments(db, scenario="no_replenishment")
    scenario_comparison_df = load_latest_scenario_comparisons(db)

    if not forecasts_df.empty:
        min_fc_date = pd.to_datetime(forecasts_df["forecast_date"]).min().date()
        as_of_date = min_fc_date - timedelta(days=1)
    elif not recent_sales_df.empty:
        as_of_date = pd.to_datetime(recent_sales_df["date"]).max().date()
    else:
        as_of_date = date.today()

    return NetworkAgentContext(
        run_id=run_id,
        as_of_date=as_of_date,
        scope_store_id=store_id,
        stores_df=stores_df,
        products_df=products_df,
        active_lots_df=active_lots_df,
        recent_sales_df=recent_sales_df,
        forecasts_df=forecasts_df,
        policy_risk_df=policy_risk_df,
        no_repl_risk_df=no_repl_risk_df,
        scenario_comparison_df=scenario_comparison_df,
    )
