"""Risk metrics computation from Monte Carlo simulation outputs.

All metrics are derived exclusively from observed inventory data and
LightGBM quantile forecasts. Ground-truth columns are never accessed here.
"""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

from risk_engine.inventory_simulator import SimulationOutput


def compute_risk_metrics(
    sim_output: SimulationOutput,
    unit_cost: float,
    selling_price: float,
    p50_total_7d: float,
    lots_df: pd.DataFrame,
    horizon_start: datetime.date,
) -> dict:
    """Compute all risk metrics from FEFO Monte Carlo simulation results.

    Parameters
    ----------
    sim_output:
        SimulationOutput namedtuple with arrays of shape (n_sims, 7).
    unit_cost:
        Purchase price per unit (INR) for spoilage cost computation.
    selling_price:
        Retail price per unit (INR) for lost revenue computation.
    p50_total_7d:
        Sum of P50 demand across 7 days (from LightGBM) — used as
        expected demand baseline for ratio calculations.
    lots_df:
        Observed inventory lot records for this store-SKU pair.
        Must have columns: 'expiry_date', 'qty'.  Used only for
        expiry horizon counts (1d, 3d, 7d); never from ground truth.
    horizon_start:
        First day of the 7-day horizon (datetime.date).

    Returns
    -------
    dict with all computed risk metrics.
    """
    n_sims = sim_output.daily_closing_stock.shape[0]

    # --- Stockout metrics ---
    # Sum unmet demand across 7 days per simulation
    total_unmet_per_sim = sim_output.daily_unmet_demand.sum(axis=1)  # (n_sims,)
    stockout_occurred = (sim_output.daily_stockout_flag.sum(axis=1) > 0)  # (n_sims,) bool
    stockout_probability = float(stockout_occurred.mean())
    expected_unmet_demand = float(total_unmet_per_sim.mean())
    avg_stockout_days = float(sim_output.daily_stockout_flag.sum(axis=1).mean())

    # --- Spoilage metrics ---
    total_spoilage_per_sim = sim_output.daily_spoilage.sum(axis=1)  # (n_sims,)
    spoilage_occurred = (total_spoilage_per_sim > 0)  # (n_sims,) bool
    spoilage_probability = float(spoilage_occurred.mean())
    expected_waste_units = float(total_spoilage_per_sim.mean())
    expected_spoilage_cost = expected_waste_units * unit_cost

    # --- Lost revenue ---
    expected_lost_revenue = expected_unmet_demand * selling_price

    # --- Total risk exposure ---
    total_risk_exposure = expected_spoilage_cost + expected_lost_revenue

    # --- Inventory position ---
    # Closing stock on day 7 (index 6)
    expected_closing_inventory = float(sim_output.daily_closing_stock[:, -1].mean())
    # Excess units = max(0, closing stock − expected demand over horizon)
    excess_inventory_units = max(0.0, expected_closing_inventory - p50_total_7d)
    # Inventory-to-demand ratio (avoid divide-by-zero)
    if p50_total_7d > 0:
        inventory_to_demand_ratio = expected_closing_inventory / p50_total_7d
    else:
        inventory_to_demand_ratio = 0.0

    # --- Expiry horizon counts (from observed lots only) ---
    expiring_1d = _count_expiring_units(lots_df, horizon_start, days=1)
    expiring_3d = _count_expiring_units(lots_df, horizon_start, days=3)
    expiring_7d = _count_expiring_units(lots_df, horizon_start, days=7)

    return {
        "stockout_probability": stockout_probability,
        "spoilage_probability": spoilage_probability,
        "expected_unmet_demand": expected_unmet_demand,
        "expected_waste_units": expected_waste_units,
        "expected_spoilage_cost": expected_spoilage_cost,
        "expected_lost_revenue": expected_lost_revenue,
        "total_risk_exposure": total_risk_exposure,
        "expected_closing_inventory": expected_closing_inventory,
        "excess_inventory_units": excess_inventory_units,
        "inventory_to_demand_ratio": inventory_to_demand_ratio,
        "avg_stockout_days": avg_stockout_days,
        "expiring_1d_units": expiring_1d,
        "expiring_3d_units": expiring_3d,
        "expiring_7d_units": expiring_7d,
    }


def _count_expiring_units(
    lots_df: pd.DataFrame,
    horizon_start: datetime.date,
    days: int,
) -> float:
    """Count observed lot units expiring within *days* from horizon_start."""
    if lots_df.empty or "expiry_date" not in lots_df.columns:
        return 0.0

    cutoff = horizon_start + datetime.timedelta(days=days)
    # expiry_date may be string or date; normalise
    expiry_dates = pd.to_datetime(lots_df["expiry_date"]).dt.date
    qty_col = "qty" if "qty" in lots_df.columns else "observed_remaining_qty"
    mask = expiry_dates <= cutoff
    return float(lots_df.loc[mask, qty_col].clip(lower=0).sum())
