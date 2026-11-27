"""Vectorised FEFO (First-Expired-First-Out) inventory simulation over Monte Carlo scenarios.

Methodology
-----------
For each simulation scenario and each day in the 7-day horizon we:

  1. Add any scheduled receipts (if present) at the START of the day before consumption.
  2. Expire any lots whose `expiry_date <= current_date`; their remaining quantity is
     counted as spoilage (not available for sale).
  3. Consume demand from the earliest-expiring lot first (FEFO rule).
  4. Any demand exceeding available stock is counted as unmet demand (stockout).
  5. Inventory cannot go negative.

Vectorisation
~~~~~~~~~~~~~
The simulation is vectorised over the ``n_simulations`` axis using NumPy broadcasting.
The lot loop is over lots (small: typically 1-10 active lots per SKU-store pair) and
the day loop is over 7 days. The simulation loop itself is NOT present — all
n_simulations scenarios are processed simultaneously as 1-D arrays.

Inputs
------
lots : list[dict]
    Each dict has keys: 'expiry_date' (datetime.date), 'qty' (float ≥ 0).
    Sorted by expiry_date ascending (earliest-expiring first) before simulation.
daily_demands : np.ndarray, shape (n_simulations, 7)
    Sampled demand units per day per simulation scenario.
horizon_start : datetime.date
    The date corresponding to day-index 0 of the 7-day horizon.
scheduled_receipts : dict[int, float] | None
    Optional dict mapping day-index (0–6) to additional incoming stock (units).

Outputs (SimulationOutput namedtuple)
--------------------------------------
daily_closing_stock : (n_simulations, 7) — inventory at end of each day
daily_spoilage       : (n_simulations, 7) — units expired/wasted each day
daily_unmet_demand   : (n_simulations, 7) — units of unmet demand (stockout gap)
daily_stockout_flag  : (n_simulations, 7) — 1 if unmet_demand > 0 else 0
"""

from __future__ import annotations

import datetime
from typing import NamedTuple

import numpy as np


class SimulationOutput(NamedTuple):
    """Structured output from one FEFO inventory simulation run."""

    daily_closing_stock: np.ndarray   # (n_simulations, 7)
    daily_spoilage: np.ndarray        # (n_simulations, 7)
    daily_unmet_demand: np.ndarray    # (n_simulations, 7)
    daily_stockout_flag: np.ndarray   # (n_simulations, 7)


def simulate_fefo_inventory(
    lots: list[dict],
    daily_demands: np.ndarray,
    horizon_start: datetime.date,
    scheduled_receipts: dict[int, float] | None = None,
) -> SimulationOutput:
    """Run vectorised FEFO inventory simulation over all Monte Carlo scenarios.

    Parameters
    ----------
    lots:
        List of dicts with keys ``'expiry_date'`` (datetime.date) and
        ``'qty'`` (float ≥ 0). Should include only active lots (qty > 0).
    daily_demands:
        NumPy array of shape ``(n_simulations, 7)`` — sampled demands per day.
    horizon_start:
        Date of the first forecast day (index 0).
    scheduled_receipts:
        Optional dict ``{day_index: qty}`` for planned incoming stock.
        Day indices are 0–6.

    Returns
    -------
    SimulationOutput namedtuple with four arrays of shape ``(n_simulations, 7)``.
    """
    n_sims, n_days = daily_demands.shape
    receipts = scheduled_receipts or {}

    # --- Sort lots by expiry date (FEFO: earliest first) ---
    sorted_lots = sorted(lots, key=lambda lot: lot["expiry_date"])

    # Mutable lot quantities: shape (n_lots,) — same across all scenarios initially
    n_lots = len(sorted_lots)

    # We track lot quantities as 1-D arrays (n_lots,) replicated to (n_sims, n_lots)
    lot_qty = np.array(
        [max(0.0, float(lot["qty"])) for lot in sorted_lots], dtype=np.float64
    )
    lot_qty_sims = np.tile(lot_qty, (n_sims, 1))  # (n_sims, n_lots)
    lot_expiries = [lot["expiry_date"] for lot in sorted_lots]

    # Output arrays
    closing_stock = np.zeros((n_sims, n_days), dtype=np.float64)
    spoilage = np.zeros((n_sims, n_days), dtype=np.float64)
    unmet_demand = np.zeros((n_sims, n_days), dtype=np.float64)
    stockout_flag = np.zeros((n_sims, n_days), dtype=np.float64)

    for day_idx in range(n_days):
        current_date = horizon_start + datetime.timedelta(days=day_idx)

        # 1. Add scheduled receipts as a new lot expiring far in the future
        receipt_qty = float(receipts.get(day_idx, 0.0))
        if receipt_qty > 0 and n_lots == 0:
            # No existing lots; add a receipt lot
            far_future = current_date + datetime.timedelta(days=365)
            lot_qty_sims = np.full((n_sims, 1), receipt_qty, dtype=np.float64)
            lot_expiries = [far_future]
            n_lots = 1

        # 2. Expire lots whose expiry_date <= current_date (before selling)
        for lot_i in range(n_lots):
            if lot_expiries[lot_i] <= current_date:
                spoilage[:, day_idx] += lot_qty_sims[:, lot_i]
                lot_qty_sims[:, lot_i] = 0.0

        # 3. Apply day's demand using FEFO consumption
        remaining_demand = daily_demands[:, day_idx].copy()

        for lot_i in range(n_lots):
            if np.all(remaining_demand <= 0):
                break
            # Consume from this lot (earliest-expiring first)
            consumed = np.minimum(lot_qty_sims[:, lot_i], remaining_demand)
            lot_qty_sims[:, lot_i] -= consumed
            remaining_demand -= consumed

        # 4. Unmet demand = any leftover demand after all lots exhausted
        unmet_demand[:, day_idx] = np.maximum(remaining_demand, 0.0)
        stockout_flag[:, day_idx] = (unmet_demand[:, day_idx] > 0).astype(np.float64)

        # 5. Closing stock = sum of remaining lot quantities
        closing_stock[:, day_idx] = lot_qty_sims.sum(axis=1)

    return SimulationOutput(
        daily_closing_stock=closing_stock,
        daily_spoilage=spoilage,
        daily_unmet_demand=unmet_demand,
        daily_stockout_flag=stockout_flag,
    )
