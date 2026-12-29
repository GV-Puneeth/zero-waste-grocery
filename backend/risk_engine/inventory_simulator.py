"""Vectorised FEFO inventory simulation over Monte Carlo scenarios.

Supports existing inventory and multiple scheduled receipts with
individual expiry dates. Uses First-Expired-First-Out consumption.
"""

from __future__ import annotations

import datetime
from typing import NamedTuple

import numpy as np


class SimulationOutput(NamedTuple):
    """Structured output from one FEFO inventory simulation run."""

    daily_closing_stock: np.ndarray
    daily_spoilage: np.ndarray
    daily_unmet_demand: np.ndarray
    daily_stockout_flag: np.ndarray


def _as_date(value):
    """Convert supported date values to datetime.date."""
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    return datetime.date.fromisoformat(str(value))


def _normalise_receipts(scheduled_receipts, horizon_start, n_days):
    """Normalize legacy and expiry-aware receipt formats."""

    normalized = []

    if not scheduled_receipts:
        return normalized

    for day_idx, entries in scheduled_receipts.items():
        day_idx = int(day_idx)

        if not 0 <= day_idx < n_days:
            raise ValueError(f"Receipt day index out of range: {day_idx}")

        if isinstance(entries, (int, float, np.number)):
            entries = [{"qty": float(entries)}]

        elif isinstance(entries, dict):
            entries = [entries]

        for entry in entries:
            qty = float(entry.get("qty", entry.get("received_qty", 0)))

            if qty < 0:
                raise ValueError("Receipt quantity cannot be negative.")

            if qty == 0:
                continue

            expiry = entry.get("expiry_date")

            # Backward compatibility for the previous quantity-only API.
            if expiry is None:
                expiry = horizon_start + datetime.timedelta(
                    days=day_idx + 365
                )
            else:
                expiry = _as_date(expiry)

            normalized.append({
                "arrival_day": day_idx,
                "qty": qty,
                "expiry_date": expiry,
            })

    return normalized


def simulate_fefo_inventory(
    lots: list[dict],
    daily_demands: np.ndarray,
    horizon_start: datetime.date,
    scheduled_receipts: dict | None = None,
) -> SimulationOutput:
    """Run vectorised FEFO simulation with expiry-aware scheduled receipts.

    Existing lot format:
        {"expiry_date": date, "qty": float}

    New scheduled receipt format:
        {
            0: [
                {"qty": 50, "expiry_date": date(2026, 12, 2)},
                {"qty": 20, "expiry_date": date(2026, 12, 5)}
            ],
            2: [
                {"qty": 40, "expiry_date": date(2026, 12, 8)}
            ]
        }

    The legacy format {day_index: quantity} is also supported.
    """

    daily_demands = np.asarray(daily_demands, dtype=np.float64)

    if daily_demands.ndim != 2:
        raise ValueError("daily_demands must be a 2D NumPy array.")

    if np.any(daily_demands < 0):
        raise ValueError("Demand cannot be negative.")

    n_sims, n_days = daily_demands.shape
    horizon_start = _as_date(horizon_start)

    # Prepare existing inventory lots.
    all_lots = []

    for lot in lots:
        qty = float(lot.get("qty", 0))

        if qty < 0:
            raise ValueError("Inventory lot quantity cannot be negative.")

        if qty > 0:
            all_lots.append({
                "arrival_day": -1,
                "qty": qty,
                "expiry_date": _as_date(lot["expiry_date"]),
            })

    # Add every scheduled receipt, even when existing lots are present.
    receipts = _normalise_receipts(
        scheduled_receipts,
        horizon_start,
        n_days,
    )

    all_lots.extend(receipts)

    # FEFO ordering.
    all_lots.sort(key=lambda lot: lot["expiry_date"])

    n_lots = len(all_lots)

    lot_qty = np.zeros((n_sims, n_lots), dtype=np.float64)

    lot_expiries = []
    lot_arrivals = []

    for idx, lot in enumerate(all_lots):
        lot_qty[:, idx] = (
            lot["qty"] if lot["arrival_day"] == -1 else 0.0
        )
        lot_expiries.append(lot["expiry_date"])
        lot_arrivals.append(lot["arrival_day"])

    # Result arrays.
    closing_stock = np.zeros((n_sims, n_days))
    spoilage = np.zeros((n_sims, n_days))
    unmet_demand = np.zeros((n_sims, n_days))
    stockout_flag = np.zeros((n_sims, n_days))

    for day_idx in range(n_days):

        current_date = horizon_start + datetime.timedelta(days=day_idx)

        # 1. Activate receipts arriving today.
        for lot_idx in range(n_lots):
            if lot_arrivals[lot_idx] == day_idx:
                lot_qty[:, lot_idx] = all_lots[lot_idx]["qty"]

        # 2. Expire lots before sales.
        for lot_idx in range(n_lots):
            if lot_expiries[lot_idx] <= current_date:
                spoilage[:, day_idx] += lot_qty[:, lot_idx]
                lot_qty[:, lot_idx] = 0.0

        # 3. Consume demand using FEFO.
        remaining_demand = daily_demands[:, day_idx].copy()

        for lot_idx in range(n_lots):

            if np.all(remaining_demand <= 0):
                break

            consumed = np.minimum(
                lot_qty[:, lot_idx],
                remaining_demand,
            )

            lot_qty[:, lot_idx] -= consumed
            remaining_demand -= consumed

        # 4. Record unmet demand.
        unmet_demand[:, day_idx] = np.maximum(
            remaining_demand,
            0.0,
        )

        stockout_flag[:, day_idx] = (
            unmet_demand[:, day_idx] > 0
        ).astype(float)

        # 5. Record closing stock.
        closing_stock[:, day_idx] = lot_qty.sum(axis=1)

    return SimulationOutput(
        daily_closing_stock=closing_stock,
        daily_spoilage=spoilage,
        daily_unmet_demand=unmet_demand,
        daily_stockout_flag=stockout_flag,
    )