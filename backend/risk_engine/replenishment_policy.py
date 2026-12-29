"""Policy-based hypothetical replenishment planner for 7-day Monte Carlo risk evaluation.

Why this exists
---------------
Evaluating a 7-day perishable horizon under a pure "No-Replenishment" assumption
causes short-shelf-life staples (e.g. Milk with 2-day shelf life and daily reorder
cycle, Bread/Bun/Spinach with 2-3 day shelf life) to exhibit near-100% stockout
probabilities simply because no future deliveries are modelled.

This module builds a strictly observed, forecast-driven hypothetical replenishment
schedule (`PolicyReplenishmentPlan`) using ONLY:
  1. Active observed inventory lots (quantities and expiry dates).
  2. LightGBM 7-day forecasted `p50_demand` trajectory.
  3. Product metadata: `shelf_life_days` and `reorder_cycle_days`.
  4. Store metadata: `reorder_bias`.

Ground-truth demand, spoilage, or lot outcome tables are NEVER accessed.

Policy mechanics
----------------
Across days `t = 0 .. H-1` of the forecast horizon:
  1. Projected active lots with `expiry_date <= current_date` expire before opening.
  2. `coverage_days` is computed from `reorder_cycle_days` and `shelf_life_days`:
       - Short-lived items (`shelf_life_days <= 2`): `1.40` days coverage.
       - Longer-lived items: `min(reorder_cycle_days + 0.85, shelf_life_days * 0.88)`.
  3. Expected forward demand over `coverage_days` is integrated along the LightGBM
     `p50_demand` curve and scaled by `store.reorder_bias` to obtain `target_stock`,
     with `reorder_trigger` set to `max(0.65 * d_t, 0.58 * forward_demand)`.
  4. If `t` is a scheduled reorder-cycle day (`days_since_last_receipt % cycle == 0`
     and `projected_opening < target_stock`) OR `projected_opening <= reorder_trigger`,
     an order of `round(target_stock - projected_opening)` arrives on day `t` with
     `expiry_date = current_date + timedelta(days=shelf_life_days)`.
  5. Projected inventory consumes `p50_demand[t]` in FEFO order to step to day `t + 1`.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ReplenishmentPolicyConfig:
    """Parameters governing the baseline hypothetical store replenishment policy."""

    ultra_short_shelf_life_days: int = 2
    ultra_short_coverage_days: float = 1.40
    cycle_safety_buffer_days: float = 0.85
    max_shelf_life_coverage_fraction: float = 0.88
    trigger_coverage_fraction: float = 0.58
    min_trigger_days: float = 0.65


@dataclass(frozen=True)
class PolicyReplenishmentPlan:
    """Scheduled hypothetical receipts and summary metadata for one store-SKU pair."""

    scenario: str
    scheduled_receipts: dict[int, list[dict[str, Any]]]
    total_ordered_units: float
    delivery_count: int
    reorder_cycle_days: int
    reorder_bias: float


def _as_date(value: Any) -> datetime.date:
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    if isinstance(value, pd.Timestamp):
        return value.date()
    return datetime.date.fromisoformat(str(value))


def _forward_forecast_demand(p50_series: np.ndarray, start_idx: int, coverage_days: float) -> float:
    """Integrate expected P50 demand over `coverage_days` starting at `start_idx`."""
    n_days = len(p50_series)
    if n_days == 0 or coverage_days <= 0.0:
        return 0.0

    remaining_days = float(coverage_days)
    idx = int(start_idx)
    total = 0.0

    while remaining_days > 1e-9:
        step = min(1.0, remaining_days)
        daily_val = float(p50_series[min(idx, n_days - 1)])
        total += step * max(0.0, daily_val)
        remaining_days -= step
        idx += 1

    return total


def compute_policy_coverage_days(
    shelf_life_days: int,
    reorder_cycle_days: int,
    config: ReplenishmentPolicyConfig | None = None,
) -> float:
    """Compute target coverage days respecting both reorder cycle and perishability."""
    cfg = config or ReplenishmentPolicyConfig()
    shelf_life = max(1, int(shelf_life_days))
    cycle = max(1, int(reorder_cycle_days))

    if shelf_life <= cfg.ultra_short_shelf_life_days:
        return min(cfg.ultra_short_coverage_days, float(shelf_life))

    return min(
        float(cycle) + cfg.cycle_safety_buffer_days,
        float(shelf_life) * cfg.max_shelf_life_coverage_fraction,
    )


def build_no_replenishment_plan(
    reorder_cycle_days: int = 3,
    reorder_bias: float = 1.0,
) -> PolicyReplenishmentPlan:
    """Return an empty replenishment plan representing the No-Replenishment scenario."""
    return PolicyReplenishmentPlan(
        scenario="no_replenishment",
        scheduled_receipts={},
        total_ordered_units=0.0,
        delivery_count=0,
        reorder_cycle_days=max(1, int(reorder_cycle_days)),
        reorder_bias=float(reorder_bias),
    )


def build_policy_replenishment_plan(
    p50_forecasts: np.ndarray | list[float] | pd.Series,
    lots: list[dict[str, Any]],
    horizon_start: datetime.date,
    shelf_life_days: int,
    reorder_cycle_days: int,
    reorder_bias: float = 1.0,
    last_received_date: datetime.date | None = None,
    config: ReplenishmentPolicyConfig | None = None,
) -> PolicyReplenishmentPlan:
    """Generate an expiry-aware hypothetical replenishment schedule over the forecast horizon.

    Uses strictly observed starting inventory lots, LightGBM P50 forecasts,
    product `shelf_life_days` & `reorder_cycle_days`, and store `reorder_bias`.
    """
    cfg = config or ReplenishmentPolicyConfig()
    p50_arr = np.maximum(np.asarray(p50_forecasts, dtype=np.float64), 0.0)
    n_days = len(p50_arr)
    start_date = _as_date(horizon_start)

    shelf_life = max(1, int(shelf_life_days))
    cycle_days = max(1, int(reorder_cycle_days))
    bias = max(0.1, float(reorder_bias))

    if n_days == 0 or float(p50_arr.sum()) <= 1e-9:
        return PolicyReplenishmentPlan(
            scenario="policy_replenishment",
            scheduled_receipts={},
            total_ordered_units=0.0,
            delivery_count=0,
            reorder_cycle_days=cycle_days,
            reorder_bias=bias,
        )

    coverage_days = compute_policy_coverage_days(shelf_life, cycle_days, cfg)

    # Copy active observed lots for deterministic P50 trajectory projection
    projected_lots: list[dict[str, Any]] = [
        {"expiry_date": _as_date(lot["expiry_date"]), "qty": float(lot["qty"])}
        for lot in lots
        if float(lot.get("qty", 0.0)) > 0.0
    ]
    projected_lots.sort(key=lambda item: item["expiry_date"])

    ref_received = _as_date(last_received_date) if last_received_date is not None else None

    scheduled_receipts: dict[int, list[dict[str, Any]]] = {}
    total_ordered = 0.0
    delivery_count = 0

    for day_idx in range(n_days):
        current_date = start_date + datetime.timedelta(days=day_idx)

        # 1. Morning expiry check on projected lots
        projected_lots = [
            lot for lot in projected_lots if lot["expiry_date"] > current_date and lot["qty"] > 1e-9
        ]
        projected_opening = float(sum(lot["qty"] for lot in projected_lots))

        # 2. Compute forward P50 demand and reorder thresholds
        today_p50 = float(p50_arr[day_idx])
        forward_demand = _forward_forecast_demand(p50_arr, day_idx, coverage_days)
        target_stock = float(round(forward_demand * bias))
        reorder_trigger = float(
            round(max(today_p50 * cfg.min_trigger_days, forward_demand * cfg.trigger_coverage_fraction))
        )

        if ref_received is not None and current_date >= ref_received:
            is_cycle_day = ((current_date - ref_received).days % cycle_days) == 0
        else:
            is_cycle_day = (day_idx % cycle_days) == 0

        # 3. Trigger replenishment order if due on cycle or projected stock hits reorder trigger
        if (is_cycle_day and projected_opening < target_stock) or (projected_opening <= reorder_trigger):
            order_qty = float(max(0, int(math.ceil(target_stock - projected_opening))))
            if order_qty > 0.0:
                lot_expiry = current_date + datetime.timedelta(days=shelf_life)
                receipt_entry = {"qty": order_qty, "expiry_date": lot_expiry}
                scheduled_receipts.setdefault(day_idx, []).append(receipt_entry)
                projected_lots.append({"expiry_date": lot_expiry, "qty": order_qty})
                projected_lots.sort(key=lambda item: item["expiry_date"])
                total_ordered += order_qty
                delivery_count += 1
                ref_received = current_date

        # 4. Consume today's P50 forecast in FEFO order to project tomorrow's opening stock
        rem_demand = today_p50
        for lot in projected_lots:
            if rem_demand <= 1e-9:
                break
            used = min(lot["qty"], rem_demand)
            lot["qty"] -= used
            rem_demand -= used
        projected_lots = [lot for lot in projected_lots if lot["qty"] > 1e-9]

    return PolicyReplenishmentPlan(
        scenario="policy_replenishment",
        scheduled_receipts=scheduled_receipts,
        total_ordered_units=round(total_ordered, 4),
        delivery_count=delivery_count,
        reorder_cycle_days=cycle_days,
        reorder_bias=bias,
    )
