"""Intelligent store-level Alerts & Notifications engine built strictly on observed data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from database.connection import DatabaseConnection
from database.db import (
    load_all_active_inventory_lots,
    load_latest_forecasts_df,
    load_latest_risk_assessments,
    load_nearing_expiry_batches_df,
    load_observed_sales_detail_df,
    load_products_df,
    load_stores_df,
)

# Canonical Alert Categories
ALERT_LOW_INVENTORY = "low_inventory"
ALERT_EXCESS_INVENTORY = "excess_inventory"
ALERT_NEAR_EXPIRY = "near_expiry"
ALERT_INCREASING_DEMAND = "increasing_demand"

ALERT_CATEGORY_LABELS: dict[str, str] = {
    ALERT_LOW_INVENTORY: "Low Inventory",
    ALERT_EXCESS_INVENTORY: "Excess Inventory",
    ALERT_NEAR_EXPIRY: "Near-Expiry Products",
    ALERT_INCREASING_DEMAND: "Increasing Product Demand",
}

ALERT_CATEGORY_ICONS: dict[str, str] = {
    ALERT_LOW_INVENTORY: "🚨",
    ALERT_EXCESS_INVENTORY: "📦",
    ALERT_NEAR_EXPIRY: "⏰",
    ALERT_INCREASING_DEMAND: "📈",
}

SEVERITY_CRITICAL = "CRITICAL"
SEVERITY_WARNING = "WARNING"
SEVERITY_WATCH = "WATCH"

_SEVERITY_RANK: dict[str, int] = {
    SEVERITY_CRITICAL: 0,
    SEVERITY_WARNING: 1,
    SEVERITY_WATCH: 2,
}

_FORBIDDEN_GT_COLUMNS: frozenset[str] = frozenset(
    {
        "true_demand",
        "true_units_sold",
        "true_lost_demand",
        "true_spoilage_units",
        "true_opening_stock",
        "true_received_qty",
        "true_closing_stock",
        "true_waste_cost",
        "true_lost_revenue",
        "true_sold_qty",
        "true_spoiled_qty",
        "true_remaining_qty",
    }
)


def _assert_observed_only(*dfs: pd.DataFrame) -> None:
    """Guard against accidental ground-truth column leakage in alert inputs."""
    for df in dfs:
        if df is not None and not df.empty:
            leaked = set(df.columns) & _FORBIDDEN_GT_COLUMNS
            if leaked:
                raise ValueError(f"Ground-truth columns forbidden in alerts engine: {sorted(leaked)}")


@dataclass(frozen=True)
class StoreAlert:
    """Plain-language, deduplicated operational alert for store managers and admins."""

    alert_id: str
    category: str
    category_label: str
    icon: str
    severity: str  # CRITICAL | WARNING | WATCH
    store_id: str
    store_name: str
    sku_id: str
    product_name: str
    product_category: str
    headline: str
    message: str
    recommended_action: str
    metric_badge: str
    impact_score: float


def build_store_alerts(
    db: DatabaseConnection,
    store_id: str | None = None,
    lookahead_days: int = 3,
) -> list[StoreAlert]:
    """Generate deduplicated, plain-language alerts from SQL-scoped observed store data.

    Covers:
    1. Low inventory (`low_inventory`)
    2. Excess inventory (`excess_inventory`)
    3. Near-expiry products (`near_expiry`)
    4. Increasing product demand (`increasing_demand`)
    """
    stores_df = load_stores_df(db, store_id=store_id)
    products_df = load_products_df(db)
    if stores_df.empty or products_df.empty:
        return []

    lots_df = load_all_active_inventory_lots(db, store_id=store_id)
    expiring_df = load_nearing_expiry_batches_df(db, lookahead_days=lookahead_days, store_id=store_id)
    forecasts_df = load_latest_forecasts_df(db, store_id=store_id)
    recent_sales_df = load_observed_sales_detail_df(db, store_id=store_id, limit_days=14)
    risk_df = load_latest_risk_assessments(db, store_id=store_id, scenario="policy_replenishment")

    _assert_observed_only(stores_df, products_df, lots_df, expiring_df, forecasts_df, recent_sales_df, risk_df)

    store_names = {str(r["store_id"]): str(r["store_name"]) for _, r in stores_df.iterrows()}
    product_meta: dict[str, dict[str, Any]] = {
        str(r["sku_id"]): {
            "name": str(r["name"]),
            "category": str(r["category"]),
            "shelf_life_days": int(r["shelf_life_days"]),
            "reorder_cycle_days": int(r.get("reorder_cycle_days", 2) or 2),
            "unit_cost": float(r["unit_cost"]),
            "selling_price": float(r["selling_price"] or r["base_price"]),
        }
        for _, r in products_df.iterrows()
    }

    # Reference operational date from observed sales or forecasts
    if not recent_sales_df.empty:
        as_of_date = pd.to_datetime(recent_sales_df["date"]).max().date()
    elif not forecasts_df.empty:
        as_of_date = (pd.to_datetime(forecasts_df["forecast_date"]).min() - pd.Timedelta(days=1)).date()
    else:
        as_of_date = pd.Timestamp.today().date()

    # Active stock and FEFO lot list per (store_id, sku_id)
    stock_map: dict[tuple[str, str], float] = {}
    lots_by_pair: dict[tuple[str, str], list[tuple[int, float]]] = {}
    if not lots_df.empty:
        for _, r in lots_df.iterrows():
            pair_key = (str(r["store_id"]), str(r["sku_id"]))
            qty = float(r["observed_remaining_qty"])
            exp_dt = pd.to_datetime(r["expiry_date"]).date()
            dte = max(0, int((exp_dt - as_of_date).days))
            stock_map[pair_key] = stock_map.get(pair_key, 0.0) + qty
            lots_by_pair.setdefault(pair_key, []).append((dte, qty))

    # Forecast metrics per (store_id, sku_id): daily list, day1, next_2d, cycle_demand, expected_7d
    fc_map: dict[tuple[str, str], dict[str, Any]] = {}
    if not forecasts_df.empty:
        sorted_fc = forecasts_df.sort_values(["store_id", "sku_id", "forecast_date"])
        for (sid, skid), grp in sorted_fc.groupby(["store_id", "sku_id"]):
            p50_vals = [float(v) for v in grp["p50_demand"].astype(float).tolist()]
            cycle_days = max(1, min(7, int(product_meta.get(str(skid), {}).get("reorder_cycle_days", 2))))
            fc_map[(str(sid), str(skid))] = {
                "daily_p50": p50_vals,
                "day1": float(p50_vals[0]) if p50_vals else 0.0,
                "next_2d": float(sum(p50_vals[:2])),
                "cycle_demand": float(sum(p50_vals[:cycle_days])),
                "cycle_days": cycle_days,
                "expected_7d": float(sum(p50_vals)),
            }

    # Trailing 14-day observed sales velocity converted to 7-day equivalent per (store_id, sku_id)
    recent_7d_map: dict[tuple[str, str], float] = {}
    if not recent_sales_df.empty:
        n_days = max(1, int(pd.to_datetime(recent_sales_df["date"]).nunique()))
        grouped_sales = recent_sales_df.groupby(["store_id", "sku_id"], as_index=False)["observed_units_sold"].sum()
        for _, r in grouped_sales.iterrows():
            recent_7d_map[(str(r["store_id"]), str(r["sku_id"]))] = (float(r["observed_units_sold"]) / n_days) * 7.0

    # Monte Carlo risk lookup per (store_id, sku_id)
    risk_map: dict[tuple[str, str], dict[str, float]] = {}
    if not risk_df.empty:
        for _, r in risk_df.iterrows():
            risk_map[(str(r["store_id"]), str(r["sku_id"]))] = {
                "stockout_prob": float(r["stockout_probability"]),
                "spoilage_prob": float(r["spoilage_probability"]),
                "expected_waste_units": float(r["expected_waste_units"]),
                "excess_units": float(r["excess_inventory_units"]),
                "total_exposure": float(r["total_risk_exposure"]),
            }

    alerts: list[StoreAlert] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add_alert(item: StoreAlert) -> None:
        dedup_key = (item.category, item.store_id, item.sku_id)
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            alerts.append(item)

    # 1. NEAR-EXPIRY PRODUCTS (consolidated across batches per store + product to prevent duplicates)
    if not expiring_df.empty:
        exp_sorted = expiring_df.sort_values(["days_to_expiry", "quantity_on_hand"], ascending=[True, False])
        for (sid, skid), grp in exp_sorted.groupby(["store_id", "sku_id"], sort=False):
            sid_s, skid_s = str(sid), str(skid)
            if sid_s not in store_names or skid_s not in product_meta:
                continue
            pinfo = product_meta[skid_s]
            sname = store_names[sid_s]
            min_dte = int(grp["days_to_expiry"].min())
            total_qty = float(grp["quantity_on_hand"].sum())
            batch_cnt = int(len(grp))
            at_risk_val = float(grp["at_risk_cost_value"].sum())
            earliest_exp = str(grp.iloc[0]["expiry_date"])

            if min_dte <= 1:
                severity = SEVERITY_CRITICAL
                when_txt = "today" if min_dte <= 0 else "tomorrow"
                action_txt = "Apply a 30%–50% clearance discount today; donate any unsold packs by evening."
            elif min_dte <= 3:
                severity = SEVERITY_WARNING
                when_txt = f"in {min_dte} days"
                action_txt = "Move to the front of the shelf and offer a 15%–25% quick-sale discount."
            else:
                severity = SEVERITY_WATCH
                when_txt = f"in {min_dte} days"
                action_txt = "Place older packs at the front so shoppers pick them first."

            batch_phrase = f" across {batch_cnt} batches" if batch_cnt > 1 else ""
            msg = (
                f"{total_qty:.0f} units of {pinfo['name']} at {sname}{batch_phrase} expire {when_txt} "
                f"({earliest_exp}), putting ₹{at_risk_val:,.0f} of stock at risk."
            )
            badge = (
                f"{total_qty:.0f} units • Expires tomorrow"
                if min_dte == 1
                else (
                    f"{total_qty:.0f} units • Expires today"
                    if min_dte <= 0
                    else f"{total_qty:.0f} units • {min_dte}d left"
                )
            )
            _add_alert(
                StoreAlert(
                    alert_id=f"ALT-EXP-{sid_s}-{skid_s}",
                    category=ALERT_NEAR_EXPIRY,
                    category_label=ALERT_CATEGORY_LABELS[ALERT_NEAR_EXPIRY],
                    icon=ALERT_CATEGORY_ICONS[ALERT_NEAR_EXPIRY],
                    severity=severity,
                    store_id=sid_s,
                    store_name=sname,
                    sku_id=skid_s,
                    product_name=pinfo["name"],
                    product_category=pinfo["category"],
                    headline=f"{pinfo['name']} — {sname}",
                    message=msg,
                    recommended_action=action_txt,
                    metric_badge=badge,
                    impact_score=round(at_risk_val + (120.0 if min_dte <= 1 else 40.0), 2),
                )
            )

    # 2, 3, 4. LOW INVENTORY, EXCESS INVENTORY & INCREASING DEMAND per (store_id, sku_id)
    for sid_s, sname in store_names.items():
        for skid_s, pinfo in product_meta.items():
            key = (sid_s, skid_s)
            cur_stock = stock_map.get(key, 0.0)
            fc_info = fc_map.get(key)
            r_info = risk_map.get(key, {})
            recent_7d = recent_7d_map.get(key, 0.0)

            daily_p50: list[float] = fc_info["daily_p50"] if fc_info else [recent_7d / 7.0] * 7
            day1 = float(fc_info["day1"]) if fc_info else (recent_7d / 7.0)
            next_2d = float(fc_info["next_2d"]) if fc_info else (recent_7d * 2.0 / 7.0)
            cycle_demand = float(fc_info["cycle_demand"]) if fc_info else next_2d
            cycle_days = int(fc_info["cycle_days"]) if fc_info else int(pinfo["reorder_cycle_days"])
            exp_7d = float(fc_info["expected_7d"]) if fc_info else recent_7d

            stockout_prob = r_info.get("stockout_prob", 0.0)
            spoilage_prob = r_info.get("spoilage_prob", 0.0)
            expected_waste_u = r_info.get("expected_waste_units", 0.0)
            mc_excess = r_info.get("excess_units", 0.0)

            # FEFO projected unsold stock before batch expiry
            fefo_unsold = 0.0
            pair_lots = sorted(lots_by_pair.get(key, []), key=lambda item: item[0])
            if pair_lots and daily_p50:
                rem_daily = list(daily_p50)
                for dte, l_qty in pair_lots:
                    rem_lot = l_qty
                    for d_idx in range(min(len(rem_daily), max(0, dte))):
                        sold = min(rem_lot, rem_daily[d_idx])
                        rem_lot -= sold
                        rem_daily[d_idx] -= sold
                        if rem_lot <= 0.0:
                            break
                    if dte <= len(daily_p50):
                        fefo_unsold += max(0.0, rem_lot)

            shelf_life = int(pinfo["shelf_life_days"])
            carryover_surplus = (
                max(0.0, cur_stock - day1 * 1.15)
                if shelf_life <= 14 and cur_stock >= day1 * 1.35
                else 0.0
            )
            long_life_surplus = (
                max(0.0, cur_stock - exp_7d * 0.95)
                if shelf_life > 14 and cur_stock >= exp_7d * 0.98
                else 0.0
            )
            effective_excess = max(
                fefo_unsold,
                carryover_surplus,
                long_life_surplus,
                mc_excess,
            )

            # --- A. LOW INVENTORY ---
            is_low_stock = exp_7d > 0.0 and (
                cur_stock < day1 * 0.75
                or (cur_stock < day1 * 0.90 and stockout_prob >= 0.35)
                or (cur_stock < cycle_demand * 0.65 and stockout_prob >= 0.40)
            )
            if is_low_stock:
                target_need = max(day1, cycle_demand if cycle_days <= 2 else day1)
                shortfall = max(1.0, day1 - cur_stock)
                severity = (
                    SEVERITY_CRITICAL
                    if (cur_stock <= 0.0 or cur_stock < day1 * 0.50 or stockout_prob >= 0.55)
                    else SEVERITY_WARNING
                )
                if cur_stock <= 0.0:
                    msg = (
                        f"{pinfo['name']} is out of stock at {sname}, while shoppers are expected to buy "
                        f"~{day1:.0f} units tomorrow."
                    )
                else:
                    msg = (
                        f"Only {cur_stock:.0f} units of {pinfo['name']} left on shelf at {sname}, compared with "
                        f"~{day1:.0f} units expected to sell tomorrow."
                    )
                order_target = max(round(target_need - cur_stock + day1 * 0.25), round(day1 * 0.5))
                _add_alert(
                    StoreAlert(
                        alert_id=f"ALT-LOW-{sid_s}-{skid_s}",
                        category=ALERT_LOW_INVENTORY,
                        category_label=ALERT_CATEGORY_LABELS[ALERT_LOW_INVENTORY],
                        icon=ALERT_CATEGORY_ICONS[ALERT_LOW_INVENTORY],
                        severity=severity,
                        store_id=sid_s,
                        store_name=sname,
                        sku_id=skid_s,
                        product_name=pinfo["name"],
                        product_category=pinfo["category"],
                        headline=f"{pinfo['name']} — {sname}",
                        message=msg,
                        recommended_action=f"Order ~{order_target} fresh units for the next delivery so shelves do not run empty.",
                        metric_badge=f"{cur_stock:.0f} on shelf • Need ~{day1:.0f}/day",
                        impact_score=round(shortfall * pinfo["selling_price"], 2),
                    )
                )
            elif effective_excess >= 5.0:
                # --- B. EXCESS INVENTORY (mutually exclusive with Low Inventory) ---
                extra_units = effective_excess
                days_cover = cur_stock / max(1.0, day1)
                severity = (
                    SEVERITY_CRITICAL
                    if (extra_units >= 18.0 or spoilage_prob >= 0.45)
                    else SEVERITY_WARNING
                )
                msg = (
                    f"{sname} is holding {cur_stock:.0f} units of {pinfo['name']} ({days_cover:.1f} days of sales on shelf, "
                    f"~{extra_units:.0f} extra units above normal carryover)."
                )
                _add_alert(
                    StoreAlert(
                        alert_id=f"ALT-EXC-{sid_s}-{skid_s}",
                        category=ALERT_EXCESS_INVENTORY,
                        category_label=ALERT_CATEGORY_LABELS[ALERT_EXCESS_INVENTORY],
                        icon=ALERT_CATEGORY_ICONS[ALERT_EXCESS_INVENTORY],
                        severity=severity,
                        store_id=sid_s,
                        store_name=sname,
                        sku_id=skid_s,
                        product_name=pinfo["name"],
                        product_category=pinfo["category"],
                        headline=f"{pinfo['name']} — {sname}",
                        message=msg,
                        recommended_action="Pause or reduce the next order and promote or transfer extra packs to a busier store.",
                        metric_badge=f"+{extra_units:.0f} extra units ({days_cover:.1f}d stock)",
                        impact_score=round(extra_units * pinfo["unit_cost"], 2),
                    )
                )

            # --- C. INCREASING PRODUCT DEMAND ---
            if fc_info is not None and recent_7d > 0.0:
                pct_rise = ((exp_7d - recent_7d) / max(1.0, recent_7d)) * 100.0
                if pct_rise >= 10.0 and exp_7d >= 12.0:
                    severity = (
                        SEVERITY_CRITICAL
                        if (pct_rise >= 25.0 and cur_stock < next_2d)
                        else SEVERITY_WARNING
                    )
                    msg = (
                        f"Shopper demand for {pinfo['name']} at {sname} is expected to rise +{pct_rise:.0f}% "
                        f"this week (~{exp_7d:.0f} units over 7 days vs. ~{recent_7d:.0f} recently)."
                    )
                    _add_alert(
                        StoreAlert(
                            alert_id=f"ALT-DEM-{sid_s}-{skid_s}",
                            category=ALERT_INCREASING_DEMAND,
                            category_label=ALERT_CATEGORY_LABELS[ALERT_INCREASING_DEMAND],
                            icon=ALERT_CATEGORY_ICONS[ALERT_INCREASING_DEMAND],
                            severity=severity,
                            store_id=sid_s,
                            store_name=sname,
                            sku_id=skid_s,
                            product_name=pinfo["name"],
                            product_category=pinfo["category"],
                            headline=f"{pinfo['name']} — {sname}",
                            message=msg,
                            recommended_action=(
                                f"Plan shelf space and daily restocking for ~{exp_7d:.0f} units over the next 7 days."
                            ),
                            metric_badge=f"+{pct_rise:.0f}% demand",
                            impact_score=round((exp_7d - recent_7d) * pinfo["selling_price"], 2),
                        )
                    )

    alerts.sort(
        key=lambda a: (
            _SEVERITY_RANK.get(a.severity, 9),
            -a.impact_score,
            a.store_id,
            a.sku_id,
            a.category,
        )
    )
    return alerts


def summarize_alert_counts(alerts: list[StoreAlert]) -> dict[str, int]:
    """Return total, severity, and per-category alert counts for KPI badges."""
    return {
        "total": len(alerts),
        "critical": sum(1 for a in alerts if a.severity == SEVERITY_CRITICAL),
        "warning": sum(1 for a in alerts if a.severity == SEVERITY_WARNING),
        "watch": sum(1 for a in alerts if a.severity == SEVERITY_WATCH),
        ALERT_LOW_INVENTORY: sum(1 for a in alerts if a.category == ALERT_LOW_INVENTORY),
        ALERT_EXCESS_INVENTORY: sum(1 for a in alerts if a.category == ALERT_EXCESS_INVENTORY),
        ALERT_NEAR_EXPIRY: sum(1 for a in alerts if a.category == ALERT_NEAR_EXPIRY),
        ALERT_INCREASING_DEMAND: sum(1 for a in alerts if a.category == ALERT_INCREASING_DEMAND),
    }
