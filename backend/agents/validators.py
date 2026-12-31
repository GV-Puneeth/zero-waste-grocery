"""Deterministic Python calculators and safety validators for Phase 5 agents.

Mandatory Invariants
--------------------
1. Python independently calculates ALL quantities, discount tiers, discounted prices,
   transfer logistics costs, replenishment quantities, waste-reduction units, and
   INR recovery values. Numerical values emitted by Gemini are NEVER trusted.
2. Every recommendation is initialized with `ApprovalStatus.PENDING`.
3. Batch physical conservation: across Transfer and Markdown recommendations, total
   units allocated for any `batch_id` never exceed observed `observed_remaining_qty`.
4. Shelf-life & expiry rules:
   - Lots with `days_to_expiry <= 0` cannot be transferred or marked down.
   - Inter-store transfers require `days_to_expiry >= 2` (1 day transit + >=1 day sale)
     and `source_store_id != target_store_id`.
   - Replenishment orders are capped by `ceil(p90_daily * shelf_life_days * 1.15)`.
"""

from __future__ import annotations

import hashlib
import math
from datetime import date, timedelta
from typing import Any

from agents.base import AgentRecommendation, AgentRole, ApprovalStatus
from agents.context_builder import NetworkAgentContext
from agents.schemas import (
    DemandParameters,
    FreshnessParameters,
    GeminiCandidateExplanation,
    MarkdownParameters,
    ReplenishmentParameters,
    TransferParameters,
)

# Intra-Mysuru cold-chain & van handling cost per unit (INR)
TRANSFER_UNIT_COST_BY_ZONE: dict[str, float] = {
    "ambient": 2.00,
    "produce_cool": 2.75,
    "chilled": 3.50,
}

MARKDOWN_DISCOUNT_TIERS: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def make_recommendation_id(
    run_id: str,
    role: AgentRole,
    store_id: str,
    sku_id: str,
    batch_id: str,
    extra: str = "",
) -> str:
    """Create a deterministic, human-readable recommendation identifier."""
    digest = hashlib.sha256(
        f"{run_id}:{role.value}:{store_id}:{sku_id}:{batch_id}:{extra}".encode("utf-8")
    ).hexdigest()[:10]
    return f"REC-{role.value[:3].upper()}-{digest}"


# ---------------------------------------------------------------------------
# Deterministic Domain Calculators (100% Python — zero LLM arithmetic)
# ---------------------------------------------------------------------------


def calculate_demand_advisory(
    store_name: str,
    product_name: str,
    category: str,
    p10_7d: float,
    p50_7d: float,
    p90_7d: float,
    recent_14d_avg_daily: float,
    recent_7d_stockout_days: int,
    upcoming_promo_days: int = 0,
) -> tuple[str, DemandParameters] | None:
    """Deterministically evaluate forecast regime, uncertainty spread, and censoring."""
    p10 = max(0.0, float(p10_7d))
    p50 = max(p10, float(p50_7d))
    p90 = max(p50, float(p90_7d))
    if p50 <= 1e-6:
        return None

    spread_ratio = (p90 - p10) / p50
    forecast_daily = p50 / 7.0
    baseline_daily = max(0.1, float(recent_14d_avg_daily))
    velocity_ratio = forecast_daily / baseline_daily
    stockout_days = max(0, int(recent_7d_stockout_days))

    drivers: list[str] = []
    if velocity_ratio >= 1.18:
        drivers.append("forecast_surge_vs_trailing_14d")
    elif velocity_ratio <= 0.82:
        drivers.append("demand_softening_vs_trailing_14d")
    if spread_ratio >= 0.52:
        drivers.append("wide_p10_p90_uncertainty_cone")
    if stockout_days >= 2:
        drivers.append("recent_stockout_censored_sales")
    if upcoming_promo_days > 0:
        drivers.append("scheduled_promotional_lift")

    if not drivers:
        return None

    if velocity_ratio >= 1.18 or stockout_days >= 3:
        action_type = "DEMAND_SURGE_ALERT" if velocity_ratio >= 1.18 else "CENSORED_DEMAND_WATCH"
        posture = "SURGE_GUARD_P90"
    elif velocity_ratio <= 0.82:
        action_type = "DEMAND_SOFTENING_ALERT"
        posture = "CONSERVATIVE_P50"
    else:
        action_type = "HIGH_UNCERTAINTY_BUFFER_ADVISORY"
        posture = "BALANCED_BUFFER"

    params = DemandParameters(
        store_name=store_name,
        product_name=product_name,
        category=category,
        p10_7d_total=round(p10, 2),
        p50_7d_total=round(p50, 2),
        p90_7d_total=round(p90, 2),
        uncertainty_spread_ratio=round(spread_ratio, 4),
        recent_14d_observed_avg_daily=round(float(recent_14d_avg_daily), 2),
        forecast_vs_recent_ratio=round(velocity_ratio, 4),
        recent_7d_stockout_days=stockout_days,
        recommended_planning_posture=posture,
        demand_drivers=drivers,
    )
    return action_type, params


def calculate_freshness_triage(
    store_name: str,
    product_name: str,
    category: str,
    batch_id: str,
    expiry_date: date,
    as_of_date: date,
    shelf_life_days: int,
    quantity_on_hand: float,
    daily_p50_forecasts: list[float],
    prior_fefo_stock_ahead: float,
    spoilage_probability: float,
    unit_cost: float,
    storage_requirements: str,
) -> tuple[str, FreshnessParameters, float, float] | None:
    """Deterministically evaluate lot expiry urgency and projected unsold units under FEFO."""
    qty = max(0.0, float(quantity_on_hand))
    days_to_expiry = int((expiry_date - as_of_date).days)
    if qty <= 0.0 or days_to_expiry <= 0:
        return None

    # Available selling days before morning expiry on `expiry_date`
    sell_days = max(0, min(len(daily_p50_forecasts), days_to_expiry - 1))
    demand_until_expiry = float(sum(max(0.0, d) for d in daily_p50_forecasts[:sell_days]))
    residual_demand_for_batch = max(0.0, demand_until_expiry - max(0.0, float(prior_fefo_stock_ahead)))
    projected_unsold = max(0.0, qty - residual_demand_for_batch)

    # Trigger freshness triage when lot expires within 3 days or has projected unsold units
    if days_to_expiry > 3 and projected_unsold < 1.0 and spoilage_probability < 0.20:
        return None

    if days_to_expiry == 1 and projected_unsold >= 1.0:
        action_type = "FOOD_RESCUE_FLAG"
        channel = "markdown_candidate" if projected_unsold <= max(8.0, demand_until_expiry * 0.5 + 8.0) else "donation_rescue"
    elif days_to_expiry >= 2 and projected_unsold >= 4.0:
        action_type = "NEAR_EXPIRY_ESCALATION"
        channel = "transfer_candidate"
    elif projected_unsold >= 1.0 or spoilage_probability >= 0.25:
        action_type = "NEAR_EXPIRY_ESCALATION"
        channel = "markdown_candidate"
    else:
        action_type = "FEFO_PRIORITY_ROTATION"
        channel = "standard_fefo"

    # Conservative FEFO rotation / early flagging waste-avoidance estimate (advisory metric)
    expected_waste_saved = round(projected_unsold * 0.15, 2) if channel == "standard_fefo" else 0.0
    expected_value_saved = round(expected_waste_saved * float(unit_cost), 2)

    params = FreshnessParameters(
        store_name=store_name,
        product_name=product_name,
        category=category,
        batch_id=batch_id,
        expiry_date=expiry_date.isoformat(),
        days_to_expiry=days_to_expiry,
        shelf_life_days=max(1, int(shelf_life_days)),
        quantity_on_hand=round(qty, 2),
        forecast_demand_until_expiry=round(demand_until_expiry, 2),
        projected_unsold_units=round(projected_unsold, 2),
        spoilage_probability=round(min(1.0, max(0.0, float(spoilage_probability))), 4),
        storage_requirements=storage_requirements or "Standard",
        recommended_channel=channel,
    )
    return action_type, params, expected_waste_saved, expected_value_saved


def calculate_transfer_economics(
    product_name: str,
    category: str,
    source_store_id: str,
    source_store_name: str,
    source_batch_id: str,
    source_batch_qty: float,
    source_surplus_units: float,
    target_store_id: str,
    target_store_name: str,
    receiver_unmet_demand: float,
    receiver_demand_before_expiry: float,
    batch_expiry_date: date,
    as_of_date: date,
    storage_temp_zone: str,
    unit_cost: float,
    selling_price: float,
) -> tuple[TransferParameters, float, float] | None:
    """Deterministically compute feasible Mysuru inter-store transfer quantity and net INR value."""
    if source_store_id == target_store_id:
        return None

    days_to_expiry_now = int((batch_expiry_date - as_of_date).days)
    # Require >= 2 days to expiry so at least 1 selling day remains after 1-day intra-city transit
    if days_to_expiry_now < 2:
        return None

    days_on_arrival = days_to_expiry_now - 1
    max_feasible = min(
        float(source_batch_qty),
        float(source_surplus_units),
        float(receiver_unmet_demand),
        float(receiver_demand_before_expiry),
    )
    transfer_qty = float(int(math.floor(max_feasible)))
    if transfer_qty < 2.0:
        return None

    unit_transfer_cost = TRANSFER_UNIT_COST_BY_ZONE.get(str(storage_temp_zone).lower(), 3.00)
    total_transfer_cost = round(transfer_qty * unit_transfer_cost, 2)

    # Value recovered = avoided unit_cost write-off at donor + captured margin at receiver
    # Equivalently, selling_price realized on units that would otherwise spoil at donor and stockout at receiver
    gross_recovered = round(transfer_qty * float(selling_price), 2)
    net_recovery = round(gross_recovered - total_transfer_cost, 2)

    # Strict economic profitability gate: net margin over unit_cost + transfer_cost must be positive
    if (float(selling_price) - float(unit_cost) - unit_transfer_cost) <= 0.0 or net_recovery <= 0.0:
        return None

    params = TransferParameters(
        product_name=product_name,
        category=category,
        source_store_id=source_store_id,
        source_store_name=source_store_name,
        source_batch_id=source_batch_id,
        target_store_id=target_store_id,
        target_store_name=target_store_name,
        transfer_qty=transfer_qty,
        source_batch_qty_on_hand=round(float(source_batch_qty), 2),
        receiver_expected_unmet_demand=round(float(receiver_unmet_demand), 2),
        batch_expiry_date=batch_expiry_date.isoformat(),
        days_to_expiry_now=days_to_expiry_now,
        days_to_expiry_on_arrival=days_on_arrival,
        storage_temp_zone=storage_temp_zone,
        unit_transfer_cost_inr=unit_transfer_cost,
        total_transfer_cost_inr=total_transfer_cost,
        gross_recovered_value_inr=gross_recovered,
        net_network_recovery_inr=net_recovery,
    )
    return params, transfer_qty, net_recovery


def calculate_markdown_economics(
    store_name: str,
    product_name: str,
    category: str,
    batch_id: str,
    expiry_date: date,
    as_of_date: date,
    batch_qty_on_hand: float,
    allocated_transfer_qty: float,
    demand_until_expiry: float,
    prior_fefo_stock_ahead: float,
    current_price: float,
    unit_cost: float,
    promo_elasticity: float,
    p10_demand_until_expiry: float | None = None,
    spoilage_probability: float = 0.0,
) -> tuple[str, MarkdownParameters, float, float] | None:
    """Deterministically select the optimal valid markdown tier maximizing net INR recovery vs spoilage."""
    days_to_expiry = int((expiry_date - as_of_date).days)
    if days_to_expiry <= 0 or days_to_expiry > 5:
        return None

    raw_qty = max(0.0, float(batch_qty_on_hand))
    transferred = max(0.0, float(allocated_transfer_qty))
    eligible_units = max(0.0, raw_qty - transferred)
    if eligible_units < 1.0:
        return None

    prior_ahead = max(0.0, float(prior_fefo_stock_ahead))
    residual_p50_demand = max(0.0, float(demand_until_expiry) - prior_ahead)

    # Account for both P50 surplus and downside-tail (P25) unsold risk on imminent-expiry lots
    if p10_demand_until_expiry is not None and (days_to_expiry <= 3 or spoilage_probability >= 0.10):
        p25_demand = 0.5 * (max(0.0, float(p10_demand_until_expiry)) + max(0.0, float(demand_until_expiry)))
        conservative_demand = max(0.0, p25_demand - prior_ahead)
    else:
        conservative_demand = residual_p50_demand

    projected_unsold = max(
        0.0,
        eligible_units - residual_p50_demand,
        (eligible_units - conservative_demand) * 0.65,
    )
    if projected_unsold < 1.0:
        return None

    price = float(current_price)
    cost = float(unit_cost)
    elasticity = max(0.3, float(promo_elasticity))

    # Margin floor policy: >= 85% of unit_cost when >=2d to expiry; >= 50% salvage floor on final day
    floor_factor = 0.50 if days_to_expiry == 1 else 0.85
    price_floor = round(cost * floor_factor, 2)

    # Baseline demand base upon which promotional lift acts; cannibalization weighted by unsold share
    unsold_share = min(1.0, max(0.15, projected_unsold / eligible_units))
    effective_full_price_sales = max(0.0, eligible_units - projected_unsold) * (1.0 - 0.5 * unsold_share)
    traffic_base = max(conservative_demand, min(eligible_units, max(3.0, float(demand_until_expiry) * 0.6 + 3.0)))

    best_choice: tuple[float, float, float, float, float] | None = None
    for disc in MARKDOWN_DISCOUNT_TIERS:
        disc_price = round(price * (1.0 - disc), 2)
        if disc_price < price_floor or disc_price <= 0.0:
            continue

        incremental_units = min(projected_unsold, round(traffic_base * elasticity * disc, 2))
        if incremental_units < 0.5:
            continue

        cannibalized_loss = effective_full_price_sales * (price - disc_price)
        rescued_revenue = incremental_units * disc_price
        net_vs_spoilage = round(rescued_revenue - cannibalized_loss, 2)

        if net_vs_spoilage > 0.0:
            if best_choice is None or net_vs_spoilage > best_choice[4]:
                best_choice = (disc, disc_price, incremental_units, round(rescued_revenue, 2), net_vs_spoilage)

    if best_choice is None:
        return None

    disc, disc_price, inc_units, gross_rev, net_benefit = best_choice
    action_type = "CLEARANCE_BUNDLE_PROMO" if (days_to_expiry == 1 and disc >= 0.25) else "APPLY_TIMED_MARKDOWN"

    params = MarkdownParameters(
        store_name=store_name,
        product_name=product_name,
        category=category,
        batch_id=batch_id,
        expiry_date=expiry_date.isoformat(),
        days_to_expiry=days_to_expiry,
        batch_qty_on_hand=round(raw_qty, 2),
        allocated_transfer_qty=round(transferred, 2),
        eligible_units=round(eligible_units, 2),
        projected_unsold_without_markdown=round(projected_unsold, 2),
        current_price=round(price, 2),
        unit_cost=round(cost, 2),
        price_floor_inr=price_floor,
        recommended_discount_pct=disc,
        discounted_price=disc_price,
        promo_elasticity=round(elasticity, 3),
        estimated_incremental_units_sold=inc_units,
        projected_revenue_recovered_inr=gross_rev,
        net_benefit_vs_spoilage_inr=net_benefit,
    )
    return action_type, params, inc_units, net_benefit


def calculate_replenishment_recommendation(
    store_name: str,
    product_name: str,
    category: str,
    as_of_date: date,
    current_active_stock: float,
    inbound_transfer_units: float,
    expiring_within_cycle_units: float,
    cycle_p50_demand: float,
    daily_p90_avg: float,
    shelf_life_days: int,
    reorder_cycle_days: int,
    store_reorder_bias: float,
    no_repl_stockout_prob: float,
    policy_stockout_prob: float,
    policy_spoilage_prob: float,
    unit_cost: float,
    selling_price: float,
    demand_posture: str = "BALANCED_BUFFER",
) -> tuple[str, ReplenishmentParameters, float, float] | None:
    """Deterministically calculate next-cycle order quantity bounded by shelf-life ceiling."""
    shelf_life = max(1, int(shelf_life_days))
    cycle = max(1, int(reorder_cycle_days))
    bias = max(0.5, float(store_reorder_bias))

    usable_stock = max(0.0, float(current_active_stock) + float(inbound_transfer_units) - float(expiring_within_cycle_units) * 0.5)
    coverage_scale = 1.40 if shelf_life <= 2 else min(float(cycle) + 0.85, float(shelf_life) * 0.88)
    daily_p50 = max(0.0, float(cycle_p50_demand)) / float(cycle)
    baseline_target = daily_p50 * coverage_scale * bias
    baseline_order = float(max(0, int(round(baseline_target - float(current_active_stock)))))

    # Adjust target deterministically using risk & upstream demand posture
    adjusted_target = baseline_target
    if demand_posture == "SURGE_GUARD_P90" or policy_stockout_prob >= 0.35:
        adjusted_target *= 1.12
    elif demand_posture == "CONSERVATIVE_P50" or policy_spoilage_prob >= 0.30:
        adjusted_target *= 0.85

    # Hard shelf-life sell-through ceiling prevents ordering quantities guaranteed to expire
    shelf_life_ceiling = float(math.ceil(max(daily_p50, float(daily_p90_avg)) * shelf_life * 1.15))
    raw_recommended = max(0.0, round(adjusted_target - usable_stock))
    recommended_qty = float(min(raw_recommended, max(0.0, shelf_life_ceiling - usable_stock)))
    recommended_qty = float(int(round(recommended_qty)))

    delta_vs_policy = recommended_qty - baseline_order

    # Emit actionable recommendation when an order, cut, hold, or safety boost is warranted
    if recommended_qty == 0.0 and baseline_order == 0.0 and policy_spoilage_prob < 0.25 and policy_stockout_prob < 0.25:
        return None

    if recommended_qty == 0.0 and (baseline_order > 0.0 or policy_spoilage_prob >= 0.25):
        action_type = "HOLD_REPLENISHMENT"
    elif delta_vs_policy <= -2.0:
        action_type = "REDUCE_ORDER_FOR_EXCESS"
    elif policy_stockout_prob >= 0.35 or (demand_posture == "SURGE_GUARD_P90" and delta_vs_policy >= 2.0):
        action_type = "EXPEDITE_SAFETY_ORDER"
    else:
        action_type = "PLACE_REPLENISHMENT_ORDER"

    arrival_dt = as_of_date + timedelta(days=1)
    expiry_dt = arrival_dt + timedelta(days=shelf_life)

    avoided_overorder_units = max(0.0, baseline_order - recommended_qty) * min(1.0, max(0.25, policy_spoilage_prob))
    protected_shortfall_units = max(0.0, recommended_qty) * max(0.0, float(no_repl_stockout_prob) - float(policy_stockout_prob)) * 0.25
    unit_margin = max(0.0, float(selling_price) - float(unit_cost))
    recovery_value = round(avoided_overorder_units * float(unit_cost) + protected_shortfall_units * unit_margin, 2)

    params = ReplenishmentParameters(
        store_name=store_name,
        product_name=product_name,
        category=category,
        current_active_stock=round(float(current_active_stock), 2),
        inbound_transfer_units=round(float(inbound_transfer_units), 2),
        expiring_within_cycle_units=round(float(expiring_within_cycle_units), 2),
        baseline_policy_order_qty=baseline_order,
        recommended_order_qty=recommended_qty,
        shelf_life_order_ceiling=shelf_life_ceiling,
        order_delta_vs_policy=round(delta_vs_policy, 2),
        arrival_date=arrival_dt.isoformat(),
        expected_lot_expiry_date=expiry_dt.isoformat(),
        shelf_life_days=shelf_life,
        reorder_cycle_days=cycle,
        store_reorder_bias=round(bias, 4),
        no_repl_stockout_prob=round(min(1.0, max(0.0, float(no_repl_stockout_prob))), 4),
        policy_stockout_prob=round(min(1.0, max(0.0, float(policy_stockout_prob))), 4),
        policy_spoilage_prob=round(min(1.0, max(0.0, float(policy_spoilage_prob))), 4),
    )
    return action_type, params, round(avoided_overorder_units, 2), recovery_value


# ---------------------------------------------------------------------------
# Post-LLM Validation, Untrusted-Arithmetic Override & Cross-Agent Guards
# ---------------------------------------------------------------------------


def build_validated_recommendation(
    net_ctx: NetworkAgentContext,
    role: AgentRole,
    store_id: str,
    sku_id: str,
    batch_id: str,
    action_type: str,
    parameters: dict[str, Any],
    expected_waste_reduction_units: float,
    expected_recovery_value: float,
    fallback_summary: str,
    fallback_rationale: str,
    fallback_confidence: float = 0.78,
    llm_explanation: GeminiCandidateExplanation | None = None,
    extra_id_key: str = "",
) -> AgentRecommendation:
    """Validate entity existence, override any LLM numbers with Python calculations, and enforce PENDING status."""
    valid_stores = set(net_ctx._store_name_map.keys()) if net_ctx._store_name_map else set(
        net_ctx.stores_df["store_id"].astype(str)
    )
    valid_skus = set(net_ctx._product_map.keys()) if net_ctx._product_map else set(
        net_ctx.products_df["sku_id"].astype(str)
    )
    if store_id not in valid_stores:
        raise ValueError(f"Invalid store_id {store_id!r} in {role.value} recommendation.")
    if sku_id not in valid_skus:
        raise ValueError(f"Invalid sku_id {sku_id!r} in {role.value} recommendation.")

    if batch_id != "ALL":
        if net_ctx._batch_lot_lookup:
            obs_qty = net_ctx._batch_lot_lookup.get((batch_id, store_id, sku_id))
            if obs_qty is None:
                raise ValueError(
                    f"Batch {batch_id!r} not found in active observed lots for ({store_id}, {sku_id})."
                )
        else:
            lot_match = net_ctx.active_lots_df[
                (net_ctx.active_lots_df["batch_id"] == batch_id)
                & (net_ctx.active_lots_df["store_id"] == store_id)
                & (net_ctx.active_lots_df["sku_id"] == sku_id)
            ]
            if lot_match.empty:
                raise ValueError(
                    f"Batch {batch_id!r} not found in active observed lots for ({store_id}, {sku_id})."
                )
            obs_qty = float(lot_match.iloc[0]["observed_remaining_qty"])
        if obs_qty <= 0:
            raise ValueError(f"Batch {batch_id!r} has non-positive observed quantity ({obs_qty}).")

    flags: list[str] = ["python_verified_quantities_and_financials"]
    if llm_explanation is not None:
        summary = llm_explanation.summary.strip() or fallback_summary
        rationale = llm_explanation.rationale.strip() or fallback_rationale
        confidence = min(1.0, max(0.0, float(llm_explanation.confidence)))
        generation_source = "gemini_verified"

        # Audit & explicitly override any untrusted numerical fields if Gemini emitted them
        if llm_explanation.proposed_qty is not None:
            flags.append("overrode_untrusted_llm_quantity_with_python_calculation")
        if llm_explanation.proposed_discount_pct is not None:
            flags.append("overrode_untrusted_llm_discount_with_python_calculation")
        if llm_explanation.proposed_recovery_value is not None:
            flags.append("overrode_untrusted_llm_financial_value_with_python_calculation")
    else:
        summary = fallback_summary
        rationale = fallback_rationale
        confidence = min(1.0, max(0.0, float(fallback_confidence)))
        generation_source = "deterministic_fallback"
        flags.append("used_deterministic_fallback_explanation")

    waste_units = max(0.0, float(expected_waste_reduction_units))
    recovery_inr = max(0.0, float(expected_recovery_value))
    if not (math.isfinite(waste_units) and math.isfinite(recovery_inr)):
        raise ValueError("Non-finite waste reduction or financial recovery computed.")

    rec_id = make_recommendation_id(
        run_id=net_ctx.run_id,
        role=role,
        store_id=store_id,
        sku_id=sku_id,
        batch_id=batch_id,
        extra=extra_id_key or action_type,
    )

    return AgentRecommendation(
        agent_role=role,
        store_id=store_id,
        sku_id=sku_id,
        batch_id=batch_id,
        action_type=action_type,
        summary=summary,
        rationale=rationale,
        parameters=dict(parameters),
        expected_waste_reduction_units=round(waste_units, 4),
        expected_recovery_value=round(recovery_inr, 2),
        confidence=round(confidence, 4),
        recommendation_id=rec_id,
        run_id=net_ctx.run_id,
        approval_status=ApprovalStatus.PENDING,
        generation_source=generation_source,
        validation_flags=tuple(flags),
    )


def validate_cross_agent_batch_conservation(
    recommendations: list[AgentRecommendation],
    active_lots_df: Any,
) -> list[AgentRecommendation]:
    """Ensure Transfer + Markdown allocations on any shared `batch_id` never exceed observed stock."""
    if active_lots_df is None or active_lots_df.empty:
        return recommendations

    lot_qty_lookup: dict[str, float] = {
        str(row.batch_id): float(row.observed_remaining_qty)
        for row in active_lots_df.itertuples(index=False)
    }

    allocated_by_batch: dict[str, float] = {}
    validated: list[AgentRecommendation] = []

    # Process transfers first, then markdowns, then all other advisories
    role_priority = {
        AgentRole.DEMAND: 0,
        AgentRole.FRESHNESS: 1,
        AgentRole.TRANSFER: 2,
        AgentRole.MARKDOWN: 3,
        AgentRole.REPLENISHMENT: 4,
    }
    ordered = sorted(recommendations, key=lambda r: role_priority.get(r.agent_role, 9))

    for rec in ordered:
        if rec.approval_status != ApprovalStatus.PENDING:
            raise ValueError(
                f"Recommendation {rec.recommendation_id} violated PENDING-only initialization rule."
            )

        if rec.agent_role == AgentRole.TRANSFER:
            b_id = rec.batch_id
            max_qty = lot_qty_lookup.get(b_id, 0.0)
            used = allocated_by_batch.get(b_id, 0.0)
            req_qty = float(rec.parameters.get("transfer_qty", 0.0))
            if req_qty <= 0.0 or used + req_qty > max_qty + 1e-6:
                continue
            allocated_by_batch[b_id] = used + req_qty
            validated.append(rec)

        elif rec.agent_role == AgentRole.MARKDOWN:
            b_id = rec.batch_id
            max_qty = lot_qty_lookup.get(b_id, 0.0)
            used = allocated_by_batch.get(b_id, 0.0)
            elig = float(rec.parameters.get("eligible_units", 0.0))
            if elig <= 0.0 or used + elig > max_qty + 1e-6:
                continue
            allocated_by_batch[b_id] = used + elig
            validated.append(rec)

        else:
            validated.append(rec)

    return validated
