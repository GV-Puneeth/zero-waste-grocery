"""Freshness & FEFO Steward Agent evaluating lot-level perishability and expiry triage."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from agents.base import AgentContext, AgentRecommendation, AgentRole, BaseAgent
from agents.gemini_client import GeminiClient
from agents.prompts import FRESHNESS_SYSTEM_PROMPT
from agents.validators import build_validated_recommendation, calculate_freshness_triage


class FreshnessAgent(BaseAgent):
    """Monitors batch expiry horizons, storage zones, FEFO order, and clearance channels."""

    def __init__(self, gemini_client: GeminiClient, max_recommendations: int = 15) -> None:
        super().__init__(gemini_client)
        self.max_recommendations = max_recommendations

    @property
    def role(self) -> AgentRole:
        return AgentRole.FRESHNESS

    @property
    def system_prompt(self) -> str:
        return FRESHNESS_SYSTEM_PROMPT

    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        net = self._require_network_context(context)
        if net.active_lots_df.empty:
            return []

        scope_store = context.store_id or net.scope_store_id

        # Build daily P50 forecast vector per (store_id, sku_id)
        p50_series_map: dict[tuple[str, str], list[float]] = {}
        if not net.forecasts_df.empty:
            sorted_fc = net.forecasts_df.sort_values(["store_id", "sku_id", "forecast_date"])
            for (st_id, sk_id), grp in sorted_fc.groupby(["store_id", "sku_id"], sort=False):
                p50_series_map[(str(st_id), str(sk_id))] = [float(x) for x in grp["p50_demand"].tolist()]

        spoilage_prob_map: dict[tuple[str, str], float] = {}
        if not net.policy_risk_df.empty:
            for r in net.policy_risk_df.itertuples(index=False):
                spoilage_prob_map[(str(r.store_id), str(r.sku_id))] = float(r.spoilage_probability)

        # Evaluate ALL network lots in FEFO order so Transfer/Markdown get complete triage metadata
        lots_sorted = net.active_lots_df.sort_values(["store_id", "sku_id", "expiry_date", "batch_id"])
        candidates: list[dict[str, Any]] = []

        for (st_id, sk_id), lot_grp in lots_sorted.groupby(["store_id", "sku_id"], sort=False):
            store_id = str(st_id)
            sku_id = str(sk_id)
            store_name = net.store_name(store_id)
            prod = net.product_row(sku_id)
            daily_p50 = p50_series_map.get((store_id, sku_id), [0.0] * 7)
            spoil_prob = spoilage_prob_map.get((store_id, sku_id), 0.0)
            unit_cost = float(prod.get("unit_cost") or prod.get("purchase_price", 0.0))

            prior_stock = 0.0
            for lot in lot_grp.itertuples(index=False):
                batch_id = str(lot.batch_id)
                qty = float(lot.observed_remaining_qty)
                exp_val = lot.expiry_date
                exp_date = (
                    exp_val
                    if isinstance(exp_val, date)
                    else pd.to_datetime(exp_val).date()
                )

                triage = calculate_freshness_triage(
                    store_name=store_name,
                    product_name=str(prod["name"]),
                    category=str(prod["category"]),
                    batch_id=batch_id,
                    expiry_date=exp_date,
                    as_of_date=net.as_of_date,
                    shelf_life_days=int(prod["shelf_life_days"]),
                    quantity_on_hand=qty,
                    daily_p50_forecasts=daily_p50,
                    prior_fefo_stock_ahead=prior_stock,
                    spoilage_probability=spoil_prob,
                    unit_cost=unit_cost,
                    storage_requirements=str(prod.get("storage_requirements", "")),
                )
                if triage is not None:
                    action_type, params, waste_saved, val_saved = triage
                    net.freshness_triage[batch_id] = {
                        "store_id": store_id,
                        "sku_id": sku_id,
                        "action_type": action_type,
                        "channel": params.recommended_channel,
                        "days_to_expiry": params.days_to_expiry,
                        "projected_unsold_units": params.projected_unsold_units,
                        "demand_until_expiry": params.forecast_demand_until_expiry,
                        "prior_fefo_stock_ahead": prior_stock,
                    }
                    if scope_store is None or store_id == scope_store:
                        urgency_score = (
                            max(0, 5 - params.days_to_expiry) * 20.0
                            + params.projected_unsold_units * unit_cost * 0.05
                            + params.spoilage_probability * 25.0
                        )
                        candidates.append(
                            {
                                "candidate_id": f"FRS:{batch_id}",
                                "store_id": store_id,
                                "sku_id": sku_id,
                                "batch_id": batch_id,
                                "action_type": action_type,
                                "params": params,
                                "waste_saved": waste_saved,
                                "val_saved": val_saved,
                                "urgency_score": urgency_score,
                            }
                        )

                prior_stock += qty

        candidates.sort(key=lambda c: (-c["urgency_score"], c["batch_id"]))
        selected = candidates[: self.max_recommendations]
        if not selected:
            return []

        prompt_items = [
            {
                "candidate_id": c["candidate_id"],
                "store_id": c["store_id"],
                "sku_id": c["sku_id"],
                "action_type": c["action_type"],
                **c["params"].model_dump(),
            }
            for c in selected
        ]
        explanations = self._request_gemini_explanations(
            agent_title="Freshness & FEFO Steward Agent",
            as_of_date=net.as_of_date,
            prompt_candidates=prompt_items,
        )

        recommendations: list[AgentRecommendation] = []
        for c in selected:
            p = c["params"]
            fallback_summary = (
                f"{p.store_name} — {p.product_name} ({p.batch_id}): "
                f"{p.days_to_expiry}d to expiry, route to {p.recommended_channel}"
            )
            fallback_rationale = (
                f"Batch {p.batch_id} ({p.quantity_on_hand:.0f} units, {p.storage_requirements}) "
                f"expires on {p.expiry_date} ({p.days_to_expiry} day(s) remaining) against "
                f"{p.forecast_demand_until_expiry:.1f} forecasted P50 units before expiry, leaving "
                f"{p.projected_unsold_units:.1f} projected unsold units (MC spoilage prob "
                f"{p.spoilage_probability:.1%}). Escalate to `{p.recommended_channel}` with strict FEFO front-facing display."
            )
            rec = build_validated_recommendation(
                net_ctx=net,
                role=self.role,
                store_id=c["store_id"],
                sku_id=c["sku_id"],
                batch_id=c["batch_id"],
                action_type=c["action_type"],
                parameters=p.model_dump(),
                expected_waste_reduction_units=c["waste_saved"],
                expected_recovery_value=c["val_saved"],
                fallback_summary=fallback_summary,
                fallback_rationale=fallback_rationale,
                fallback_confidence=0.85,
                llm_explanation=explanations.get(c["candidate_id"]),
            )
            recommendations.append(rec)

        return recommendations
