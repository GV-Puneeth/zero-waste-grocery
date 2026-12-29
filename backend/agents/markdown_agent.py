"""Dynamic Perishable Markdown Agent optimizing clearance discounts on remaining at-risk stock."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from agents.base import AgentContext, AgentRecommendation, AgentRole, BaseAgent
from agents.gemini_client import GeminiClient
from agents.prompts import MARKDOWN_SYSTEM_PROMPT
from agents.validators import build_validated_recommendation, calculate_markdown_economics


class MarkdownAgent(BaseAgent):
    """Recommends margin-protected, time-tiered markdowns on near-expiry inventory batches."""

    def __init__(self, gemini_client: GeminiClient, max_recommendations: int = 15) -> None:
        super().__init__(gemini_client)
        self.max_recommendations = max_recommendations

    @property
    def role(self) -> AgentRole:
        return AgentRole.MARKDOWN

    @property
    def system_prompt(self) -> str:
        return MARKDOWN_SYSTEM_PROMPT

    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        net = self._require_network_context(context)
        if net.active_lots_df.empty:
            return []

        scope_store = context.store_id or net.scope_store_id

        p50_map: dict[tuple[str, str], list[float]] = {}
        p10_map: dict[tuple[str, str], list[float]] = {}
        if not net.forecasts_df.empty:
            sorted_fc = net.forecasts_df.sort_values(["store_id", "sku_id", "forecast_date"])
            for (st_id, sk_id), grp in sorted_fc.groupby(["store_id", "sku_id"], sort=False):
                p50_map[(str(st_id), str(sk_id))] = [float(x) for x in grp["p50_demand"].tolist()]
                p10_map[(str(st_id), str(sk_id))] = [float(x) for x in grp["p10_demand"].tolist()]

        spoil_prob_map: dict[tuple[str, str], float] = {}
        if not net.policy_risk_df.empty:
            for r in net.policy_risk_df.itertuples(index=False):
                spoil_prob_map[(str(r.store_id), str(r.sku_id))] = float(r.spoilage_probability)

        lots_sorted = net.active_lots_df.sort_values(["store_id", "sku_id", "expiry_date", "batch_id"])
        candidates: list[dict[str, Any]] = []

        for (st_id, sk_id), lot_grp in lots_sorted.groupby(["store_id", "sku_id"], sort=False):
            store_id = str(st_id)
            if scope_store and store_id != scope_store:
                continue

            sku_id = str(sk_id)
            store_name = net.store_name(store_id)
            prod = net.product_row(sku_id)
            daily_p50 = p50_map.get((store_id, sku_id), [0.0] * 7)
            daily_p10 = p10_map.get((store_id, sku_id), [0.0] * 7)
            spoil_prob = spoil_prob_map.get((store_id, sku_id), 0.0)
            unit_cost = float(prod.get("unit_cost") or prod.get("purchase_price", 0.0))
            base_price = float(prod.get("selling_price") or prod.get("base_price", 0.0))
            elasticity = float(prod.get("promo_elasticity", 1.15))

            prior_stock = 0.0
            for lot in lot_grp.itertuples(index=False):
                batch_id = str(lot.batch_id)
                qty = float(lot.observed_remaining_qty)
                allocated_tf = float(net.outbound_transfer_by_batch.get(batch_id, 0.0))
                current_price = float(getattr(lot, "current_price", base_price) or base_price)

                exp_val = lot.expiry_date
                exp_date = exp_val if isinstance(exp_val, date) else pd.to_datetime(exp_val).date()
                days_to_exp = int((exp_date - net.as_of_date).days)
                sell_days = max(0, min(len(daily_p50), days_to_exp - 1))
                demand_until_exp = float(sum(daily_p50[:sell_days]))
                p10_until_exp = float(sum(daily_p10[:sell_days]))

                md_calc = calculate_markdown_economics(
                    store_name=store_name,
                    product_name=str(prod["name"]),
                    category=str(prod["category"]),
                    batch_id=batch_id,
                    expiry_date=exp_date,
                    as_of_date=net.as_of_date,
                    batch_qty_on_hand=qty,
                    allocated_transfer_qty=allocated_tf,
                    demand_until_expiry=demand_until_exp,
                    prior_fefo_stock_ahead=prior_stock,
                    current_price=current_price,
                    unit_cost=unit_cost,
                    promo_elasticity=elasticity,
                    p10_demand_until_expiry=p10_until_exp,
                    spoilage_probability=spoil_prob,
                )
                if md_calc is not None:
                    action_type, params, inc_units, net_benefit = md_calc
                    candidates.append(
                        {
                            "candidate_id": f"MKD:{batch_id}",
                            "store_id": store_id,
                            "sku_id": sku_id,
                            "batch_id": batch_id,
                            "action_type": action_type,
                            "params": params,
                            "inc_units": inc_units,
                            "net_benefit": net_benefit,
                        }
                    )

                prior_stock += max(0.0, qty - allocated_tf)

        candidates.sort(key=lambda c: (-c["net_benefit"], c["batch_id"]))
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
            agent_title="Dynamic Perishable Markdown Agent",
            as_of_date=net.as_of_date,
            prompt_candidates=prompt_items,
        )

        recommendations: list[AgentRecommendation] = []
        for c in selected:
            p = c["params"]
            fallback_summary = (
                f"{p.store_name} — {p.product_name} ({p.batch_id}): "
                f"{p.recommended_discount_pct * 100:.0f}% markdown to ₹{p.discounted_price:.2f} "
                f"({p.days_to_expiry}d left)"
            )
            fallback_rationale = (
                f"Batch {p.batch_id} has {p.eligible_units:.0f} eligible units expiring {p.expiry_date} "
                f"({p.days_to_expiry}d remaining; {p.projected_unsold_without_markdown:.1f}u projected unsold at "
                f"₹{p.current_price:.2f}). Applying a {p.recommended_discount_pct * 100:.0f}% discount "
                f"(₹{p.discounted_price:.2f} >= floor ₹{p.price_floor_inr:.2f}, elasticity {p.promo_elasticity:.2f}) "
                f"clears an estimated {p.estimated_incremental_units_sold:.1f} additional units and recovers "
                f"₹{p.net_benefit_vs_spoilage_inr:,.2f} net value vs. spoilage."
            )
            rec = build_validated_recommendation(
                net_ctx=net,
                role=self.role,
                store_id=c["store_id"],
                sku_id=c["sku_id"],
                batch_id=c["batch_id"],
                action_type=c["action_type"],
                parameters=p.model_dump(),
                expected_waste_reduction_units=c["inc_units"],
                expected_recovery_value=c["net_benefit"],
                fallback_summary=fallback_summary,
                fallback_rationale=fallback_rationale,
                fallback_confidence=0.83,
                llm_explanation=explanations.get(c["candidate_id"]),
            )
            recommendations.append(rec)

        return recommendations
