"""Replenishment Advisory Agent balancing stockout prevention and perishable waste risk."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd

from agents.base import AgentContext, AgentRecommendation, AgentRole, BaseAgent
from agents.gemini_client import GeminiClient
from agents.prompts import REPLENISHMENT_SYSTEM_PROMPT
from agents.validators import (
    build_validated_recommendation,
    calculate_replenishment_recommendation,
)


class ReplenishmentAgent(BaseAgent):
    """Recommends next-cycle order quantities, excess-stock cuts, or holds using Phase 4 MC risks."""

    def __init__(self, gemini_client: GeminiClient, max_recommendations: int = 18) -> None:
        super().__init__(gemini_client)
        self.max_recommendations = max_recommendations

    @property
    def role(self) -> AgentRole:
        return AgentRole.REPLENISHMENT

    @property
    def system_prompt(self) -> str:
        return REPLENISHMENT_SYSTEM_PROMPT

    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        net = self._require_network_context(context)
        if net.forecasts_df.empty or net.policy_risk_df.empty:
            return []

        scope_store = context.store_id or net.scope_store_id
        pol_df = net.policy_risk_df
        if scope_store:
            pol_df = pol_df[pol_df["store_id"] == scope_store]
        if pol_df.empty:
            return []

        no_repl_prob_map: dict[tuple[str, str], float] = {}
        if not net.no_repl_risk_df.empty:
            for r in net.no_repl_risk_df.itertuples(index=False):
                no_repl_prob_map[(str(r.store_id), str(r.sku_id))] = float(r.stockout_probability)

        store_bias_map: dict[str, float] = {
            str(r.store_id): float(getattr(r, "reorder_bias", 1.0))
            for r in net.stores_df.itertuples(index=False)
        }

        # Active stock and expiring-within-cycle stock from observed lots
        lots_by_pair: dict[tuple[str, str], list[tuple[date, float]]] = {}
        if not net.active_lots_df.empty:
            for lot in net.active_lots_df.itertuples(index=False):
                b_id = str(lot.batch_id)
                rem_after_tf = max(
                    0.0,
                    float(lot.observed_remaining_qty) - float(net.outbound_transfer_by_batch.get(b_id, 0.0)),
                )
                exp_val = lot.expiry_date
                exp_dt = exp_val if isinstance(exp_val, date) else pd.to_datetime(exp_val).date()
                lots_by_pair.setdefault((str(lot.store_id), str(lot.sku_id)), []).append((exp_dt, rem_after_tf))

        fc_sorted = net.forecasts_df.sort_values(["store_id", "sku_id", "forecast_date"])
        fc_map: dict[tuple[str, str], pd.DataFrame] = {
            (str(st), str(sk)): grp for (st, sk), grp in fc_sorted.groupby(["store_id", "sku_id"], sort=False)
        }

        candidates: list[dict[str, Any]] = []
        for row in pol_df.itertuples(index=False):
            store_id = str(row.store_id)
            sku_id = str(row.sku_id)
            pair_fc = fc_map.get((store_id, sku_id))
            if pair_fc is None or pair_fc.empty:
                continue

            prod = net.product_row(sku_id)
            shelf_life = int(prod["shelf_life_days"])
            cycle_days = int(prod.get("reorder_cycle_days", getattr(row, "reorder_cycle_days", 3)))
            bias = store_bias_map.get(store_id, float(getattr(row, "reorder_bias", 1.0)))
            unit_cost = float(prod.get("unit_cost") or prod.get("purchase_price", 0.0))
            selling_price = float(prod.get("selling_price") or prod.get("base_price", 0.0))

            pair_lots = lots_by_pair.get((store_id, sku_id), [])
            active_stock = float(sum(q for _, q in pair_lots))
            cycle_cutoff = net.as_of_date + timedelta(days=cycle_days)
            expiring_in_cycle = float(sum(q for exp_d, q in pair_lots if exp_d <= cycle_cutoff))
            inbound_tf = float(net.inbound_transfer_by_store_sku.get((store_id, sku_id), 0.0))

            cycle_slice = pair_fc.head(max(1, min(len(pair_fc), cycle_days)))
            cycle_p50 = float(cycle_slice["p50_demand"].sum())
            daily_p90_avg = float(pair_fc["p90_demand"].mean())

            demand_posture = net.demand_signals.get((store_id, sku_id), {}).get("posture", "BALANCED_BUFFER")
            no_so_prob = no_repl_prob_map.get((store_id, sku_id), float(row.stockout_probability))

            rep_calc = calculate_replenishment_recommendation(
                store_name=net.store_name(store_id),
                product_name=str(prod["name"]),
                category=str(prod["category"]),
                as_of_date=net.as_of_date,
                current_active_stock=active_stock,
                inbound_transfer_units=inbound_tf,
                expiring_within_cycle_units=expiring_in_cycle,
                cycle_p50_demand=cycle_p50,
                daily_p90_avg=daily_p90_avg,
                shelf_life_days=shelf_life,
                reorder_cycle_days=cycle_days,
                store_reorder_bias=bias,
                no_repl_stockout_prob=no_so_prob,
                policy_stockout_prob=float(row.stockout_probability),
                policy_spoilage_prob=float(row.spoilage_probability),
                unit_cost=unit_cost,
                selling_price=selling_price,
                demand_posture=demand_posture,
            )
            if rep_calc is None:
                continue

            action_type, params, waste_saved, rec_val = rep_calc
            priority_score = (
                abs(params.order_delta_vs_policy) * 1.5
                + float(row.total_risk_exposure) * 0.02
                + params.policy_stockout_prob * 25.0
                + params.policy_spoilage_prob * 25.0
            )
            candidates.append(
                {
                    "candidate_id": f"REP:{store_id}:{sku_id}",
                    "store_id": store_id,
                    "sku_id": sku_id,
                    "action_type": action_type,
                    "params": params,
                    "waste_saved": waste_saved,
                    "rec_val": rec_val,
                    "priority_score": priority_score,
                }
            )

        candidates.sort(key=lambda c: (-c["priority_score"], c["store_id"], c["sku_id"]))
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
            agent_title="Replenishment Advisory Agent",
            as_of_date=net.as_of_date,
            prompt_candidates=prompt_items,
        )

        recommendations: list[AgentRecommendation] = []
        for c in selected:
            p = c["params"]
            fallback_summary = (
                f"{p.store_name} — {p.product_name}: {c['action_type'].replace('_', ' ').title()} "
                f"({p.recommended_order_qty:.0f}u vs policy {p.baseline_policy_order_qty:.0f}u)"
            )
            fallback_rationale = (
                f"Active stock is {p.current_active_stock:.0f}u (+{p.inbound_transfer_units:.0f}u inbound transfer, "
                f"{p.expiring_within_cycle_units:.0f}u expiring within {p.reorder_cycle_days}d cycle; store bias "
                f"{p.store_reorder_bias:.2f}). Policy replenishment cuts 7-day stockout risk from "
                f"{p.no_repl_stockout_prob:.1%} to {p.policy_stockout_prob:.1%} with {p.policy_spoilage_prob:.1%} "
                f"spoilage probability. Recommended order of {p.recommended_order_qty:.0f} units "
                f"(shelf-life cap {p.shelf_life_order_ceiling:.0f}u, arriving {p.arrival_date}, expiry "
                f"{p.expected_lot_expiry_date}) awaits human review."
            )
            rec = build_validated_recommendation(
                net_ctx=net,
                role=self.role,
                store_id=c["store_id"],
                sku_id=c["sku_id"],
                batch_id="ALL",
                action_type=c["action_type"],
                parameters=p.model_dump(),
                expected_waste_reduction_units=c["waste_saved"],
                expected_recovery_value=c["rec_val"],
                fallback_summary=fallback_summary,
                fallback_rationale=fallback_rationale,
                fallback_confidence=0.84,
                llm_explanation=explanations.get(c["candidate_id"]),
            )
            recommendations.append(rec)

        return recommendations
