"""Demand Intelligence Agent analyzing LightGBM quantile forecasts and observed velocity."""

from __future__ import annotations

from typing import Any

import pandas as pd

from agents.base import AgentContext, AgentRecommendation, AgentRole, BaseAgent
from agents.gemini_client import GeminiClient
from agents.prompts import DEMAND_SYSTEM_PROMPT
from agents.validators import build_validated_recommendation, calculate_demand_advisory


class DemandAgent(BaseAgent):
    """Audits 7-day P10/P50/P90 forecasts vs. observed sales, censoring, and uncertainty."""

    def __init__(self, gemini_client: GeminiClient, max_recommendations: int = 12) -> None:
        super().__init__(gemini_client)
        self.max_recommendations = max_recommendations

    @property
    def role(self) -> AgentRole:
        return AgentRole.DEMAND

    @property
    def system_prompt(self) -> str:
        return DEMAND_SYSTEM_PROMPT

    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        net = self._require_network_context(context)
        if net.forecasts_df.empty:
            return []

        scope_store = context.store_id or net.scope_store_id
        fc_df = net.forecasts_df
        if scope_store:
            fc_df = fc_df[fc_df["store_id"] == scope_store]
        if fc_df.empty:
            return []

        sales_df = net.recent_sales_df.copy()
        if not sales_df.empty:
            sales_df["date_dt"] = pd.to_datetime(sales_df["date"]).dt.date
            cutoff_14d = net.as_of_date - pd.Timedelta(days=13)
            cutoff_7d = net.as_of_date - pd.Timedelta(days=6)
            s14 = (
                sales_df[sales_df["date_dt"] >= cutoff_14d]
                .groupby(["store_id", "sku_id"], as_index=False)["observed_units_sold"]
                .mean()
            )
            s7_so = (
                sales_df[sales_df["date_dt"] >= cutoff_7d]
                .groupby(["store_id", "sku_id"], as_index=False)["stockout_flag"]
                .sum()
            )
            avg14_map = {
                (str(r.store_id), str(r.sku_id)): float(r.observed_units_sold)
                for r in s14.itertuples(index=False)
            }
            so7_map = {
                (str(r.store_id), str(r.sku_id)): int(r.stockout_flag)
                for r in s7_so.itertuples(index=False)
            }
        else:
            avg14_map = {}
            so7_map = {}

        fc_grouped = (
            fc_df.groupby(["store_id", "sku_id"], as_index=False)[
                ["p10_demand", "p50_demand", "p90_demand"]
            ]
            .sum()
            .sort_values(["store_id", "sku_id"])
        )

        candidates: list[dict[str, Any]] = []
        for row in fc_grouped.itertuples(index=False):
            store_id = str(row.store_id)
            sku_id = str(row.sku_id)
            store_name = net.store_name(store_id)
            prod = net.product_row(sku_id)
            recent_avg = avg14_map.get((store_id, sku_id), float(row.p50_demand) / 7.0)
            stockout_days = so7_map.get((store_id, sku_id), 0)

            advisory = calculate_demand_advisory(
                store_name=store_name,
                product_name=str(prod["name"]),
                category=str(prod["category"]),
                p10_7d=float(row.p10_demand),
                p50_7d=float(row.p50_demand),
                p90_7d=float(row.p90_demand),
                recent_14d_avg_daily=recent_avg,
                recent_7d_stockout_days=stockout_days,
            )
            if advisory is None:
                continue

            action_type, params = advisory
            # Share signal with downstream ReplenishmentAgent for all flagged pairs
            net.demand_signals[(store_id, sku_id)] = {
                "action_type": action_type,
                "posture": params.recommended_planning_posture,
                "drivers": list(params.demand_drivers),
            }

            priority_score = (
                abs(params.forecast_vs_recent_ratio - 1.0) * 2.0
                + params.uncertainty_spread_ratio
                + 0.20 * params.recent_7d_stockout_days
            )
            cand_id = f"DEM:{store_id}:{sku_id}"
            candidates.append(
                {
                    "candidate_id": cand_id,
                    "store_id": store_id,
                    "sku_id": sku_id,
                    "action_type": action_type,
                    "params": params,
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
            agent_title="Demand Intelligence Agent",
            as_of_date=net.as_of_date,
            prompt_candidates=prompt_items,
        )

        recommendations: list[AgentRecommendation] = []
        for c in selected:
            p = c["params"]
            fallback_summary = (
                f"{p.store_name} — {p.product_name}: {c['action_type'].replace('_', ' ').title()} "
                f"(7d P50 {p.p50_7d_total:.0f}u, P10–P90 {p.p10_7d_total:.0f}–{p.p90_7d_total:.0f}u)"
            )
            fallback_rationale = (
                f"7-day LightGBM P50 demand is {p.p50_7d_total:.1f} units "
                f"({p.forecast_vs_recent_ratio:.2f}x trailing 14-day observed daily sales of "
                f"{p.recent_14d_observed_avg_daily:.1f}u/day) with uncertainty spread ratio "
                f"{p.uncertainty_spread_ratio:.2f} and {p.recent_7d_stockout_days} recent stockout-censored days. "
                f"Recommended downstream planning posture: {p.recommended_planning_posture}."
            )
            rec = build_validated_recommendation(
                net_ctx=net,
                role=self.role,
                store_id=c["store_id"],
                sku_id=c["sku_id"],
                batch_id="ALL",
                action_type=c["action_type"],
                parameters=p.model_dump(),
                expected_waste_reduction_units=0.0,
                expected_recovery_value=0.0,
                fallback_summary=fallback_summary,
                fallback_rationale=fallback_rationale,
                fallback_confidence=0.82,
                llm_explanation=explanations.get(c["candidate_id"]),
            )
            recommendations.append(rec)

        return recommendations
