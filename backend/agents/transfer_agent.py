"""Mysuru Inter-Store Transfer Agent matching near-expiry donor surplus to deficit stores."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from agents.base import AgentContext, AgentRecommendation, AgentRole, BaseAgent
from agents.gemini_client import GeminiClient
from agents.prompts import TRANSFER_SYSTEM_PROMPT
from agents.validators import build_validated_recommendation, calculate_transfer_economics


class TransferAgent(BaseAgent):
    """Proposes human-supervised inter-store transfers across the 6 Mysuru stores."""

    def __init__(self, gemini_client: GeminiClient, max_recommendations: int = 12) -> None:
        super().__init__(gemini_client)
        self.max_recommendations = max_recommendations

    @property
    def role(self) -> AgentRole:
        return AgentRole.TRANSFER

    @property
    def system_prompt(self) -> str:
        return TRANSFER_SYSTEM_PROMPT

    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        net = self._require_network_context(context)
        if net.active_lots_df.empty or net.forecasts_df.empty:
            return []

        scope_store = context.store_id or net.scope_store_id

        # Daily P50 forecasts per (store_id, sku_id)
        p50_map: dict[tuple[str, str], list[float]] = {}
        sorted_fc = net.forecasts_df.sort_values(["store_id", "sku_id", "forecast_date"])
        for (st_id, sk_id), grp in sorted_fc.groupby(["store_id", "sku_id"], sort=False):
            p50_map[(str(st_id), str(sk_id))] = [float(x) for x in grp["p50_demand"].tolist()]

        # Current active stock per (store_id, sku_id)
        stock_by_pair: dict[tuple[str, str], float] = {
            (str(st), str(sk)): float(qty)
            for (st, sk), qty in net.active_lots_df.groupby(["store_id", "sku_id"])["observed_remaining_qty"].sum().items()
        }

        # Policy unmet demand lookup
        unmet_map: dict[tuple[str, str], float] = {}
        if not net.policy_risk_df.empty:
            for r in net.policy_risk_df.itertuples(index=False):
                unmet_map[(str(r.store_id), str(r.sku_id))] = float(r.expected_unmet_demand)

        all_store_ids = sorted(net.stores_df["store_id"].astype(str).unique().tolist())
        lots_sorted = net.active_lots_df.sort_values(["sku_id", "expiry_date", "batch_id"])

        candidates: list[dict[str, Any]] = []
        used_batch_qty: dict[str, float] = {}
        filled_receiver_need: dict[tuple[str, str], float] = {}

        for sku_id, sku_lots in lots_sorted.groupby("sku_id", sort=False):
            sku_str = str(sku_id)
            prod = net.product_row(sku_str)
            unit_cost = float(prod.get("unit_cost") or prod.get("purchase_price", 0.0))
            selling_price = float(prod.get("selling_price") or prod.get("base_price", 0.0))
            temp_zone = str(prod.get("storage_temp_zone", "chilled"))

            # Evaluate candidate donor lots with >= 2 days to expiry
            for lot in sku_lots.itertuples(index=False):
                batch_id = str(lot.batch_id)
                donor_store = str(lot.store_id)
                batch_qty = float(lot.observed_remaining_qty) - used_batch_qty.get(batch_id, 0.0)
                if batch_qty < 2.0:
                    continue

                exp_val = lot.expiry_date
                exp_date = exp_val if isinstance(exp_val, date) else pd.to_datetime(exp_val).date()
                days_to_exp = int((exp_date - net.as_of_date).days)
                if days_to_exp < 2:
                    continue

                # Determine donor transferable surplus:
                # Donor keeps at least 1.15 days of its own P50 demand protected locally,
                # or offers FEFO-projected unsold units before expiry.
                donor_daily = p50_map.get((donor_store, sku_str), [0.0] * 7)
                donor_day1_p50 = donor_daily[0] if donor_daily else 0.0
                donor_remaining_total = (
                    stock_by_pair.get((donor_store, sku_str), 0.0)
                    - sum(
                        used_batch_qty.get(str(r.batch_id), 0.0)
                        for r in sku_lots[sku_lots["store_id"] == donor_store].itertuples(index=False)
                    )
                )
                rebalance_surplus = max(0.0, donor_remaining_total - donor_day1_p50 * 1.15)

                triage_info = net.freshness_triage.get(batch_id)
                triage_unsold = (
                    max(0.0, float(triage_info["projected_unsold_units"]) - used_batch_qty.get(batch_id, 0.0))
                    if triage_info is not None
                    else 0.0
                )
                donor_surplus = min(batch_qty, max(triage_unsold, rebalance_surplus))

                if donor_surplus < 2.0:
                    continue

                # Find best receiver store in Mysuru with genuine short-term stock deficit
                best_match: tuple[Any, float, float, str] | None = None
                for recv_store in all_store_ids:
                    if recv_store == donor_store:
                        continue
                    if scope_store and donor_store != scope_store and recv_store != scope_store:
                        continue

                    recv_daily = p50_map.get((recv_store, sku_str), [0.0] * 7)
                    recv_day1_p50 = recv_daily[0] if recv_daily else 0.0
                    end_idx = min(len(recv_daily), max(1, days_to_exp - 1))
                    recv_demand_before_exp = float(sum(recv_daily[:end_idx])) if recv_daily else 0.0
                    recv_stock = stock_by_pair.get((recv_store, sku_str), 0.0) + filled_receiver_need.get((recv_store, sku_str), 0.0)

                    # Receiver is eligible only if it has < 0.90 days of P50 stock or positive MC unmet demand
                    immediate_day1_deficit = max(0.0, recv_day1_p50 - recv_stock)
                    mc_unmet = max(0.0, unmet_map.get((recv_store, sku_str), 0.0) - filled_receiver_need.get((recv_store, sku_str), 0.0))
                    effective_receiver_need = max(immediate_day1_deficit, mc_unmet if recv_stock < recv_day1_p50 * 0.90 else 0.0)

                    if effective_receiver_need < 2.0:
                        continue

                    calc = calculate_transfer_economics(
                        product_name=str(prod["name"]),
                        category=str(prod["category"]),
                        source_store_id=donor_store,
                        source_store_name=net.store_name(donor_store),
                        source_batch_id=batch_id,
                        source_batch_qty=batch_qty,
                        source_surplus_units=donor_surplus,
                        target_store_id=recv_store,
                        target_store_name=net.store_name(recv_store),
                        receiver_unmet_demand=effective_receiver_need,
                        receiver_demand_before_expiry=max(effective_receiver_need, recv_demand_before_exp),
                        batch_expiry_date=exp_date,
                        as_of_date=net.as_of_date,
                        storage_temp_zone=temp_zone,
                        unit_cost=unit_cost,
                        selling_price=selling_price,
                    )
                    if calc is None:
                        continue
                    params, tf_qty, net_rec = calc
                    if best_match is None or net_rec > best_match[2]:
                        best_match = (params, tf_qty, net_rec, recv_store)

                if best_match is not None:
                    params, tf_qty, net_rec, recv_store = best_match
                    used_batch_qty[batch_id] = used_batch_qty.get(batch_id, 0.0) + tf_qty
                    filled_receiver_need[(recv_store, sku_str)] = filled_receiver_need.get((recv_store, sku_str), 0.0) + tf_qty
                    candidates.append(
                        {
                            "candidate_id": f"TRF:{batch_id}:{recv_store}",
                            "store_id": donor_store,
                            "sku_id": sku_str,
                            "batch_id": batch_id,
                            "target_store_id": recv_store,
                            "params": params,
                            "transfer_qty": tf_qty,
                            "net_recovery": net_rec,
                        }
                    )

        candidates.sort(key=lambda c: (-c["net_recovery"], c["batch_id"]))
        selected = candidates[: self.max_recommendations]
        if not selected:
            return []

        # Register outbound/inbound reservations only for selected recommendations
        for c in selected:
            b_id = c["batch_id"]
            net.outbound_transfer_by_batch[b_id] = net.outbound_transfer_by_batch.get(b_id, 0.0) + c["transfer_qty"]
            key = (c["target_store_id"], c["sku_id"])
            net.inbound_transfer_by_store_sku[key] = net.inbound_transfer_by_store_sku.get(key, 0.0) + c["transfer_qty"]

        prompt_items = [
            {
                "candidate_id": c["candidate_id"],
                "action_type": "INTER_STORE_TRANSFER",
                **c["params"].model_dump(),
            }
            for c in selected
        ]
        explanations = self._request_gemini_explanations(
            agent_title="Mysuru Inter-Store Transfer Agent",
            as_of_date=net.as_of_date,
            prompt_candidates=prompt_items,
        )

        recommendations: list[AgentRecommendation] = []
        for c in selected:
            p = c["params"]
            fallback_summary = (
                f"Transfer {p.transfer_qty:.0f}u {p.product_name} ({p.source_batch_id}) "
                f"{p.source_store_name} → {p.target_store_name} (Net ₹{p.net_network_recovery_inr:,.0f})"
            )
            fallback_rationale = (
                f"{p.source_store_name} holds {p.source_batch_qty_on_hand:.0f} units in batch "
                f"{p.source_batch_id} expiring {p.batch_expiry_date} ({p.days_to_expiry_now}d now, "
                f"{p.days_to_expiry_on_arrival}d upon arrival), while {p.target_store_name} faces "
                f"{p.receiver_expected_unmet_demand:.1f} units of projected short-term demand gap. "
                f"Transferring {p.transfer_qty:.0f} units ({p.storage_temp_zone} logistics ₹{p.total_transfer_cost_inr:,.2f}) "
                f"yields ₹{p.net_network_recovery_inr:,.2f} net value recovery pending human approval."
            )
            rec = build_validated_recommendation(
                net_ctx=net,
                role=self.role,
                store_id=c["store_id"],
                sku_id=c["sku_id"],
                batch_id=c["batch_id"],
                action_type="INTER_STORE_TRANSFER",
                parameters=p.model_dump(),
                expected_waste_reduction_units=c["transfer_qty"],
                expected_recovery_value=c["net_recovery"],
                fallback_summary=fallback_summary,
                fallback_rationale=fallback_rationale,
                fallback_confidence=0.84,
                llm_explanation=explanations.get(c["candidate_id"]),
                extra_id_key=c["target_store_id"],
            )
            recommendations.append(rec)

        return recommendations
