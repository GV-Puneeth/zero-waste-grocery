"""Monte Carlo simulation orchestrator for the Zero-Waste Grocery risk engine.

Supports fair, common-random-numbers comparison between:
  1. `no_replenishment`: Current active observed lots only (no future deliveries).
  2. `policy_replenishment`: Current active observed lots + hypothetical policy-based
     replenishment deliveries derived from LightGBM P50 forecasts, product
     `reorder_cycle_days` & `shelf_life_days`, and store `reorder_bias`.

Determinism & Fair Scenario Comparison
--------------------------------------
* Each `(store_id, sku_id)` pair derives its RNG seed via `SHA-256` over
  `"{base_seed}:{store_id}:{sku_id}"`, avoiding Python's process-salted `hash()`.
* In paired comparisons (`simulate_pair_comparison` / `simulate_all_comparisons`),
  the `(n_simulations, horizon_days)` demand matrix is sampled ONCE and shared
  identically across both scenarios, eliminating Monte Carlo sampling noise from
  scenario deltas.
* Ground-truth datasets/columns are strictly forbidden and rejected at runtime.
"""

from __future__ import annotations

import datetime
import hashlib
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from forecasting.preprocessing import assert_no_ground_truth_columns
from risk_engine.distributions import QuantileDemandDistribution
from risk_engine.inventory_simulator import SimulationOutput, simulate_fefo_inventory
from risk_engine.replenishment_policy import (
    PolicyReplenishmentPlan,
    ReplenishmentPolicyConfig,
    build_no_replenishment_plan,
    build_policy_replenishment_plan,
)
from risk_engine.risk_metrics import compute_risk_metrics

SCENARIO_NO_REPLENISHMENT = "no_replenishment"
SCENARIO_POLICY_REPLENISHMENT = "policy_replenishment"


def deterministic_pair_seed(base_seed: int, store_id: str, sku_id: str) -> int:
    """Derive a cross-process deterministic 32-bit seed for `(base_seed, store_id, sku_id)`."""
    payload = f"{int(base_seed)}:{store_id}:{sku_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


@dataclass(frozen=True)
class MonteCarloConfig:
    """Configuration for the Monte Carlo simulation engine."""

    n_simulations: int = 1_000
    seed: int = 42
    horizon_days: int = 7
    policy_config: ReplenishmentPolicyConfig = ReplenishmentPolicyConfig()


class SimulationResult(NamedTuple):
    """Full simulation result for one store × product × scenario."""

    store_id: str
    sku_id: str
    sim_output: SimulationOutput
    metrics: dict[str, Any]
    forecast_rows: pd.DataFrame
    scenario: str = SCENARIO_NO_REPLENISHMENT
    replenishment_plan: PolicyReplenishmentPlan | None = None
    demand_matrix: np.ndarray | None = None


class PairScenarioComparison(NamedTuple):
    """Paired simulation results comparing No-Replenishment vs Policy-Based Replenishment."""

    store_id: str
    sku_id: str
    demand_matrix: np.ndarray
    no_replenishment: SimulationResult
    policy_replenishment: SimulationResult
    comparison_metrics: dict[str, Any]


class MonteCarloSimulator:
    """Orchestrates deterministic Monte Carlo demand and FEFO inventory simulations."""

    def __init__(self, config: MonteCarloConfig | None = None) -> None:
        self.config = config or MonteCarloConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sample_demand_matrix(
        self,
        store_id: str,
        sku_id: str,
        forecasts_df: pd.DataFrame,
    ) -> np.ndarray:
        """Sample a reproducible `(n_simulations, horizon_days)` demand matrix for `(store_id, sku_id)`."""
        assert_no_ground_truth_columns(forecasts_df, "forecasts_df")
        rng = self._make_rng(store_id, sku_id)
        pair_forecasts = forecasts_df.sort_values("forecast_date").reset_index(drop=True)
        return self._build_demand_matrix(pair_forecasts, rng)

    def simulate_pair(
        self,
        store_id: str,
        sku_id: str,
        forecasts_df: pd.DataFrame,
        lots_df: pd.DataFrame,
        product_meta: dict[str, Any],
        store_meta: dict[str, Any] | None = None,
        scenario: str = SCENARIO_NO_REPLENISHMENT,
        demand_matrix: np.ndarray | None = None,
    ) -> SimulationResult:
        """Simulate demand scenarios and FEFO inventory for one `(store_id, sku_id)` pair."""
        assert_no_ground_truth_columns(forecasts_df, "forecasts_df")
        if not lots_df.empty:
            assert_no_ground_truth_columns(lots_df, "lots_df")

        pair_forecasts = forecasts_df.sort_values("forecast_date").reset_index(drop=True)
        horizon_start = self._extract_horizon_start(pair_forecasts)

        if demand_matrix is None:
            rng = self._make_rng(store_id, sku_id)
            sampled_demands = self._build_demand_matrix(pair_forecasts, rng)
        else:
            sampled_demands = np.asarray(demand_matrix, dtype=np.float64)

        lots = self._prepare_lots(lots_df)
        last_received_date = self._extract_last_received_date(lots_df)

        shelf_life_days = int(product_meta.get("shelf_life_days", 5))
        reorder_cycle_days = int(product_meta.get("reorder_cycle_days", 3))
        reorder_bias = float((store_meta or {}).get("reorder_bias", 1.0))

        if scenario == SCENARIO_POLICY_REPLENISHMENT:
            plan = build_policy_replenishment_plan(
                p50_forecasts=pair_forecasts["p50_demand"].to_numpy(dtype=np.float64),
                lots=lots,
                horizon_start=horizon_start,
                shelf_life_days=shelf_life_days,
                reorder_cycle_days=reorder_cycle_days,
                reorder_bias=reorder_bias,
                last_received_date=last_received_date,
                config=self.config.policy_config,
            )
            scheduled_receipts = plan.scheduled_receipts
        elif scenario == SCENARIO_NO_REPLENISHMENT:
            plan = build_no_replenishment_plan(
                reorder_cycle_days=reorder_cycle_days,
                reorder_bias=reorder_bias,
            )
            scheduled_receipts = None
        else:
            raise ValueError(f"Unsupported replenishment scenario: {scenario!r}")

        sim_output = simulate_fefo_inventory(
            lots=lots,
            daily_demands=sampled_demands,
            horizon_start=horizon_start,
            scheduled_receipts=scheduled_receipts,
        )

        unit_cost = float(product_meta.get("unit_cost") or product_meta.get("purchase_price", 0.0))
        selling_price = float(product_meta.get("selling_price", 0.0))
        p50_total_7d = float(pair_forecasts["p50_demand"].sum())
        lots_for_metrics = self._normalise_lots_df(lots_df)

        metrics = compute_risk_metrics(
            sim_output=sim_output,
            unit_cost=unit_cost,
            selling_price=selling_price,
            p50_total_7d=p50_total_7d,
            lots_df=lots_for_metrics,
            horizon_start=horizon_start,
        )
        metrics["scenario"] = scenario
        metrics["reorder_cycle_days"] = plan.reorder_cycle_days
        metrics["reorder_bias"] = plan.reorder_bias
        metrics["scheduled_receipt_units"] = plan.total_ordered_units
        metrics["replenishment_deliveries"] = plan.delivery_count

        return SimulationResult(
            store_id=store_id,
            sku_id=sku_id,
            sim_output=sim_output,
            metrics=metrics,
            forecast_rows=pair_forecasts,
            scenario=scenario,
            replenishment_plan=plan,
            demand_matrix=sampled_demands,
        )

    def simulate_pair_comparison(
        self,
        store_id: str,
        sku_id: str,
        forecasts_df: pd.DataFrame,
        lots_df: pd.DataFrame,
        product_meta: dict[str, Any],
        store_meta: dict[str, Any] | None = None,
    ) -> PairScenarioComparison:
        """Compare No-Replenishment and Policy-Based Replenishment on IDENTICAL demand samples."""
        shared_demands = self.sample_demand_matrix(store_id, sku_id, forecasts_df)
        shared_demands.setflags(write=False)

        no_repl_res = self.simulate_pair(
            store_id=store_id,
            sku_id=sku_id,
            forecasts_df=forecasts_df,
            lots_df=lots_df,
            product_meta=product_meta,
            store_meta=store_meta,
            scenario=SCENARIO_NO_REPLENISHMENT,
            demand_matrix=shared_demands,
        )
        policy_res = self.simulate_pair(
            store_id=store_id,
            sku_id=sku_id,
            forecasts_df=forecasts_df,
            lots_df=lots_df,
            product_meta=product_meta,
            store_meta=store_meta,
            scenario=SCENARIO_POLICY_REPLENISHMENT,
            demand_matrix=shared_demands,
        )

        m_no = no_repl_res.metrics
        m_pol = policy_res.metrics
        comparison_metrics = {
            "reorder_cycle_days": m_pol["reorder_cycle_days"],
            "reorder_bias": m_pol["reorder_bias"],
            "scheduled_receipt_units": m_pol["scheduled_receipt_units"],
            "replenishment_deliveries": m_pol["replenishment_deliveries"],
            "no_repl_stockout_prob": m_no["stockout_probability"],
            "policy_stockout_prob": m_pol["stockout_probability"],
            "stockout_prob_reduction": m_no["stockout_probability"] - m_pol["stockout_probability"],
            "no_repl_spoilage_prob": m_no["spoilage_probability"],
            "policy_spoilage_prob": m_pol["spoilage_probability"],
            "spoilage_prob_delta": m_pol["spoilage_probability"] - m_no["spoilage_probability"],
            "no_repl_unmet_demand": m_no["expected_unmet_demand"],
            "policy_unmet_demand": m_pol["expected_unmet_demand"],
            "unmet_demand_reduction": m_no["expected_unmet_demand"] - m_pol["expected_unmet_demand"],
            "no_repl_waste_units": m_no["expected_waste_units"],
            "policy_waste_units": m_pol["expected_waste_units"],
            "waste_units_delta": m_pol["expected_waste_units"] - m_no["expected_waste_units"],
            "no_repl_spoilage_cost": m_no["expected_spoilage_cost"],
            "policy_spoilage_cost": m_pol["expected_spoilage_cost"],
            "spoilage_cost_delta": m_pol["expected_spoilage_cost"] - m_no["expected_spoilage_cost"],
            "no_repl_lost_revenue": m_no["expected_lost_revenue"],
            "policy_lost_revenue": m_pol["expected_lost_revenue"],
            "lost_revenue_saved": m_no["expected_lost_revenue"] - m_pol["expected_lost_revenue"],
            "no_repl_total_exposure": m_no["total_risk_exposure"],
            "policy_total_exposure": m_pol["total_risk_exposure"],
            "net_exposure_reduction": m_no["total_risk_exposure"] - m_pol["total_risk_exposure"],
        }

        return PairScenarioComparison(
            store_id=store_id,
            sku_id=sku_id,
            demand_matrix=shared_demands,
            no_replenishment=no_repl_res,
            policy_replenishment=policy_res,
            comparison_metrics=comparison_metrics,
        )

    def simulate_all(
        self,
        forecasts_df: pd.DataFrame,
        inventory_lots_df: pd.DataFrame,
        products_df: pd.DataFrame,
        stores_df: pd.DataFrame,
        scenario: str = SCENARIO_POLICY_REPLENISHMENT,
    ) -> dict[tuple[str, str], SimulationResult]:
        """Simulate all `(store_id, sku_id)` pairs under the specified scenario."""
        comparisons = self.simulate_all_comparisons(
            forecasts_df=forecasts_df,
            inventory_lots_df=inventory_lots_df,
            products_df=products_df,
            stores_df=stores_df,
        )
        if scenario == SCENARIO_POLICY_REPLENISHMENT:
            return {pair: comp.policy_replenishment for pair, comp in comparisons.items()}
        if scenario == SCENARIO_NO_REPLENISHMENT:
            return {pair: comp.no_replenishment for pair, comp in comparisons.items()}
        raise ValueError(f"Unsupported replenishment scenario: {scenario!r}")

    def simulate_all_comparisons(
        self,
        forecasts_df: pd.DataFrame,
        inventory_lots_df: pd.DataFrame,
        products_df: pd.DataFrame,
        stores_df: pd.DataFrame,
    ) -> dict[tuple[str, str], PairScenarioComparison]:
        """Simulate paired No-Replenishment and Policy-Replenishment scenarios for all pairs."""
        assert_no_ground_truth_columns(forecasts_df, "forecasts_df")
        assert_no_ground_truth_columns(products_df, "products_df")
        assert_no_ground_truth_columns(stores_df, "stores_df")
        if not inventory_lots_df.empty:
            assert_no_ground_truth_columns(inventory_lots_df, "inventory_lots_df")

        product_meta_map = self._build_product_meta(products_df)
        store_meta_map = self._build_store_meta(stores_df)

        results: dict[tuple[str, str], PairScenarioComparison] = {}
        pairs = (
            forecasts_df[["store_id", "sku_id"]]
            .drop_duplicates()
            .sort_values(["store_id", "sku_id"])
            .itertuples(index=False, name=None)
        )

        for store_id, sku_id in pairs:
            pair_fc = forecasts_df[
                (forecasts_df["store_id"] == store_id) & (forecasts_df["sku_id"] == sku_id)
            ].copy()
            if pair_fc.empty:
                continue

            if not inventory_lots_df.empty:
                pair_lots = inventory_lots_df[
                    (inventory_lots_df["store_id"] == store_id)
                    & (inventory_lots_df["sku_id"] == sku_id)
                ].copy()
            else:
                pair_lots = pd.DataFrame()

            results[(store_id, sku_id)] = self.simulate_pair_comparison(
                store_id=store_id,
                sku_id=sku_id,
                forecasts_df=pair_fc,
                lots_df=pair_lots,
                product_meta=product_meta_map.get(sku_id, {}),
                store_meta=store_meta_map.get(store_id, {}),
            )

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_rng(self, store_id: str, sku_id: str) -> np.random.Generator:
        """Return a deterministic RNG seeded via SHA-256 per `(store_id, sku_id)` pair."""
        pair_seed = deterministic_pair_seed(self.config.seed, store_id, sku_id)
        return np.random.default_rng(pair_seed)

    @staticmethod
    def _extract_horizon_start(pair_forecasts: pd.DataFrame) -> datetime.date:
        raw = pair_forecasts["forecast_date"].iloc[0]
        if isinstance(raw, str):
            return datetime.date.fromisoformat(raw)
        if isinstance(raw, pd.Timestamp):
            return raw.date()
        if isinstance(raw, datetime.datetime):
            return raw.date()
        return raw

    def _build_demand_matrix(
        self, pair_forecasts: pd.DataFrame, rng: np.random.Generator
    ) -> np.ndarray:
        """Build demand scenarios matrix `(n_simulations, n_days)` from quantile forecast rows."""
        n_days = len(pair_forecasts)
        n_sims = self.config.n_simulations
        matrix = np.zeros((n_sims, n_days), dtype=np.float64)

        for day_idx, row in enumerate(pair_forecasts.itertuples(index=False)):
            dist = QuantileDemandDistribution(
                p10=float(row.p10_demand),
                p50=float(row.p50_demand),
                p90=float(row.p90_demand),
            )
            matrix[:, day_idx] = dist.sample(n_sims, rng)

        return matrix

    @staticmethod
    def _prepare_lots(lots_df: pd.DataFrame) -> list[dict[str, Any]]:
        """Convert observed lots DataFrame to FEFO-sorted `list[dict]`."""
        if lots_df.empty:
            return []

        qty_col = "qty" if "qty" in lots_df.columns else "observed_remaining_qty"
        result: list[dict[str, Any]] = []
        for row in lots_df.itertuples(index=False):
            qty = float(getattr(row, qty_col, 0))
            if qty <= 0:
                continue
            raw_expiry = row.expiry_date
            if isinstance(raw_expiry, str):
                expiry = datetime.date.fromisoformat(raw_expiry)
            elif isinstance(raw_expiry, pd.Timestamp):
                expiry = raw_expiry.date()
            elif isinstance(raw_expiry, datetime.datetime):
                expiry = raw_expiry.date()
            else:
                expiry = raw_expiry
            result.append({"expiry_date": expiry, "qty": qty})

        return sorted(result, key=lambda x: x["expiry_date"])

    @staticmethod
    def _extract_last_received_date(lots_df: pd.DataFrame) -> datetime.date | None:
        """Extract latest observed `received_date` from active lots, if available."""
        if lots_df.empty or "received_date" not in lots_df.columns:
            return None
        valid = pd.to_datetime(lots_df["received_date"], errors="coerce").dropna()
        if valid.empty:
            return None
        return valid.max().date()

    @staticmethod
    def _normalise_lots_df(lots_df: pd.DataFrame) -> pd.DataFrame:
        if lots_df.empty:
            return lots_df.copy()
        df = lots_df.copy()
        if "qty" not in df.columns and "observed_remaining_qty" in df.columns:
            df["qty"] = df["observed_remaining_qty"]
        return df

    @staticmethod
    def _build_product_meta(products_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Build `sku_id -> {unit_cost, selling_price, shelf_life_days, reorder_cycle_days}`."""
        meta: dict[str, dict[str, Any]] = {}
        for row in products_df.itertuples(index=False):
            sku = str(row.sku_id)
            unit_cost = getattr(row, "unit_cost", None) or getattr(row, "purchase_price", 0.0)
            selling_price = getattr(row, "selling_price", None) or getattr(row, "base_price", 0.0)
            shelf_life_days = getattr(row, "shelf_life_days", 5)
            reorder_cycle_days = getattr(row, "reorder_cycle_days", 3)
            meta[sku] = {
                "unit_cost": float(unit_cost),
                "selling_price": float(selling_price),
                "shelf_life_days": int(shelf_life_days),
                "reorder_cycle_days": int(reorder_cycle_days),
            }
        return meta

    @staticmethod
    def _build_store_meta(stores_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Build `store_id -> {reorder_bias, demand_multiplier}`."""
        meta: dict[str, dict[str, Any]] = {}
        for row in stores_df.itertuples(index=False):
            store_id = str(row.store_id)
            reorder_bias = getattr(row, "reorder_bias", 1.0)
            demand_mult = getattr(row, "demand_multiplier", 1.0)
            meta[store_id] = {
                "reorder_bias": float(reorder_bias),
                "demand_multiplier": float(demand_mult),
            }
        return meta
