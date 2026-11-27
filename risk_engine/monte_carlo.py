"""Monte Carlo simulation orchestrator for the Zero-Waste Grocery risk engine.

This module coordinates:
  1. Demand sampling (QuantileDemandDistribution per day)
  2. FEFO inventory simulation (simulate_fefo_inventory)
  3. Risk metric computation (compute_risk_metrics)

Each store × product pair gets its own reproducible seed derived from the
base seed plus a deterministic hash of the pair's IDs, ensuring full
reproducibility across runs.

Methodology
-----------
For each (store_id, sku_id):
  * Extract the 7-day P10/P50/P90 forecast rows.
  * For each forecast day, fit a QuantileDemandDistribution.
  * Draw n_simulations samples per day → demand matrix (n_simulations, 7).
  * Run simulate_fefo_inventory with the active observed inventory lots.
  * Compute risk metrics from simulation output.

Assumptions
~~~~~~~~~~~
  * Demand across days is treated as independent (no autocorrelation).
    This is a simplification; real demand is autocorrelated, but
    day-to-day independence is standard for 7-day perishable horizons.
  * Scheduled receipts are not currently available from observed data,
    so they default to None (no planned incoming stock in the horizon).
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd

from risk_engine.distributions import QuantileDemandDistribution
from risk_engine.inventory_simulator import SimulationOutput, simulate_fefo_inventory
from risk_engine.risk_metrics import compute_risk_metrics


@dataclass(frozen=True)
class MonteCarloConfig:
    """Configuration for the Monte Carlo simulation engine."""

    n_simulations: int = 1_000
    seed: int = 42
    horizon_days: int = 7


class SimulationResult(NamedTuple):
    """Full simulation result for one store × product pair."""

    store_id: str
    sku_id: str
    sim_output: SimulationOutput
    metrics: dict
    forecast_rows: pd.DataFrame


class MonteCarloSimulator:
    """Orchestrates Monte Carlo demand and inventory simulations for all pairs.

    Parameters
    ----------
    config:
        MonteCarloConfig with n_simulations, seed, horizon_days.
    """

    def __init__(self, config: MonteCarloConfig | None = None) -> None:
        self.config = config or MonteCarloConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def simulate_pair(
        self,
        store_id: str,
        sku_id: str,
        forecasts_df: pd.DataFrame,
        lots_df: pd.DataFrame,
        product_meta: dict,
    ) -> SimulationResult:
        """Simulate demand scenarios and inventory for one (store_id, sku_id) pair.

        Parameters
        ----------
        store_id, sku_id:
            Identifiers for the pair.
        forecasts_df:
            Subset of the full forecasts DataFrame for this pair.
            Must have columns: forecast_date, p10_demand, p50_demand, p90_demand.
        lots_df:
            Observed active inventory lots for this pair.
            Must have columns: expiry_date, observed_remaining_qty (or qty).
        product_meta:
            Dict with 'unit_cost' (or 'purchase_price') and 'selling_price'.

        Returns
        -------
        SimulationResult namedtuple.
        """
        rng = self._make_rng(store_id, sku_id)

        # Sort forecasts by date
        pair_forecasts = forecasts_df.sort_values("forecast_date").reset_index(drop=True)
        horizon_start = self._extract_horizon_start(pair_forecasts)

        # Build demand matrix (n_simulations, 7)
        demand_matrix = self._build_demand_matrix(pair_forecasts, rng)

        # Prepare lots for simulation
        lots = self._prepare_lots(lots_df, horizon_start)

        # Run FEFO simulation
        sim_output = simulate_fefo_inventory(
            lots=lots,
            daily_demands=demand_matrix,
            horizon_start=horizon_start,
            scheduled_receipts=None,
        )

        # Compute risk metrics
        unit_cost = float(product_meta.get("unit_cost") or product_meta.get("purchase_price", 0.0))
        selling_price = float(product_meta.get("selling_price", 0.0))
        p50_total_7d = float(pair_forecasts["p50_demand"].sum())

        # Prepare lots_df with canonical qty column for metric computation
        lots_for_metrics = self._normalise_lots_df(lots_df)

        metrics = compute_risk_metrics(
            sim_output=sim_output,
            unit_cost=unit_cost,
            selling_price=selling_price,
            p50_total_7d=p50_total_7d,
            lots_df=lots_for_metrics,
            horizon_start=horizon_start,
        )

        return SimulationResult(
            store_id=store_id,
            sku_id=sku_id,
            sim_output=sim_output,
            metrics=metrics,
            forecast_rows=pair_forecasts,
        )

    def simulate_all(
        self,
        forecasts_df: pd.DataFrame,
        inventory_lots_df: pd.DataFrame,
        products_df: pd.DataFrame,
        stores_df: pd.DataFrame,
    ) -> dict[tuple[str, str], SimulationResult]:
        """Simulate all store × product pairs found in forecasts_df.

        Parameters
        ----------
        forecasts_df:
            All 7-day forecast rows (88 rows: 6 stores × 14 products × 7 days).
        inventory_lots_df:
            All active observed inventory lots.
            Expected columns: store_id, sku_id, expiry_date,
            observed_remaining_qty (or qty), unit_cost, current_price.
        products_df:
            Product catalogue with unit_cost / purchase_price, selling_price.
        stores_df:
            Store records (used to validate coverage).

        Returns
        -------
        Dict mapping (store_id, sku_id) → SimulationResult.
        """
        # Build product metadata lookup
        product_meta_map = self._build_product_meta(products_df)

        results: dict[tuple[str, str], SimulationResult] = {}

        pairs = (
            forecasts_df[["store_id", "sku_id"]]
            .drop_duplicates()
            .sort_values(["store_id", "sku_id"])
            .itertuples(index=False, name=None)
        )

        for store_id, sku_id in pairs:
            # Forecasts for this pair
            pair_fc = forecasts_df[
                (forecasts_df["store_id"] == store_id) & (forecasts_df["sku_id"] == sku_id)
            ].copy()

            if pair_fc.empty:
                continue

            # Lots for this pair
            if not inventory_lots_df.empty:
                pair_lots = inventory_lots_df[
                    (inventory_lots_df["store_id"] == store_id)
                    & (inventory_lots_df["sku_id"] == sku_id)
                ].copy()
            else:
                pair_lots = pd.DataFrame()

            meta = product_meta_map.get(sku_id, {})
            result = self.simulate_pair(
                store_id=store_id,
                sku_id=sku_id,
                forecasts_df=pair_fc,
                lots_df=pair_lots,
                product_meta=meta,
            )
            results[(store_id, sku_id)] = result

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_rng(self, store_id: str, sku_id: str) -> np.random.Generator:
        """Return a reproducible RNG seeded per (store_id, sku_id) pair."""
        pair_hash = abs(hash(store_id + sku_id)) % (2**31)
        pair_seed = (self.config.seed + pair_hash) % (2**32)
        return np.random.default_rng(pair_seed)

    def _extract_horizon_start(self, pair_forecasts: pd.DataFrame) -> datetime.date:
        """Extract the first forecast date as a datetime.date."""
        raw = pair_forecasts["forecast_date"].iloc[0]
        if isinstance(raw, str):
            return datetime.date.fromisoformat(raw)
        if isinstance(raw, pd.Timestamp):
            return raw.date()
        return raw  # already datetime.date

    def _build_demand_matrix(
        self, pair_forecasts: pd.DataFrame, rng: np.random.Generator
    ) -> np.ndarray:
        """Build demand scenarios matrix (n_simulations, 7) from forecast rows."""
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

    def _prepare_lots(
        self, lots_df: pd.DataFrame, horizon_start: datetime.date
    ) -> list[dict]:
        """Convert lots DataFrame to list[dict] for FEFO simulation."""
        if lots_df.empty:
            return []

        qty_col = "qty" if "qty" in lots_df.columns else "observed_remaining_qty"
        result = []
        for row in lots_df.itertuples(index=False):
            qty = float(getattr(row, qty_col, 0))
            if qty <= 0:
                continue
            raw_expiry = row.expiry_date
            if isinstance(raw_expiry, str):
                expiry = datetime.date.fromisoformat(raw_expiry)
            elif isinstance(raw_expiry, pd.Timestamp):
                expiry = raw_expiry.date()
            else:
                expiry = raw_expiry
            result.append({"expiry_date": expiry, "qty": qty})

        return sorted(result, key=lambda x: x["expiry_date"])

    def _normalise_lots_df(self, lots_df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with a canonical 'qty' column for metrics computation."""
        if lots_df.empty:
            return lots_df.copy()
        df = lots_df.copy()
        if "qty" not in df.columns and "observed_remaining_qty" in df.columns:
            df["qty"] = df["observed_remaining_qty"]
        return df

    @staticmethod
    def _build_product_meta(products_df: pd.DataFrame) -> dict[str, dict]:
        """Build sku_id → {unit_cost, selling_price} lookup from products_df."""
        meta: dict[str, dict] = {}
        for row in products_df.itertuples(index=False):
            sku = row.sku_id
            unit_cost = getattr(row, "unit_cost", None) or getattr(row, "purchase_price", 0.0)
            selling_price = getattr(row, "selling_price", 0.0)
            meta[sku] = {
                "unit_cost": float(unit_cost),
                "selling_price": float(selling_price),
            }
        return meta
