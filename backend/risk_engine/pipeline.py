"""End-to-end Monte Carlo risk and replenishment scenario comparison pipeline.

Executes paired Monte Carlo simulations across all 6 Mysuru stores and 14 products:
  1. `no_replenishment`: Current active observed lots only (baseline upper bound on stockouts).
  2. `policy_replenishment`: Current active observed lots + hypothetical policy-based
     replenishment deliveries using LightGBM P50 forecasts, product `reorder_cycle_days`
     and `shelf_life_days`, and store `reorder_bias`.

Both scenarios are evaluated on IDENTICAL Monte Carlo demand samples seeded
deterministically via SHA-256. Strictly observed operational inputs are used;
isolated evaluation tables are never accessed.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from config.settings import get_settings
from database.db import (
    get_database,
    initialize_database,
    load_all_active_inventory_lots,
    load_latest_forecasts_df,
    load_products_df,
    load_stores_df,
    save_risk_assessments,
    save_scenario_comparisons,
)
from forecasting.preprocessing import assert_no_ground_truth_columns
from risk_engine.monte_carlo import (
    SCENARIO_NO_REPLENISHMENT,
    SCENARIO_POLICY_REPLENISHMENT,
    MonteCarloConfig,
    MonteCarloSimulator,
    SimulationResult,
)
from risk_engine.risk_classifier import (
    MCRiskThresholds,
    RiskAssessmentRecord,
    classify_mc_risk,
)

logger = logging.getLogger(__name__)

_RISK_CSV_FILENAME = "latest_risk_assessment.csv"
_NO_REPL_CSV_FILENAME = "no_replenishment_risk_assessment.csv"
_POLICY_CSV_FILENAME = "policy_replenishment_risk_assessment.csv"
_COMPARISON_CSV_FILENAME = "scenario_comparison.csv"


class ScenarioComparisonBundle(NamedTuple):
    """Structured output containing both scenario assessments and their paired comparison."""

    run_id: str
    no_replenishment_df: pd.DataFrame
    policy_replenishment_df: pd.DataFrame
    all_scenarios_df: pd.DataFrame
    comparison_df: pd.DataFrame


def _build_record(
    run_id: str,
    store_id: str,
    store_name: str,
    sku_id: str,
    product_name: str,
    category: str,
    horizon_days: int,
    sim_result: SimulationResult,
    thresholds: MCRiskThresholds,
    n_simulations: int,
    model_version: str,
    simulated_at: datetime.datetime,
) -> RiskAssessmentRecord:
    metrics = sim_result.metrics
    risk_cat = classify_mc_risk(
        stockout_probability=metrics["stockout_probability"],
        spoilage_probability=metrics["spoilage_probability"],
        thresholds=thresholds,
    )
    return RiskAssessmentRecord(
        run_id=run_id,
        scenario=sim_result.scenario,
        store_id=store_id,
        store_name=store_name,
        sku_id=sku_id,
        product_name=product_name,
        category=category,
        horizon_days=horizon_days,
        reorder_cycle_days=int(metrics.get("reorder_cycle_days", 3)),
        reorder_bias=float(metrics.get("reorder_bias", 1.0)),
        scheduled_receipt_units=float(metrics.get("scheduled_receipt_units", 0.0)),
        replenishment_deliveries=int(metrics.get("replenishment_deliveries", 0)),
        stockout_probability=metrics["stockout_probability"],
        spoilage_probability=metrics["spoilage_probability"],
        expected_unmet_demand=metrics["expected_unmet_demand"],
        expected_waste_units=metrics["expected_waste_units"],
        expected_spoilage_cost=metrics["expected_spoilage_cost"],
        expected_lost_revenue=metrics["expected_lost_revenue"],
        total_risk_exposure=metrics["total_risk_exposure"],
        expected_closing_inventory=metrics["expected_closing_inventory"],
        excess_inventory_units=metrics["expected_closing_inventory"]
        if "excess_inventory_units" not in metrics
        else metrics["excess_inventory_units"],
        inventory_to_demand_ratio=metrics["inventory_to_demand_ratio"],
        avg_stockout_days=metrics["avg_stockout_days"],
        expiring_1d_units=metrics["expiring_1d_units"],
        expiring_3d_units=metrics["expiring_3d_units"],
        expiring_7d_units=metrics["expiring_7d_units"],
        risk_category=risk_cat,
        simulation_count=n_simulations,
        model_version=model_version,
        simulated_at=simulated_at,
    )


def run_monte_carlo_scenario_comparison(
    db_path: Path | None = None,
    n_simulations: int = 1_000,
    seed: int = 42,
    horizon_days: int = 7,
    persist_db: bool = True,
    persist_csv: bool = True,
    thresholds: MCRiskThresholds | None = None,
    risk_output_dir: Path | None = None,
) -> ScenarioComparisonBundle:
    """Run paired No-Replenishment and Policy-Replenishment Monte Carlo simulations."""
    settings = get_settings()
    db = get_database(db_path)
    initialize_database(db)

    logger.info(
        "Phase 4 Monte Carlo Scenario Comparison starting (n_simulations=%d, seed=%d)...",
        n_simulations,
        seed,
    )

    forecasts_df = load_latest_forecasts_df(db)
    if forecasts_df.empty:
        raise RuntimeError(
            "No demand forecasts found in SQLite. "
            "Run the Phase 3 forecasting pipeline first."
        )

    inventory_lots_df = load_all_active_inventory_lots(db)
    products_df = load_products_df(db)
    stores_df = load_stores_df(db)

    for label, df in (
        ("forecasts", forecasts_df),
        ("products", products_df),
        ("stores", stores_df),
    ):
        assert_no_ground_truth_columns(df, label)
    if not inventory_lots_df.empty:
        assert_no_ground_truth_columns(inventory_lots_df, "inventory_lots")

    config = MonteCarloConfig(
        n_simulations=n_simulations,
        seed=seed,
        horizon_days=horizon_days,
    )
    simulator = MonteCarloSimulator(config)
    paired_results = simulator.simulate_all_comparisons(
        forecasts_df=forecasts_df,
        inventory_lots_df=inventory_lots_df,
        products_df=products_df,
        stores_df=stores_df,
    )

    run_id = _make_run_id()
    simulated_at = datetime.datetime.now(datetime.timezone.utc)
    model_version = _extract_model_version(forecasts_df)
    active_thresholds = thresholds or MCRiskThresholds()

    store_name_map = _build_name_map(stores_df, "store_id", "store_name")
    product_name_map = _build_name_map(products_df, "sku_id", "name")
    product_category_map = _build_name_map(products_df, "sku_id", "category")

    no_repl_records: list[dict] = []
    policy_records: list[dict] = []
    comparison_rows: list[dict] = []

    for (store_id, sku_id), comp in paired_results.items():
        store_name = store_name_map.get(store_id, store_id)
        product_name = product_name_map.get(sku_id, sku_id)
        category = product_category_map.get(sku_id, "Unknown")

        rec_no = _build_record(
            run_id=run_id,
            store_id=store_id,
            store_name=store_name,
            sku_id=sku_id,
            product_name=product_name,
            category=category,
            horizon_days=horizon_days,
            sim_result=comp.no_replenishment,
            thresholds=active_thresholds,
            n_simulations=n_simulations,
            model_version=model_version,
            simulated_at=simulated_at,
        )
        rec_pol = _build_record(
            run_id=run_id,
            store_id=store_id,
            store_name=store_name,
            sku_id=sku_id,
            product_name=product_name,
            category=category,
            horizon_days=horizon_days,
            sim_result=comp.policy_replenishment,
            thresholds=active_thresholds,
            n_simulations=n_simulations,
            model_version=model_version,
            simulated_at=simulated_at,
        )

        no_repl_records.append(rec_no.to_dict())
        policy_records.append(rec_pol.to_dict())

        cm = comp.comparison_metrics
        comparison_rows.append(
            {
                "run_id": run_id,
                "store_id": store_id,
                "store_name": store_name,
                "sku_id": sku_id,
                "product_name": product_name,
                "category": category,
                "horizon_days": horizon_days,
                "reorder_cycle_days": int(cm["reorder_cycle_days"]),
                "reorder_bias": round(float(cm["reorder_bias"]), 4),
                "scheduled_receipt_units": round(float(cm["scheduled_receipt_units"]), 4),
                "replenishment_deliveries": int(cm["replenishment_deliveries"]),
                "no_repl_stockout_prob": round(float(cm["no_repl_stockout_prob"]), 6),
                "policy_stockout_prob": round(float(cm["policy_stockout_prob"]), 6),
                "stockout_prob_reduction": round(float(cm["stockout_prob_reduction"]), 6),
                "no_repl_spoilage_prob": round(float(cm["no_repl_spoilage_prob"]), 6),
                "policy_spoilage_prob": round(float(cm["policy_spoilage_prob"]), 6),
                "spoilage_prob_delta": round(float(cm["spoilage_prob_delta"]), 6),
                "no_repl_unmet_demand": round(float(cm["no_repl_unmet_demand"]), 4),
                "policy_unmet_demand": round(float(cm["policy_unmet_demand"]), 4),
                "unmet_demand_reduction": round(float(cm["unmet_demand_reduction"]), 4),
                "no_repl_waste_units": round(float(cm["no_repl_waste_units"]), 4),
                "policy_waste_units": round(float(cm["policy_waste_units"]), 4),
                "waste_units_delta": round(float(cm["waste_units_delta"]), 4),
                "no_repl_spoilage_cost": round(float(cm["no_repl_spoilage_cost"]), 4),
                "policy_spoilage_cost": round(float(cm["policy_spoilage_cost"]), 4),
                "spoilage_cost_delta": round(float(cm["spoilage_cost_delta"]), 4),
                "no_repl_lost_revenue": round(float(cm["no_repl_lost_revenue"]), 4),
                "policy_lost_revenue": round(float(cm["policy_lost_revenue"]), 4),
                "lost_revenue_saved": round(float(cm["lost_revenue_saved"]), 4),
                "no_repl_total_exposure": round(float(cm["no_repl_total_exposure"]), 4),
                "policy_total_exposure": round(float(cm["policy_total_exposure"]), 4),
                "net_exposure_reduction": round(float(cm["net_exposure_reduction"]), 4),
                "no_repl_risk_category": rec_no.risk_category.value,
                "policy_risk_category": rec_pol.risk_category.value,
                "simulation_count": n_simulations,
                "model_version": model_version,
                "simulated_at": simulated_at.isoformat(),
            }
        )

    no_repl_df = pd.DataFrame(no_repl_records)
    policy_df = pd.DataFrame(policy_records)
    all_scenarios_df = pd.concat([policy_df, no_repl_df], ignore_index=True)
    comparison_df = pd.DataFrame(comparison_rows)

    if persist_db:
        saved_risk = save_risk_assessments(db, run_id, all_scenarios_df)
        saved_comp = save_scenario_comparisons(db, run_id, comparison_df)
        logger.info(
            "Saved %d scenario rows and %d comparison rows to SQLite (run_id=%s).",
            saved_risk,
            saved_comp,
            run_id,
        )

    if persist_csv:
        risk_dir = Path(risk_output_dir) if risk_output_dir is not None else (settings.paths.storage_dir / "risk")
        risk_dir.mkdir(parents=True, exist_ok=True)
        policy_df.to_csv(risk_dir / _RISK_CSV_FILENAME, index=False)
        policy_df.to_csv(risk_dir / _POLICY_CSV_FILENAME, index=False)
        no_repl_df.to_csv(risk_dir / _NO_REPL_CSV_FILENAME, index=False)
        comparison_df.to_csv(risk_dir / _COMPARISON_CSV_FILENAME, index=False)
        logger.info("Saved scenario risk and comparison CSVs under %s.", risk_dir)

    return ScenarioComparisonBundle(
        run_id=run_id,
        no_replenishment_df=no_repl_df,
        policy_replenishment_df=policy_df,
        all_scenarios_df=all_scenarios_df,
        comparison_df=comparison_df,
    )


def run_monte_carlo_risk_pipeline(
    db_path: Path | None = None,
    n_simulations: int = 1_000,
    seed: int = 42,
    horizon_days: int = 7,
    persist_db: bool = True,
    persist_csv: bool = True,
    thresholds: MCRiskThresholds | None = None,
    scenario: str = SCENARIO_POLICY_REPLENISHMENT,
    risk_output_dir: Path | None = None,
) -> pd.DataFrame:
    """Run paired Monte Carlo scenario simulations and return the requested scenario DataFrame."""
    bundle = run_monte_carlo_scenario_comparison(
        db_path=db_path,
        n_simulations=n_simulations,
        seed=seed,
        horizon_days=horizon_days,
        persist_db=persist_db,
        persist_csv=persist_csv,
        thresholds=thresholds,
        risk_output_dir=risk_output_dir,
    )
    if scenario == SCENARIO_POLICY_REPLENISHMENT:
        return bundle.policy_replenishment_df
    if scenario == SCENARIO_NO_REPLENISHMENT:
        return bundle.no_replenishment_df
    if scenario == "all":
        return bundle.all_scenarios_df
    raise ValueError(f"Unsupported scenario requested: {scenario!r}")


def _make_run_id() -> str:
    now = datetime.datetime.now(datetime.timezone.utc)
    return f"mc_{now.strftime('%Y%m%dT%H%M%SZ')}"


def _extract_model_version(forecasts_df: pd.DataFrame) -> str:
    if "model_version" in forecasts_df.columns and not forecasts_df["model_version"].empty:
        non_na = forecasts_df["model_version"].dropna()
        if not non_na.empty and str(non_na.iloc[0]):
            return str(non_na.iloc[0])
    return "unknown"


def _build_name_map(df: pd.DataFrame, id_col: str, name_col: str) -> dict[str, str]:
    if df.empty or id_col not in df.columns or name_col not in df.columns:
        return {}
    return dict(zip(df[id_col], df[name_col]))


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 78)
    print("Zero-Waste Grocery — Phase 4: Monte Carlo Risk & Replenishment Comparison")
    print("=" * 78)

    bundle = run_monte_carlo_scenario_comparison(
        n_simulations=1_000,
        seed=42,
        persist_db=True,
        persist_csv=True,
    )

    no_df = bundle.no_replenishment_df
    pol_df = bundle.policy_replenishment_df
    comp_df = bundle.comparison_df

    print(f"\nRun ID: {bundle.run_id} | Pairs evaluated: {len(comp_df)} (identical demand samples)")
    print("\n--- Scenario Aggregate Comparison (7-Day Horizon across 84 Store-SKU Pairs) ---")
    summary_table = pd.DataFrame(
        [
            {
                "Scenario": "No Replenishment",
                "Mean Stockout Prob": f"{no_df['stockout_probability'].mean():.1%}",
                "Mean Spoilage Prob": f"{no_df['spoilage_probability'].mean():.1%}",
                "Expected Unmet Units": f"{no_df['expected_unmet_demand'].sum():,.1f}",
                "Expected Waste Units": f"{no_df['expected_waste_units'].sum():,.1f}",
                "Expected Lost Rev (INR)": f"{no_df['expected_lost_revenue'].sum():,.0f}",
                "Expected Spoilage Cost (INR)": f"{no_df['expected_spoilage_cost'].sum():,.0f}",
                "Total Exposure (INR)": f"{no_df['total_risk_exposure'].sum():,.0f}",
                "RED Pairs": int((no_df["risk_category"] == "RED").sum()),
            },
            {
                "Scenario": "Policy Replenishment",
                "Mean Stockout Prob": f"{pol_df['stockout_probability'].mean():.1%}",
                "Mean Spoilage Prob": f"{pol_df['spoilage_probability'].mean():.1%}",
                "Expected Unmet Units": f"{pol_df['expected_unmet_demand'].sum():,.1f}",
                "Expected Waste Units": f"{pol_df['expected_waste_units'].sum():,.1f}",
                "Expected Lost Rev (INR)": f"{pol_df['expected_lost_revenue'].sum():,.0f}",
                "Expected Spoilage Cost (INR)": f"{pol_df['expected_spoilage_cost'].sum():,.0f}",
                "Total Exposure (INR)": f"{pol_df['total_risk_exposure'].sum():,.0f}",
                "RED Pairs": int((pol_df["risk_category"] == "RED").sum()),
            },
        ]
    )
    print(summary_table.to_string(index=False))

    print("\nPolicy-Replenishment Risk Category Breakdown:")
    print(pol_df["risk_category"].value_counts().to_string())

    sys.exit(0)
