#!/usr/bin/env python3
"""
Propr Classic 1-Step: Cushion-Proportional (CPPI) Gear vs Constant Gear
=======================================================================
The constant-gear calibration (scripts/research/run_propr_calibration.py) found
P(pass) 97.9% at g = 0.190 with a 12.9-month median, and showed that pushing
a CONSTANT gear to ~0.45 cuts the median to ~4 months but costs 30% ruin.
This script tests the alternative that exploits the actual rule structure:

Propr's drawdown floor is STATIC at $23,500. Every dollar of profit widens
the loss budget (equity - floor), so exposure should scale with the cushion:

    g_d = min(multiplier * (E_d - floor) / E_d, gear_cap)

set at each 00:00 UTC open, before the day's marks. Losses shrink the
cushion and de-lever the book; profits ramp the gear toward `gear_cap`.
Model guarantees (exact inside the linear-in-g hourly model):

* One-period floor guarantee: if multiplier * |worst unit day| < 1, no
  realized day can touch the static floor even at full cushion deployment
  (the block bootstrap only resamples realized days).
* Daily-loss bound: gear_cap * |worst unit day| must stay below 3%; the cap
  is the gap-risk margin against live days worse than anything realized.

Everything else is identical to the constant-gear calibration: the production
daily signal pipeline at unit scale, causal .shift(1) lag (signal from day
D-1 close -> rebalance at day D 00:00 open), 5 bp friction per traded
notional, 2000-path stationary block bootstrap (Politis & Romano 1994,
Politis-White block length), both Propr equity limits as absorbing barriers
on the hourly path.

Output goes to stdout through the standard logging module. Set
`reporting.save_artifacts: true` in config/propr_classic_1step.yaml to also
persist the JSON stats and the full run log under artifacts/.

Run: python scripts/run_propr_cppi.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.core.paths import get_artifact_path
from vectorflow.core.reporting import artefacts_enabled, setup_logger
from vectorflow.validation.intraday_brackets import (
    bootstrap_barrier_outcomes,
    bootstrap_day_paths,
    build_hourly_ohlc,
    build_signal_weights,
    dynamic_gear_barrier_outcomes,
    simulate_bracket_execution,
)

log = logging.getLogger("ProprCppi")

# =====================================================================
# Constants (identical to scripts/research/run_propr_calibration.py)
# =====================================================================
DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

PROPR_CAPITAL: float = 25000.0
PROPR_FEE: float = 275.0
PROPR_TARGET: float = 0.10
PROPR_STATIC_BARRIER: float = 0.06
PROPR_DAILY_LOSS: float = 0.03

BOOTSTRAP_SIMULATIONS: int = 2000
BOOTSTRAP_SEED: int = 42
TAKER_FEE: float = 0.00055
SLIPPAGE: float = 0.0001
EDGE_STRESS_FACTOR: float = 0.50

CONSTANT_BASELINES: List[float] = [0.19, 0.28, 0.36, 0.45]
MULTIPLIER_GRID: List[float] = [3.0, 4.0, 5.0, 6.0, 7.0]
CAP_GRID: List[float] = [0.30, 0.35, 0.40]

WIDTH: int = 92
MONTHS_PER_DAY: float = 30.4375


def rule(char: str = "=") -> None:
    log.info(char * WIDTH)


def section(title: str) -> None:
    log.info("")
    rule()
    log.info(f"  {title}")
    rule()


def load_universe(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


def months(median_days: float) -> float:
    return median_days / MONTHS_PER_DAY


def log_row(label: str, row: Dict[str, Any]) -> None:
    timeline = row["pass_timeline_days"]
    initial = row.get("initial_gear", row.get("gross_exposure_scale"))
    log.info(
        f"  {label:<16} {initial:>7.3f}"
        f"{row['pass_probability']:>9.1%}{row['ruin_probability']:>9.1%}"
        f"{row['ruin_by_daily_loss_probability']:>8.1%}{row['ruin_by_max_drawdown_probability']:>8.1%}"
        f"{row['undecided_probability']:>8.1%}"
        f"{months(timeline['median']):>9.1f}{months(timeline['slowest_75_percent']):>9.1f}"
    )


def log_header(note: str) -> None:
    log.info(f"  {note}")
    log.info(
        f"  {'model':<16} {'g0/g':>7}{'P(pass)':>9}{'P(ruin)':>9}{'ruinDL':>8}{'ruinDD':>8}{'undec':>8}"
        f"{'med mo':>9}{'p75 mo':>9}"
    )
    log.info("  " + "-" * (WIDTH - 4))


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    started = time.time()
    import argparse
    parser = argparse.ArgumentParser(description="Propr Classic 1-Step CPPI Simulation")
    parser.add_argument("--config", type=str, default="propr_classic_1step", help="Config name to load")
    parser.add_argument("--simulations", type=int, default=BOOTSTRAP_SIMULATIONS, help="Number of bootstrap paths")
    args = parser.parse_args()

    config_name = args.config
    n_sims = args.simulations
    config = load_strategy_config(config_name)
    setup_logger(
        "ProprCppi",
        get_artifact_path(f"{config_name}_cppi.log.txt") if artefacts_enabled(config) else None,
    )
    params = config.get("parameters", {})
    save_artifacts = artefacts_enabled(config)

    report: Dict[str, Any] = {
        "ruleset": "Propr Classic 1-Step (propr.xyz/rules v1.0.5)",
        "config": config_name,
        "bootstrap_simulations": n_sims,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "edge_stress_factor": EDGE_STRESS_FACTOR,
    }

    section("0. MODEL -- CPPI GEAR ON THE STATIC FLOOR")
    log.info("  Constant gear:  g_d = g                      (wastes the growing cushion)")
    log.info("  CPPI gear:      g_d = min(m * (E_d - 0.94) / E_d, gear_cap)   (set at the")
    log.info("                  00:00 open, before the day's marks; de-levers on losses,")
    log.info("                  ramps with profit). Guarantees inside the model:")
    log.info("   * floor:   m * |worst unit day| < 1  -> no realized day can touch 0.94")
    log.info("   * daily:   gear_cap * |worst unit day| < 3%  -> the 3% floor holds")
    log.info("  Both limits stay absorbing barriers on the hourly path; ties are breaches.")

    # ------------------------------------------------------------------
    section("1. UNIVERSE, SIGNALS, HOURLY PATH AND BOOTSTRAP")
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    signal_weights = build_signal_weights(data, params)

    simulation = simulate_bracket_execution(
        ohlc, symbols, hour_index, signal_weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=TAKER_FEE, slippage=SLIPPAGE,
        cascade_range_threshold=None,
    )
    n_days = simulation.n_days
    day_paths, block_length = bootstrap_day_paths(
        simulation, n_simulations=n_sims, seed=BOOTSTRAP_SEED,
    )
    mean_unit_daily = float(np.mean(simulation.unit_daily_paths))
    worst_unit_day = float(simulation.unit_intraday_paths.min(axis=1).min())
    worst_unit_day_date = str(
        simulation.day_index[int(np.argmin(simulation.unit_intraday_paths.min(axis=1)))].date()
    )

    log.info(f"  symbols: {len(symbols)}   hourly bars: {len(hour_index):,}   days: {n_days:,}")
    log.info(f"  stationary block bootstrap: {n_sims} paths, "
             f"Politis-White block length {block_length:.2f} days")
    log.info(f"  worst realized unit intraday day: {worst_unit_day:.2%} ({worst_unit_day_date})")
    log.info(f"  one-period floor guarantee holds for m < {1.0 / abs(worst_unit_day):.2f}")
    log.info("")
    log.info("  Gap risk at each cap (unit day needed to breach the 3% daily floor):")
    log.info(f"    {'cap':>6}{'geared worst day':>20}{'unit day to breach':>24}{'margin vs realized':>21}")
    for cap in CAP_GRID:
        at_cap = cap * abs(worst_unit_day)
        breach_day = PROPR_DAILY_LOSS / cap
        margin = breach_day / abs(worst_unit_day) - 1.0
        log.info(f"    {cap:>6.2f}{-at_cap:>20.2%}{-breach_day:>24.2%}{margin:>21.1%}")

    # ------------------------------------------------------------------
    section("2. CONSTANT-GEAR BASELINES (from the same bootstrap paths)")
    constant_rows: List[Dict[str, Any]] = []
    log_header("'g0/g' = the constant gear")
    for g in CONSTANT_BASELINES:
        row = bootstrap_barrier_outcomes(
            simulation, day_paths, g,
            target_profit_pct=PROPR_TARGET,
            barrier_drawdown_pct=PROPR_STATIC_BARRIER,
            is_static_drawdown=True,
            horizon_days=n_days,
            measure="intraday",
            daily_loss_limit_pct=PROPR_DAILY_LOSS,
        )
        constant_rows.append(row)
        log_row(f"const g={g:.2f}", row)
    report["constant_gear_baselines"] = constant_rows

    # ------------------------------------------------------------------
    section("3. CPPI GEAR GRID (m x cap)")
    cppi_rows: List[Dict[str, Any]] = []
    log_header("'g0' = initial gear min(m * 6%, cap)")
    for m in MULTIPLIER_GRID:
        for cap in CAP_GRID:
            row = dynamic_gear_barrier_outcomes(
                simulation, day_paths,
                cushion_multiplier=m, gear_cap=cap,
                target_profit_pct=PROPR_TARGET,
                barrier_drawdown_pct=PROPR_STATIC_BARRIER,
                is_static_drawdown=True,
                horizon_days=n_days,
                daily_loss_limit_pct=PROPR_DAILY_LOSS,
            )
            cppi_rows.append(row)
            log_row(f"m={m:.0f} cap={cap:.2f}", row)
    report["cppi_grid"] = cppi_rows
    log.info("")
    log.info(f"  All rows: {BOOTSTRAP_SIMULATIONS} block-bootstrap paths, horizon = the full "
             f"{n_days}-day sample (~3y).")
    log.info("  'undec' = no verdict within the horizon (Propr has no time limit; near the")
    log.info("  floor the CPPI gear shrinks toward zero and the account trades tiny).")

    # ------------------------------------------------------------------
    section("4. HALF-EDGE DRIFT STRESS (mean daily return cut 50%, vol untouched)")
    degraded = replace(
        simulation,
        unit_intraday_paths=simulation.unit_intraday_paths
        - EDGE_STRESS_FACTOR * mean_unit_daily,
    )
    degraded_worst = float(degraded.unit_intraday_paths.min(axis=1).min())
    log.info(f"  Stressed worst unit day: {degraded_worst:.2%} "
             f"(one-period guarantee needs m < {1.0 / abs(degraded_worst):.2f})")
    log.info("")
    log_header("stressed: same paths, half the edge")
    stress_rows: List[Dict[str, Any]] = []
    for row in cppi_rows:
        stressed = dynamic_gear_barrier_outcomes(
            degraded, day_paths,
            cushion_multiplier=row["cushion_multiplier"], gear_cap=row["gear_cap"],
            target_profit_pct=PROPR_TARGET,
            barrier_drawdown_pct=PROPR_STATIC_BARRIER,
            is_static_drawdown=True,
            horizon_days=n_days,
            daily_loss_limit_pct=PROPR_DAILY_LOSS,
        )
        stress_rows.append({
            "cushion_multiplier": row["cushion_multiplier"],
            "gear_cap": row["gear_cap"],
            **stressed,
        })
        log_row(
            f"m={row['cushion_multiplier']:.0f} cap={row['gear_cap']:.2f}",
            stressed,
        )
    # Constant-gear stress anchors for the same shock.
    for g in CONSTANT_BASELINES:
        stressed = bootstrap_barrier_outcomes(
            degraded, day_paths, g,
            target_profit_pct=PROPR_TARGET,
            barrier_drawdown_pct=PROPR_STATIC_BARRIER,
            is_static_drawdown=True,
            horizon_days=n_days,
            measure="intraday",
            daily_loss_limit_pct=PROPR_DAILY_LOSS,
        )
        log_row(f"const g={g:.2f}", stressed)
    report["half_edge_stress"] = stress_rows

    # ------------------------------------------------------------------
    section("5. EXPECTED VALUE -- TIME TO FUNDED (attempts assumed independent)")
    log.info(f"  {'model':<16} {'P(pass)':>9}{'attempts':>10}{'fees':>8}{'med mo/attempt':>16}{'~mo to funded':>15}")
    log.info("  " + "-" * (WIDTH - 4))

    def ev_line(label: str, row: Dict[str, Any]) -> Dict[str, Any]:
        p = row["pass_probability"]
        attempts = 1.0 / p if p > 0 else float("inf")
        fees = attempts * PROPR_FEE
        med = months(row["pass_timeline_days"]["median"])
        total = attempts * med
        log.info(f"  {label:<16}{p:>9.1%}{attempts:>10.2f}{'$' + f'{fees:,.0f}':>8}{med:>16.1f}{total:>15.1f}")
        return {
            "label": label,
            "pass_probability": p,
            "expected_attempts": attempts,
            "expected_fees": fees,
            "median_months_per_attempt": med,
            "expected_months_to_funded": total,
        }

    ev_rows = []
    for row, g in zip(constant_rows, CONSTANT_BASELINES):
        ev_rows.append(ev_line(f"const g={g:.2f}", row))
    eligible = [r for r in cppi_rows if r["pass_probability"] >= 0.95]
    for row in (eligible if eligible else cppi_rows):
        ev_rows.append(ev_line(
            f"m={row['cushion_multiplier']:.0f} cap={row['gear_cap']:.2f}", row
        ))
    report["expected_value"] = ev_rows

    # ------------------------------------------------------------------
    section("6. ARTEFACTS")
    if save_artifacts:
        payload_path = get_artifact_path(f"{config_name}_cppi.json")
        payload_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
        log.info(f"  wrote {payload_path}")
    else:
        log.info("  reporting.save_artifacts is false -- JSON stats not persisted")
    log.info("")
    log.info(f"  total runtime {time.time() - started:.1f}s")
    rule()


if __name__ == "__main__":
    main()
