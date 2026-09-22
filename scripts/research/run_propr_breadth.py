#!/usr/bin/env python3
"""
Propr Classic 1-Step: Breadth Expansion (10 -> 26 assets) + CPPI Gear
=====================================================================
Hypothesis (fundamental law of active management, IR ~ IC * sqrt(breadth)):
widening the cross-section from 10 to 26 liquid Binance USDT perps raises the
risk-adjusted edge of the SAME factor pipeline and shrinks the worst unit
intraday day -- which both speeds up the barrier first-passage and raises the
legal gear cap.

Universe construction (mechanical, no performance filter):
* the 10-asset calibration universe (scripts/research/run_propr_calibration.py), plus
* the 16 expansion symbols downloaded by scripts/download_expansion_universe.py
  whose full 3y history starts on the same day (2023-09-09). Late listers
  (ORDI 2023-11-07, TIA 2023-10-31, WIF 2024-01-18) are EXCLUDED by coverage
  because the daily resampler inner-joins all symbols; PEPEUSDT failed to
  download (API 400).

One pipeline knob is re-opened with the wider cross-section: `top_assets_count`
(the held book size), swept over the pre-registered set {3, 4, 6}. The sweep
is selected IN-SAMPLE on unit Sharpe -- stated openly, guarded by reporting
every candidate's barrier outcomes and by the half-edge stress.

Everything else matches scripts/run_propr_cppi.py: causal .shift(1) lag,
5 bp friction per traded notional, 2000-path stationary block bootstrap
(Politis & Romano 1994, Politis-White block length), both Propr equity limits
(6% static floor, 3% daily loss) as absorbing barriers on the hourly path,
CPPI gear g_d = min(m * (E_d - 0.94) / E_d, gear_cap) set at the 00:00 open.

Run: python scripts/research/run_propr_breadth.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.core.paths import get_plot_path
from vectorflow.validation.intraday_brackets import (
    bootstrap_barrier_outcomes,
    bootstrap_day_paths,
    build_hourly_ohlc,
    build_signal_weights,
    dynamic_gear_barrier_outcomes,
    performance_at,
    simulate_bracket_execution,
)

# =====================================================================
# Constants (identical to scripts/run_propr_cppi.py unless noted)
# =====================================================================
BASE_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

# Full-history expansion symbols (verified starts 2023-09-09 in
# plots/expansion_universe_download_log.txt; late listers excluded).
EXPANSION_SYMBOLS: List[str] = [
    "XRPUSDT", "LTCUSDT", "TRXUSDT", "BCHUSDT", "DOTUSDT",
    "UNIUSDT", "ATOMUSDT", "FILUSDT", "ARBUSDT", "OPUSDT",
    "AAVEUSDT", "LDOUSDT", "INJUSDT", "RUNEUSDT", "SUIUSDT",
    "SEIUSDT",
]

BREADTH_SYMBOLS: List[str] = BASE_SYMBOLS + EXPANSION_SYMBOLS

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

TOP_ASSETS_SWEEP: List[int] = [3, 4, 6]
CONSTANT_BASELINES: List[float] = [0.19, 0.28, 0.36, 0.45]
MULTIPLIER_GRID: List[float] = [4.0, 5.0, 6.0, 7.0]
CAP_GRID: List[float] = [0.35, 0.40]

# Executed 10-asset reference points (same bootstrap protocol; sources:
# the calibration runs documented in config/propr_classic_1step.yaml --
# scripts/research/run_propr_calibration.py and scripts/run_propr_cppi.py).
REFERENCE_10ASSET = {
    "sharpe": 1.831,
    "worst_unit_day": -0.0672,
    "cppi_m5_cap40": {"pass": 0.986, "median_months": 6.6},
}

WIDTH: int = 92
MONTHS_PER_DAY: float = 30.4375


def rule(char: str = "=") -> None:
    print(char * WIDTH)


def section(title: str) -> None:
    print()
    rule()
    print(f"  {title}")
    rule()


def load_universe(symbols: List[str]) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


def months(median_days: float) -> float:
    return median_days / MONTHS_PER_DAY


def print_row(label: str, row: Dict[str, Any]) -> None:
    timeline = row["pass_timeline_days"]
    initial = row.get("initial_gear", row.get("gross_exposure_scale"))
    print(
        f"  {label:<16} {initial:>7.3f}"
        f"{row['pass_probability']:>9.1%}{row['ruin_probability']:>9.1%}"
        f"{row['ruin_by_daily_loss_probability']:>8.1%}{row['ruin_by_max_drawdown_probability']:>8.1%}"
        f"{row['undecided_probability']:>8.1%}"
        f"{months(timeline['median']):>9.1f}{months(timeline['slowest_75_percent']):>9.1f}"
    )


def print_header(note: str) -> None:
    print(f"  {note}")
    print(
        f"  {'model':<16} {'g0/g':>7}{'P(pass)':>9}{'P(ruin)':>9}{'ruinDL':>8}{'ruinDD':>8}{'undec':>8}"
        f"{'med mo':>9}{'p75 mo':>9}"
    )
    print("  " + "-" * (WIDTH - 4))


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    started = time.time()
    report: Dict[str, Any] = {
        "ruleset": "Propr Classic 1-Step (propr.xyz/rules v1.0.5)",
        "n_symbols": len(BREADTH_SYMBOLS),
        "top_assets_sweep": TOP_ASSETS_SWEEP,
        "bootstrap_simulations": BOOTSTRAP_SIMULATIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "edge_stress_factor": EDGE_STRESS_FACTOR,
        "reference_10asset": REFERENCE_10ASSET,
    }

    section("0. UNIVERSE AND HYPOTHESIS")
    print(f"  base universe:      {len(BASE_SYMBOLS)} symbols (calibration set)")
    print(f"  expansion (full 3y history, starts 2023-09-09): {len(EXPANSION_SYMBOLS)} symbols")
    print("  excluded by coverage (late listing): ORDIUSDT 2023-11-07, TIAUSDT 2023-10-31,")
    print("      WIFUSDT 2024-01-18; PEPEUSDT download failed (API 400)")
    print(f"  breadth universe:   {len(BREADTH_SYMBOLS)} symbols")
    print(f"  reference (10-asset, executed): Sharpe {REFERENCE_10ASSET['sharpe']:.3f},")
    print(f"      worst unit day {REFERENCE_10ASSET['worst_unit_day']:.2%},")
    print(f"      CPPI m=5 cap=0.40: P(pass) {REFERENCE_10ASSET['cppi_m5_cap40']['pass']:.1%},")
    print(f"      median {REFERENCE_10ASSET['cppi_m5_cap40']['median_months']:.1f} mo")

    # ------------------------------------------------------------------
    section("1. TOP-ASSETS SWEEP ON THE 26-ASSET BOOK (unit scale)")
    data = load_universe(BREADTH_SYMBOLS)
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    params = dict(load_strategy_config("prop_firm_multi_factor").get("parameters", {}))
    print(f"  hourly bars: {len(hour_index):,}  ({hour_index[0]} -> {hour_index[-1]})")

    sweep_rows: List[Dict[str, Any]] = []
    best: Dict[str, Any] = {}
    for top_assets in TOP_ASSETS_SWEEP:
        sweep_params = dict(params)
        sweep_params["top_assets_count"] = top_assets
        signal_weights = build_signal_weights(data, sweep_params)
        simulation = simulate_bracket_execution(
            ohlc, symbols, hour_index, signal_weights,
            stop_loss_pct=None, trailing_take_profit_pct=None,
            fee_rate=TAKER_FEE, slippage=SLIPPAGE,
            cascade_range_threshold=None,
        )
        performance = performance_at(simulation, 1.0, PROPR_CAPITAL)
        unit_daily = simulation.unit_daily_paths
        sharpe = performance["sharpe_ratio"]
        worst_unit_day = float(simulation.unit_intraday_paths.min(axis=1).min())
        worst_date = str(
            simulation.day_index[int(np.argmin(simulation.unit_intraday_paths.min(axis=1)))].date()
        )
        row = {
            "top_assets_count": top_assets,
            "sharpe_ratio": sharpe,
            "mean_unit_daily": float(np.mean(unit_daily)),
            "worst_unit_day": worst_unit_day,
            "worst_unit_day_date": worst_date,
            "annualized_return_at_unit": performance["annualized_return"],
            "max_drawdown_intraday_at_unit": performance["max_drawdown_intraday"],
        }
        sweep_rows.append(row)
        print(
            f"  top_assets_count={top_assets}: Sharpe {sharpe:.3f}  "
            f"mean daily {np.mean(unit_daily):.5%}  worst unit day {worst_unit_day:.2%} "
            f"({worst_date})  unit MaxDD {performance['max_drawdown_intraday']:.2%}"
        )
        if not best or sharpe > best["sharpe_ratio"]:
            best = row
            best["_simulation"] = simulation
            best["_weights"] = signal_weights
    report["top_assets_sweep"] = [
        {k: v for k, v in row.items() if not k.startswith("_")} for row in sweep_rows
    ]

    top_assets = int(best["top_assets_count"])
    simulation = best["_simulation"]
    n_days = simulation.n_days
    print()
    print(f"  selected on unit Sharpe: top_assets_count = {top_assets} "
          f"(IN-SAMPLE selection over {TOP_ASSETS_SWEEP}; all barrier rows below)")
    print(f"  worst unit day {best['worst_unit_day']:.2%} -> one-period floor guarantee "
          f"needs m < {1.0 / abs(best['worst_unit_day']):.2f};")
    for cap in CAP_GRID:
        breach_day = PROPR_DAILY_LOSS / cap
        margin = breach_day / abs(best["worst_unit_day"]) - 1.0
        print(f"      cap {cap:.2f}: worst day {-cap * abs(best['worst_unit_day']):.2%}, "
              f"breach needs {-breach_day:.2%} unit day ({margin:.1%} gap margin)")

    # ------------------------------------------------------------------
    section("2. BOOTSTRAP AND CONSTANT-GEAR BASELINES")
    day_paths, block_length = bootstrap_day_paths(
        simulation, n_simulations=BOOTSTRAP_SIMULATIONS, seed=BOOTSTRAP_SEED,
    )
    mean_unit_daily = best["mean_unit_daily"]
    print(f"  stationary block bootstrap: {BOOTSTRAP_SIMULATIONS} paths, "
          f"Politis-White block length {block_length:.2f} days")
    print_header("'g0/g' = the constant gear")
    constant_rows: List[Dict[str, Any]] = []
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
        print_row(f"const g={g:.2f}", row)
    report["constant_gear_baselines"] = constant_rows

    # ------------------------------------------------------------------
    section("3. CPPI GEAR GRID (m x cap)")
    print_header("'g0' = initial gear min(m * 6%, cap)")
    cppi_rows: List[Dict[str, Any]] = []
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
            print_row(f"m={m:.0f} cap={cap:.2f}", row)
    report["cppi_grid"] = cppi_rows
    print()
    print(f"  All rows: {BOOTSTRAP_SIMULATIONS} block-bootstrap paths, horizon = the full")
    print(f"  {n_days}-day sample (~3y). 'undec' = alive but unfinished at the horizon.")

    # ------------------------------------------------------------------
    section("4. HALF-EDGE DRIFT STRESS (mean daily return cut 50%, vol untouched)")
    degraded = replace(
        simulation,
        unit_intraday_paths=simulation.unit_intraday_paths
        - EDGE_STRESS_FACTOR * mean_unit_daily,
    )
    degraded_worst = float(degraded.unit_intraday_paths.min(axis=1).min())
    print(f"  Stressed worst unit day: {degraded_worst:.2%} "
          f"(one-period guarantee needs m < {1.0 / abs(degraded_worst):.2f})")
    print()
    print_header("stressed: same paths, half the edge")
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
        print_row(
            f"m={row['cushion_multiplier']:.0f} cap={row['gear_cap']:.2f}",
            stressed,
        )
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
        print_row(f"const g={g:.2f}", stressed)
    report["half_edge_stress"] = stress_rows

    # ------------------------------------------------------------------
    section("5. EXPECTED VALUE -- TIME TO FUNDED (attempts assumed independent)")
    print(f"  {'model':<16} {'P(pass)':>9}{'attempts':>10}{'fees':>8}{'med mo/attempt':>16}{'~mo to funded':>15}")
    print("  " + "-" * (WIDTH - 4))

    def ev_line(label: str, row: Dict[str, Any]) -> Dict[str, Any]:
        p = row["pass_probability"]
        attempts = 1.0 / p if p > 0 else float("inf")
        fees = attempts * PROPR_FEE
        med = months(row["pass_timeline_days"]["median"])
        total = attempts * med
        print(f"  {label:<16}{p:>9.1%}{attempts:>10.2f}{'$' + f'{fees:,.0f}':>8}{med:>16.1f}{total:>15.1f}")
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
    for row in cppi_rows:
        ev_rows.append(ev_line(
            f"m={row['cushion_multiplier']:.0f} cap={row['gear_cap']:.2f}", row
        ))
    report["expected_value"] = ev_rows

    # ------------------------------------------------------------------
    section("6. ARTEFACTS")
    payload_path = get_plot_path("propr_classic_1step_breadth.json")
    payload_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  wrote {payload_path}")
    print()
    print(f"  total runtime {time.time() - started:.1f}s")
    rule()


if __name__ == "__main__":
    main()
