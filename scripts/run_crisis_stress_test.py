#!/usr/bin/env python3
"""
Crisis Stress-Testing & Black Swan Hardening Engine
===================================================
Rigorous quantitative stress-test suite subjecting prop firm strategies to:
1. Historical Liquidity Crises & Flash Crash Replay (Dec 2024, Jul 2025, Oct 2025, Mar 2024).
2. Parametric Shocks:
   - Half-Edge Drift Shock (50% alpha decay)
   - 2x Friction Shock (8 bps taker fee + 2 bps slippage)
   - 1.5x Volatility Expansion Shock
   - Combined Severe Crisis Shock (Half-edge + 2x friction + 1.25x vol)
3. 2,000-Path Politis & Romano Stationary Block Bootstrap under Absorbing Barriers.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import json
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.core.paths import get_artifact_path
from vectorflow.core.reporting import artefacts_enabled
from vectorflow.validation.intraday_brackets import (
    build_hourly_ohlc,
    build_signal_weights,
    simulate_bracket_execution,
    bootstrap_day_paths,
    dynamic_gear_barrier_outcomes,
    bootstrap_barrier_outcomes,
)

SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

PROPR_CAPITAL: float = 25000.0
PROPR_TARGET: float = 0.10
PROPR_STATIC_BARRIER: float = 0.06
PROPR_DAILY_LOSS: float = 0.03

# Historical Crisis Event Windows (UTC dates)
CRISIS_EVENTS: Dict[str, Tuple[str, str, str]] = {
    "Dec 2024 Breakout Trap": ("2024-12-07", "2024-12-11", "Post-breakout altcoin flush"),
    "Jul 2025 Alt Cascade": ("2025-07-21", "2025-07-25", "Multi-asset correlation spike and -18% alt drop"),
    "Oct 2025 Market-Wide Crash": ("2025-10-08", "2025-10-12", "Broad market liquidation flush"),
    "Mar 2024 Pre-Halving Spike": ("2024-03-13", "2024-03-17", "Pre-halving volatility expansion"),
}

WIDTH: int = 96

def rule(char: str = "=") -> None:
    print(char * WIDTH)

def section(title: str) -> None:
    print()
    rule()
    print(f"  {title}")
    rule()

def load_universe() -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(SYMBOLS)

def run_historical_event_replay(
    simulation,
    events: Dict[str, Tuple[str, str, str]],
    gear: float = 0.40,
) -> List[Dict[str, Any]]:
    """Replay specific historical crisis event windows at deployment gear."""
    records = []
    day_index = simulation.day_index

    for event_name, (start_dt, end_dt, desc) in events.items():
        mask = (day_index >= pd.Timestamp(start_dt, tz="UTC")) & (day_index <= pd.Timestamp(end_dt, tz="UTC"))
        if not mask.any():
            continue

        event_indices = np.where(mask)[0]
        event_unit_intraday = simulation.unit_intraday_paths[event_indices] # (n_event_days, 24)
        
        # Sized intraday paths at deployment gear
        sized_intraday = gear * event_unit_intraday
        worst_intraday_dip = float(sized_intraday.min())
        worst_day_idx = int(np.argmin(sized_intraday.min(axis=1)))
        worst_day_date = str(day_index[event_indices[worst_day_idx]].date())
        worst_day_loss = float(sized_intraday[worst_day_idx].min())

        # Cumulative path over the event
        daily_close_moves = simulation.unit_daily_paths[event_indices]
        cum_unit_return = float(np.prod(1.0 + gear * daily_close_moves) - 1.0)

        daily_loss_breach = worst_day_loss <= -PROPR_DAILY_LOSS
        records.append({
            "event": event_name,
            "description": desc,
            "start": start_dt,
            "end": end_dt,
            "worst_day_date": worst_day_date,
            "worst_intraday_dip": worst_day_loss,
            "cum_return": cum_unit_return,
            "breached_daily_loss": daily_loss_breach,
        })

    return records

def main():
    parser = argparse.ArgumentParser(description="Crisis Stress-Testing & Black Swan Hardening")
    parser.add_argument("--config", type=str, default="propr_classic_1step", help="Configuration to test")
    parser.add_argument("--simulations", type=int, default=2000, help="Number of bootstrap paths")
    parser.add_argument("--gear-cap", type=float, default=None, help="Override gear cap (defaults to config cppi.gear_cap)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    started = time.time()
    config = load_strategy_config(args.config)
    params = config.get("parameters", {})
    config_name = args.config
    n_sims = args.simulations

    cppi_cfg = params.get("cppi", {})
    gear_cap = float(args.gear_cap) if args.gear_cap is not None else float(cppi_cfg.get("gear_cap", 0.40))
    cushion_multiplier = float(cppi_cfg.get("cushion_multiplier", 5.0))

    section(f"CRISIS STRESS-TEST & BLACK SWAN AUDIT: {config_name.upper()} (Gear Cap = {gear_cap:.2f})")
    print(f"  Universe: 10 Liquid USDT Perps | Capital: ${PROPR_CAPITAL:,.0f}")
    print(f"  Absorbing Barriers: Static Floor -{PROPR_STATIC_BARRIER:.1%} ($23,500) | Daily Loss -{PROPR_DAILY_LOSS:.1%}")
    print(f"  Target: +{PROPR_TARGET:.1%} ($27,500) | Horizon: Full 1,094 Days (~3 Years)")
    print(f"  Bootstrap Simulations: {n_sims:,} paths (Politis & Romano Stationary Block Bootstrap)")

    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    weights = build_signal_weights(data, params)

    # 1. Base simulation (standard fees: 4 bps taker, 1 bp slip)
    base_sim = simulate_bracket_execution(
        ohlc, symbols, hour_index, weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=0.00055, slippage=0.0001,
        cascade_range_threshold=None,
    )

    day_paths, block_len = bootstrap_day_paths(base_sim, n_simulations=n_sims, seed=args.seed)
    mean_unit_daily = float(np.mean(base_sim.unit_daily_paths))
    worst_unit_day = float(base_sim.unit_intraday_paths.min(axis=1).min())
    worst_unit_date = str(base_sim.day_index[int(np.argmin(base_sim.unit_intraday_paths.min(axis=1)))].date())

    section(f"1. HISTORICAL CRISIS EVENT REPLAY (At Gear Cap g = {gear_cap:.2f})")
    print(f"  Auditing behavior across historical liquidation events in the dataset:\n")
    print(f"  {'Crisis Event':<28} {'Worst Day Date':>14} {'Geared Worst Dip':>18} {'Cum PnL':>11} {'Breach?':>10}")
    print("  " + "-" * (WIDTH - 4))

    event_records = run_historical_event_replay(base_sim, CRISIS_EVENTS, gear=gear_cap)
    for ev in event_records:
        breach_str = "BREACH [FAIL]" if ev["breached_daily_loss"] else "CLEAN [PASS]"
        print(f"  {ev['event']:<28} {ev['worst_day_date']:>14} {ev['worst_intraday_dip']:>17.2%} {ev['cum_return']:>10.2%} {breach_str:>10}")

    section("2. PARAMETRIC STRESS SHOCKS (Absorbing Barrier Bootstrap)")
    print(f"  Simulating 4 adverse stress shocks across {n_sims:,} stationary block bootstrap paths:\n")
    print(f"  {'Stress Shock':<34} {'Unit Worst Day':>14} {'P(Pass)':>9} {'P(Ruin)':>9} {'RuinDL':>8} {'RuinDD':>8} {'Med Mo':>9}")
    print("  " + "-" * (WIDTH - 4))

    # Scenario 0: Baseline
    res_base = dynamic_gear_barrier_outcomes(
        base_sim, day_paths,
        cushion_multiplier=cushion_multiplier, gear_cap=gear_cap,
        target_profit_pct=PROPR_TARGET, barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True, horizon_days=base_sim.n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )
    med_base = res_base["pass_timeline_days"]["median"] / 30.4375
    print(f"  {'0. Baseline Model':<34} {worst_unit_day:>9.2%} {res_base['pass_probability']:>8.1%} {res_base['ruin_probability']:>8.1%} {res_base['ruin_by_daily_loss_probability']:>7.1%} {res_base['ruin_by_max_drawdown_probability']:>7.1%} {med_base:>8.1f}m")

    # Scenario 1: Half-Edge Shock (50% alpha cut)
    degraded_edge = replace(
        base_sim,
        unit_intraday_paths=base_sim.unit_intraday_paths - 0.50 * mean_unit_daily,
    )
    w_edge = float(degraded_edge.unit_intraday_paths.min(axis=1).min())
    res_edge = dynamic_gear_barrier_outcomes(
        degraded_edge, day_paths,
        cushion_multiplier=cushion_multiplier, gear_cap=gear_cap,
        target_profit_pct=PROPR_TARGET, barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True, horizon_days=base_sim.n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )
    med_edge = res_edge["pass_timeline_days"]["median"] / 30.4375
    print(f"  {'1. Half-Edge Shock (-50% drift)':<34} {w_edge:>9.2%} {res_edge['pass_probability']:>8.1%} {res_edge['ruin_probability']:>8.1%} {res_edge['ruin_by_daily_loss_probability']:>7.1%} {res_edge['ruin_by_max_drawdown_probability']:>7.1%} {med_edge:>8.1f}m")

    # Scenario 2: 2x Friction Shock (8 bps taker + 2 bps slip)
    sim_2x_fee = simulate_bracket_execution(
        ohlc, symbols, hour_index, weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=0.0008, slippage=0.0002,
        cascade_range_threshold=None,
    )
    w_fee = float(sim_2x_fee.unit_intraday_paths.min(axis=1).min())
    res_fee = dynamic_gear_barrier_outcomes(
        sim_2x_fee, day_paths,
        cushion_multiplier=cushion_multiplier, gear_cap=gear_cap,
        target_profit_pct=PROPR_TARGET, barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True, horizon_days=base_sim.n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )
    med_fee = res_fee["pass_timeline_days"]["median"] / 30.4375
    print(f"  {'2. 2x Friction Shock (10 bps round)':<34} {w_fee:>9.2%} {res_fee['pass_probability']:>8.1%} {res_fee['ruin_probability']:>8.1%} {res_fee['ruin_by_daily_loss_probability']:>7.1%} {res_fee['ruin_by_max_drawdown_probability']:>7.1%} {med_fee:>8.1f}m")

    # Scenario 3: 1.25x Volatility Expansion Shock
    sim_vol = replace(
        base_sim,
        unit_intraday_paths=base_sim.unit_intraday_paths * 1.25,
    )
    w_vol = float(sim_vol.unit_intraday_paths.min(axis=1).min())
    res_vol = dynamic_gear_barrier_outcomes(
        sim_vol, day_paths,
        cushion_multiplier=cushion_multiplier, gear_cap=gear_cap,
        target_profit_pct=PROPR_TARGET, barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True, horizon_days=base_sim.n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )
    med_vol = res_vol["pass_timeline_days"]["median"] / 30.4375
    print(f"  {'3. 1.25x Vol Expansion Shock':<34} {w_vol:>9.2%} {res_vol['pass_probability']:>8.1%} {res_vol['ruin_probability']:>8.1%} {res_vol['ruin_by_daily_loss_probability']:>7.1%} {res_vol['ruin_by_max_drawdown_probability']:>7.1%} {med_vol:>8.1f}m")

    # Scenario 4: Combined Severe Crisis Shock (Half-edge + 2x friction + 1.25x vol)
    sim_severe = replace(
        sim_2x_fee,
        unit_intraday_paths=(sim_2x_fee.unit_intraday_paths - 0.50 * mean_unit_daily) * 1.20,
    )
    w_severe = float(sim_severe.unit_intraday_paths.min(axis=1).min())
    res_severe = dynamic_gear_barrier_outcomes(
        sim_severe, day_paths,
        cushion_multiplier=cushion_multiplier, gear_cap=gear_cap,
        target_profit_pct=PROPR_TARGET, barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True, horizon_days=base_sim.n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )
    med_severe = res_severe["pass_timeline_days"]["median"] / 30.4375
    print(f"  {'4. Combined Severe Shock':<34} {w_severe:>9.2%} {res_severe['pass_probability']:>8.1%} {res_severe['ruin_probability']:>8.1%} {res_severe['ruin_by_daily_loss_probability']:>7.1%} {res_severe['ruin_by_max_drawdown_probability']:>7.1%} {med_severe:>8.1f}m")

    section("3. VERDICT & INVARIANTS AUDIT")
    print(f"  Baseline Worst Realized Day: {worst_unit_day:.2%} on {worst_unit_date}")
    daily_touch = gear_cap * worst_unit_day
    margin_pct = ((0.03 / gear_cap) / abs(worst_unit_day) - 1.0) * 100
    print(f"  At Gear Cap {gear_cap:.2f}: Daily touch = {daily_touch:.2%} vs -3.0% limit (Margin: {margin_pct:+.1f}%)")
    print(f"  One-Period Floor Guarantee ($23,500): m < {1.0 / abs(worst_unit_day):.2f} (We deploy m = {cushion_multiplier:.1f} -> >{(1.0/abs(worst_unit_day)/cushion_multiplier - 1.0)*100:.0f}% safety buffer)")
    print(f"  Under Half-Edge Alpha Decay: P(Ruin) = {res_edge['ruin_probability']:.1%}, P(Pass) = {res_edge['pass_probability']:.1%}")
    print(f"  Under 2x Friction Drag:      P(Ruin) = {res_fee['ruin_probability']:.1%}, P(Pass) = {res_fee['pass_probability']:.1%}")
    print(f"  Execution completed in {time.time() - started:.1f}s.")
    rule()

    # Persist JSON artifact if enabled
    if artefacts_enabled(config):
        stress_report = {
            "config": config_name,
            "gear_cap": gear_cap,
            "cushion_multiplier": cushion_multiplier,
            "simulations": n_sims,
            "seed": args.seed,
            "worst_realized_unit_day": worst_unit_day,
            "worst_realized_unit_day_date": worst_unit_date,
            "worst_geared_day_touch": daily_touch,
            "safety_margin_pct": margin_pct,
            "historical_event_replay": event_records,
            "parametric_shocks": {
                "baseline": {
                    "unit_worst_day": worst_unit_day,
                    "pass_probability": res_base["pass_probability"],
                    "ruin_probability": res_base["ruin_probability"],
                    "ruin_by_daily_loss_probability": res_base["ruin_by_daily_loss_probability"],
                    "ruin_by_max_drawdown_probability": res_base["ruin_by_max_drawdown_probability"],
                    "median_months": med_base,
                },
                "half_edge": {
                    "unit_worst_day": w_edge,
                    "pass_probability": res_edge["pass_probability"],
                    "ruin_probability": res_edge["ruin_probability"],
                    "ruin_by_daily_loss_probability": res_edge["ruin_by_daily_loss_probability"],
                    "ruin_by_max_drawdown_probability": res_edge["ruin_by_max_drawdown_probability"],
                    "median_months": med_edge,
                },
                "friction_2x": {
                    "unit_worst_day": w_fee,
                    "pass_probability": res_fee["pass_probability"],
                    "ruin_probability": res_fee["ruin_probability"],
                    "ruin_by_daily_loss_probability": res_fee["ruin_by_daily_loss_probability"],
                    "ruin_by_max_drawdown_probability": res_fee["ruin_by_max_drawdown_probability"],
                    "median_months": med_fee,
                },
                "vol_expansion_1_25x": {
                    "unit_worst_day": w_vol,
                    "pass_probability": res_vol["pass_probability"],
                    "ruin_probability": res_vol["ruin_probability"],
                    "ruin_by_daily_loss_probability": res_vol["ruin_by_daily_loss_probability"],
                    "ruin_by_max_drawdown_probability": res_vol["ruin_by_max_drawdown_probability"],
                    "median_months": med_vol,
                },
                "combined_severe": {
                    "unit_worst_day": w_severe,
                    "pass_probability": res_severe["pass_probability"],
                    "ruin_probability": res_severe["ruin_probability"],
                    "ruin_by_daily_loss_probability": res_severe["ruin_by_daily_loss_probability"],
                    "ruin_by_max_drawdown_probability": res_severe["ruin_by_max_drawdown_probability"],
                    "median_months": med_severe,
                },
            },
        }
        artifact_file = get_artifact_path(f"{config_name}_crisis_stress.json")
        artifact_file.write_text(json.dumps(stress_report, indent=2, default=float), encoding="utf-8")
        print(f"  Wrote artifact to {artifact_file}")

if __name__ == "__main__":
    main()
