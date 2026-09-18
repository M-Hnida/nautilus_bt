#!/usr/bin/env python3
"""
Unified Live / Paper Execution Runner
=====================================
Automated deployment engine for Propr Classic 1-Step ($25,000 challenge):
- Venues: Bybit V5 Unified Perps or Hyperliquid L1
- Modes: Paper (safe dry-run simulation) or Live Capital
- Real-time pre-emptive -2.20% SOD daily loss circuit breaker
- Cushion-proportional (CPPI) dynamic gearing with Asymmetric Volatility Haircut (AVH)
- 5% Carver deadband rebalancing filter
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.data_loader import load_symbol as _load_symbol
from hyperbot.execution.venues.bybit_executor import (
    BybitPropExecutor,
    DEFAULT_CIRCUIT_BREAKER_LOSS,
    DEFAULT_CUSHION_MULTIPLIER,
    DEFAULT_GEAR_CAP,
    DEFAULT_PROP_CAPITAL,
    DEFAULT_REBALANCE_TOLERANCE,
    DEFAULT_STATIC_FLOOR,
    DEFAULT_SYMBOLS,
)
from vectorflow.strategies.prop_firm_multi_factor import (
    DEFAULT_PROP_MAX_ASSET_WEIGHT,
    DEFAULT_PROP_TOP_ASSETS_COUNT,
    compute_propr_cppi_allocations,
)

SYMBOLS_10 = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("LiveExecutionRunner")


def load_recent_market_panels(lookback_days: int = 40) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load latest historical daily close, volume, and funding data."""
    closes_dict = {}
    volumes_dict = {}
    fundings_dict = {}

    for sym in SYMBOLS_10:
        df = _load_symbol(sym)
        daily = df.resample("1D").agg({
            "close": "last",
            "volume": "sum",
            "funding": "mean",
        }).dropna()
        
        recent = daily.iloc[-lookback_days:]
        closes_dict[sym] = recent["close"]
        volumes_dict[sym] = recent["volume"]
        fundings_dict[sym] = recent["funding"].fillna(0.0001)

    closes_df = pd.DataFrame(closes_dict)
    volumes_df = pd.DataFrame(volumes_dict)
    fundings_df = pd.DataFrame(fundings_dict)
    return closes_df, volumes_df, fundings_df


def run_preflight_audit(executor: BybitPropExecutor, preset_name: str = "") -> bool:
    """Audit account capital, cushion, and safety limits before execution."""
    equity, pnl_pct = executor.check_and_update_session_baseline()
    cushion = max(equity - executor.static_floor, 0.0)
    cushion_ratio = cushion / max(equity, 1e-12)
    gear = min(executor.cushion_multiplier * cushion_ratio, executor.gear_cap)

    print("\n" + "=" * 76)
    print("                PROPR CLASSIC 1-STEP PREFLIGHT AUDIT                ")
    print("=" * 76)
    if preset_name:
        print(f"  Active Preset:          {preset_name}")
    print(f"  Execution Mode:         {'[LIVE REAL CAPITAL]' if not executor.dry_run else '[PAPER / DRY-RUN]'}")
    print(f"  Account Equity:         ${equity:,.2f}")
    print(f"  Static Floor ($23,500): ${executor.static_floor:,.2f} (Breach Buffer: ${cushion:,.2f})")
    if executor.target_profit_halt:
        target_dist = executor.target_profit_halt - equity
        print(f"  Target Profit ($27,500): ${executor.target_profit_halt:,.2f} (+10.0% | Need: ${target_dist:,.2f})")
    print(f"  Cushion Ratio:          {cushion_ratio * 100:.2f}%")
    print(f"  CPPI Multiplier m:      {executor.cushion_multiplier:.1f}x")
    print(f"  Deployed Gear Cap:      {executor.gear_cap:.2f} (Active Gear: {gear:.2f})")
    print(f"  Today's Session PnL:    {pnl_pct:>+.2%}")
    print(f"  Daily Circuit Breaker:  -{executor.circuit_breaker_loss * 100:.2f}% (Prop firm limit: -3.00%)")
    print(f"  Pre-emptive Safety Headroom: +{abs(0.030 - executor.circuit_breaker_loss) * 10000:.0f} bps")
    print(f"  Carver Deadband Churn:  {executor.rebalance_tolerance * 100:.1f}%")
    print("=" * 76)

    if equity < executor.static_floor:
        logger.critical(f"PREFLIGHT FAIL: Equity ${equity:,.2f} is already below static floor ${executor.static_floor:,.2f}!")
        return False
    return True


def run_circuit_breaker_stress_test(executor: BybitPropExecutor) -> None:
    """Simulate a -2.25% intraday drop to verify immediate emergency liquidation."""
    print("\n" + "=" * 76)
    print("         CIRCUIT BREAKER INTRADAY STRESS TEST SIMULATION            ")
    print("=" * 76)
    equity, _ = executor.check_and_update_session_baseline()
    print(f"  Baseline 00:00 UTC Equity: ${equity:,.2f}")
    print(f"  Injecting synthetic intraday equity draw: -2.35% (Drop to ${equity * (1.0 - 0.0235):,.2f})...")
    
    # Temporarily override baseline equity to test circuit breaker
    executor.session_baseline_equity = equity / (1.0 - 0.0235)
    tripped = executor.run_circuit_breaker_check()
    print(f"  Circuit Breaker Tripped:   {tripped} (Expected: True)")
    print(f"  Breaker State Flag:        {executor.circuit_breaker_triggered}")
    print("=" * 76)
    if tripped:
        print("  VERIFICATION RESULT: PASS -- Emergency liquidation successfully triggered.\n")
    else:
        print("  VERIFICATION RESULT: FAIL -- Breaker did not trip!\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live/Paper Execution Engine for Propr CPPI Dispersion Strategy.")
    parser.add_argument("--venue", choices=["bybit", "hyperliquid"], default="bybit", help="Execution venue")
    parser.add_argument("--mode", choices=["paper", "live"], default="paper", help="Execution mode (default: paper)")
    parser.add_argument("--preset", choices=["sprinter", "cppi"], default="sprinter", help="Strategy preset: sprinter (fast pass, 0.6x gross, -0.80% breaker) or cppi (conservative, 0.4x gross, -2.20% breaker)")
    parser.add_argument("--test-circuit-breaker", action="store_true", help="Simulate a -2.25% drop to test circuit breaker")
    parser.add_argument("--rebalance-once", action="store_true", help="Perform a single 00:00 UTC rebalance pass and exit")
    parser.add_argument("--daemon", action="store_true", help="Run continuous 60s equity risk daemon")
    args = parser.parse_args()

    is_dry_run = (args.mode == "paper")
    if not is_dry_run:
        confirm = input("CAUTION: You have selected --mode live. Are you sure you want to trade LIVE CAPITAL? (yes/no): ")
        if confirm.strip().lower() != "yes":
            print("Aborting live execution.")
            sys.exit(0)

    # Preset configurations
    if args.preset == "sprinter":
        gear_cap = 0.75
        circuit_breaker_loss = 0.008  # -0.80% daily hard stop (huge 220 bps buffer to -3.0%)
        cushion_multiplier = 4.0
        preset_title = "PROP SPRINTER (Fast Challenge Pass in ~36 days, -0.80% Breaker, 0.75x Gear)"
    else:
        gear_cap = DEFAULT_GEAR_CAP
        circuit_breaker_loss = DEFAULT_CIRCUIT_BREAKER_LOSS
        cushion_multiplier = DEFAULT_CUSHION_MULTIPLIER
        preset_title = "PROPR CPPI FLOOR PROTECTED (Floor $23,500, m=6.0, -2.20% Breaker, 0.40x Gear)"

    target_profit_halt = 27500.0  # +10% target on $25,000 challenge

    executor = BybitPropExecutor(
        dry_run=is_dry_run,
        static_floor=DEFAULT_STATIC_FLOOR,
        cushion_multiplier=cushion_multiplier,
        gear_cap=gear_cap,
        circuit_breaker_loss=circuit_breaker_loss,
        rebalance_tolerance=DEFAULT_REBALANCE_TOLERANCE,
        target_profit_halt=target_profit_halt,
    )

    if not run_preflight_audit(executor, preset_name=preset_title):
        sys.exit(1)

    if args.test_circuit_breaker:
        run_circuit_breaker_stress_test(executor)
        sys.exit(0)

    logger.info("Loading latest daily market data panels for alpha computation...")
    closes, volumes, fundings = load_recent_market_panels(lookback_days=50)

    if args.rebalance_once or not args.daemon:
        logger.info("Executing Propr CPPI rebalance cycle...")
        result = executor.rebalance_daily_cppi(
            closes=closes,
            volumes=volumes,
            fundings=fundings,
            params={
                "top_assets_count": DEFAULT_PROP_TOP_ASSETS_COUNT,
                "max_asset_weight": DEFAULT_PROP_MAX_ASSET_WEIGHT,
                "use_vol_haircut": True,
                "vol_haircut_threshold": 0.010,
                "use_cushion_ratchet": True,
                "max_ratchet_gear": 0.44,
            },
        )
        print("\n" + "=" * 76)
        print("                   DAILY REBALANCE SUMMARY PASS                     ")
        print("=" * 76)
        print(f"  Status:             {result['status'].upper()}")
        print(f"  Current Equity:     ${result['current_equity']:,.2f}")
        print("  Target Allocations (Top-4 Breadth, Sortino Risk Parity, AVH Protected):")
        for sym, weight in result["target_weights"].items():
            if abs(weight) > 0.0001:
                print(f"    - {sym:<12}: {weight:>+6.2%} (~${result['current_equity'] * weight:,.2f})")
        print(f"  Total Orders Placed: {len(result['orders'])}")
        print("=" * 76 + "\n")

    if args.daemon:
        logger.info("Starting continuous high-frequency intraday risk daemon (polling every 60s)...")
        try:
            while True:
                time.sleep(60)
                tripped = executor.run_circuit_breaker_check()
                if tripped:
                    logger.critical("Daemon stopped: Circuit breaker triggered.")
                    break
        except KeyboardInterrupt:
            logger.info("Risk daemon terminated by user.")


if __name__ == "__main__":
    main()
