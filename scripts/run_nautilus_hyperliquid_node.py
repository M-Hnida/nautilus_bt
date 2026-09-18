#!/usr/bin/env python3
"""
NautilusTrader Hyperliquid Node Launcher
========================================
Runs the Propr CPPI Dispersion strategy on Hyperliquid L1 Perps via NautilusTrader.
- Event-driven execution on 10 liquid perpetuals.
- Real-time sub-millisecond on_quote_tick circuit breaker (-2.20% daily loss).
- Agent Wallet authentication and transaction signing.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperbot.strategies.propr_cppi_dispersion import (
    ProprCppiDispersionStrategy,
    ProprCppiStrategyConfig,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("NautilusHyperliquidNode")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NautilusTrader Hyperliquid Node for Propr CPPI.")
    parser.add_argument("--mode", choices=["paper", "live"], default="paper", help="Execution mode (paper or live)")
    parser.add_argument("--capital", type=float, default=25000.0, help="Initial capital (default: $25,000)")
    parser.add_argument("--gear-cap", type=float, default=0.40, help="Max gross exposure cap (default: 0.40)")
    args = parser.parse_args()

    logger.info(f"Configuring Propr CPPI Nautilus Strategy ({args.mode.upper()} mode, Capital: ${args.capital:,.2f})...")
    config = ProprCppiStrategyConfig(
        initial_capital=args.capital,
        static_floor=23500.0,
        cushion_multiplier=6.0,
        gear_cap=args.gear_cap,
        daily_loss_limit_bps=220,  # -2.20% circuit breaker
        top_assets_count=4,
        max_asset_weight=0.25,
        use_vol_haircut=True,
        vol_haircut_threshold=0.010,
        use_cushion_ratchet=True,
        max_ratchet_gear=0.44,
    )

    print("\n" + "=" * 76)
    print("           NAUTILUS TRADER HYPERLIQUID NODE PREFLIGHT AUDIT         ")
    print("=" * 76)
    print(f"  Execution Venue:        HYPERLIQUID L1 PERPETUALS")
    print(f"  Execution Mode:         [{args.mode.upper()}]")
    print(f"  Target Capital:         ${config.initial_capital:,.2f}")
    print(f"  Static Drawdown Floor:  ${config.static_floor:,.2f} (-6.0%)")
    print(f"  CPPI Multiplier:        {config.cushion_multiplier:.1f}x")
    print(f"  Nominal Gear Cap:       {config.gear_cap:.2f} (Max Ratchet: {config.max_ratchet_gear:.2f})")
    print(f"  Daily Circuit Breaker:  -{config.daily_loss_limit_bps / 100:.2f}% (Pre-empts -3.0% limit)")
    print(f"  AVH Vol Haircut:        {config.use_vol_haircut} (Threshold: {config.vol_haircut_threshold*100:.1f}%)")
    print(f"  Universe Breadth:       Top {config.top_assets_count} of 10 liquid perps (Cap: {config.max_asset_weight:.2f})")
    print(f"  Audit Journal Path:     {config.journal_path}")
    print("=" * 76)

    strategy = ProprCppiDispersionStrategy(config)
    logger.info("Successfully constructed ProprCppiDispersionStrategy instance.")
    raise NotImplementedError(
        "run_nautilus_hyperliquid_node execution path is not implemented: the "
        "strategy is constructed but never attached to a Nautilus TradingNode, "
        "so nothing runs. Wiring the node (venues, data, execution) is still TODO."
    )


if __name__ == "__main__":
    main()
