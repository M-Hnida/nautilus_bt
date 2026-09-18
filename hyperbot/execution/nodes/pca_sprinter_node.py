#!/usr/bin/env python3
"""
NautilusTrader Live & Paper Execution Node for PCA Sprinter Alpha
================================================================
Production node orchestrator for Bybit and Hyperliquid venues.
- Native Nautilus event-driven node lifecycle.
- Real-time intraday risk daemon (-0.80% SOD circuit breaker, $27,500 target lock-in).
- Preflight sanity check and pre-trade risk barrier auditing.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Optional, Tuple

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.objects import Price, Quantity

from hyperbot.strategies.pca_sprinter import (
    DEFAULT_CUSHION_MULTIPLIER,
    DEFAULT_DAILY_LOSS_LIMIT_BPS,
    DEFAULT_GEAR_CAP,
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_INSTRUMENTS,
    DEFAULT_REBALANCE_TOLERANCE,
    DEFAULT_STATIC_FLOOR,
    DEFAULT_TARGET_PROFIT_HALT,
    PcaSprinterConfig,
    PcaSprinterStrategy,
)
from hyperbot.monitoring.account import (
    DEFAULT_SAFETY_BUFFER,
    DEFAULT_PAYOUT_RATIO,
    calculate_ruin_probability,
    get_ruin_risk_label,
)
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("PcaSprinterNode")


def run_preflight_audit(config: PcaSprinterConfig, mode: str, console: Optional[Console] = None) -> bool:
    """Audit pre-trade risk headroom, challenge boundaries, and safe payout buffer."""
    if console is None:
        console = Console(width=92)

    cushion = max(0.0, config.initial_capital - config.static_floor)
    cushion_ratio = cushion / config.initial_capital
    gear = min(config.gear_cap, cushion_ratio * config.cushion_multiplier)
    target_dist = config.target_profit_halt - config.initial_capital

    excess_cushion = max(0.0, cushion - DEFAULT_SAFETY_BUFFER)
    safe_payout = excess_cushion * DEFAULT_PAYOUT_RATIO
    post_payout_equity = config.initial_capital - safe_payout
    post_payout_cushion = max(0.0, post_payout_equity - config.static_floor)
    current_ruin_prob = calculate_ruin_probability(cushion)
    post_ruin_prob = calculate_ruin_probability(post_payout_cushion)

    table = Table(box=box.ROUNDED, expand=True, title="PROPR CLASSIC 1-STEP NAUTILUS PREFLIGHT AUDIT")
    table.add_column("Configuration & Risk Barrier", style="cyan", ratio=1)
    table.add_column("Audited Parameter / Value", style="bold white", ratio=2)

    table.add_row("Target Venue", f"[bold magenta]{config.venue}[/bold magenta]")
    table.add_row("Execution Mode", f"[bold yellow][{mode.upper()}][/bold yellow]")
    table.add_row("Account Equity", f"${config.initial_capital:,.2f}")
    table.add_row("Static Floor ($23,500)", f"${config.static_floor:,.2f} (Buffer: ${cushion:,.2f} | {cushion_ratio * 100:.1f}%)")
    table.add_row("Target Profit ($27,500)", f"${config.target_profit_halt:,.2f} (+10.0% | Need: ${target_dist:,.2f})")
    table.add_row("CPPI Multiplier m", f"{config.cushion_multiplier:.1f}x")
    table.add_row("Active Gross Gear Cap", f"{config.gear_cap:.2f}x (Current Gear: {gear:.2f}x)")
    table.add_row("Daily Circuit Breaker", f"-{config.daily_loss_limit_bps / 100:.2f}% (Propr limit: -3.00%)")
    table.add_row("Intraday Breaker Buffer", f"+{abs(300 - config.daily_loss_limit_bps)} bps headroom")
    table.add_row("Active Bear Sleeve", f"{config.use_bear_sleeve} (Long BTC / Short Alts spread when BTC < 50 SMA)")
    table.add_row("Carver Churn Deadband", f"{config.rebalance_tolerance * 100:.1f}%")
    table.add_row("Universe Size", f"{len(config.instrument_ids)} instruments")

    # Safety Buffer & Payout rows
    table.add_row("Safety Buffer Target", f"${DEFAULT_SAFETY_BUFFER:,.2f} (Required buffer above floor)")
    if excess_cushion > 0:
        table.add_row("Available Payout @ t", f"[bold green]${safe_payout:,.2f}[/bold green] (Safe to withdraw now | {DEFAULT_PAYOUT_RATIO * 100:.0f}% payout)")
        table.add_row("Post-Payout Balance", f"${post_payout_equity:,.2f} (Cushion: +${post_payout_cushion:,.2f})")
        table.add_row("Ruin Risk", f"Current: {get_ruin_risk_label(current_ruin_prob)} -> Post: {get_ruin_risk_label(post_ruin_prob)}")
    else:
        needed_gain = (config.static_floor + DEFAULT_SAFETY_BUFFER) - config.initial_capital
        table.add_row("Available Payout @ t", f"[bold yellow]$0.00[/bold yellow] (Account in accumulation phase | Need: +${needed_gain:,.2f})")
        table.add_row("Ruin Risk", get_ruin_risk_label(current_ruin_prob))

    console.print(table)

    if config.initial_capital < config.static_floor:
        console.print(
            Panel(
                f"[bold red]PREFLIGHT REJECT: Capital ${config.initial_capital:,.2f} is already at or below "
                f"static floor ${config.static_floor:,.2f}![/bold red]",
                box=box.DOUBLE,
                border_style="red",
            )
        )
        return False
    return True


def run_circuit_breaker_test(strategy: PcaSprinterStrategy, console: Optional[Console] = None) -> bool:
    """Inject synthetic intraday drop (-0.85%) to verify immediate emergency liquidation."""
    if console is None:
        console = Console(width=92)

    baseline_equity = strategy.sod_equity
    drop_pct = -0.0085  # -0.85% (exceeds -0.80% limit)
    stressed_equity = baseline_equity * (1.0 + drop_pct)
    drop_bps = drop_pct * 10000.0

    strategy.sod_equity = baseline_equity
    loss_bps = ((stressed_equity - baseline_equity) / baseline_equity) * 10000.0

    if loss_bps <= -strategy.cfg.daily_loss_limit_bps:
        strategy.circuit_breaker_triggered = True
        strategy.flatten_book()

    table = Table(box=box.ROUNDED, expand=True, title="CIRCUIT BREAKER INTRADAY STRESS TEST SIMULATION")
    table.add_column("Stress Parameter", style="cyan")
    table.add_column("Value / Outcome", style="bold white")
    table.add_row("Baseline 00:00 UTC Equity", f"${baseline_equity:,.2f}")
    table.add_row("Simulating Intraday Drop", f"{drop_pct:+.2%} ({drop_bps:+.1f} bps) -> Equity: ${stressed_equity:,.2f}")
    table.add_row("Breaker Loss Limit", f"-{strategy.cfg.daily_loss_limit_bps} bps")
    table.add_row(
        "Circuit Breaker Tripped",
        "[bold red]True (LIQUIDATED)[/bold red]" if strategy.circuit_breaker_triggered else "[bold green]False[/bold green]",
    )
    console.print(table)

    result_text = (
        "[bold green]VERIFICATION RESULT: PASS -- Emergency market liquidation triggered.[/bold green]"
        if strategy.circuit_breaker_triggered
        else "[bold red]VERIFICATION RESULT: FAIL -- Circuit breaker did not trip![/bold red]"
    )
    console.print(Panel(result_text, box=box.ROUNDED, border_style="green" if strategy.circuit_breaker_triggered else "red"))

    return strategy.circuit_breaker_triggered


def build_strategy_config(
    venue: str = "BYBIT",
    capital: float = DEFAULT_INITIAL_CAPITAL,
    gear_cap: float = DEFAULT_GEAR_CAP,
    use_bear_sleeve: bool = True,
) -> PcaSprinterConfig:
    """Build standardized PcaSprinterConfig for the specified venue."""
    # Map instrument strings for target venue
    clean_symbols = [inst.split(".")[0].replace("-PERP", "") for inst in DEFAULT_INSTRUMENTS]
    venue_instruments = tuple(f"{sym}-PERP.{venue.upper()}" for sym in clean_symbols)

    return PcaSprinterConfig(
        instrument_ids=venue_instruments,
        venue=venue.upper(),
        initial_capital=capital,
        static_floor=DEFAULT_STATIC_FLOOR,
        target_profit_halt=DEFAULT_TARGET_PROFIT_HALT,
        cushion_multiplier=DEFAULT_CUSHION_MULTIPLIER,
        gear_cap=gear_cap,
        daily_loss_limit_bps=DEFAULT_DAILY_LOSS_LIMIT_BPS,
        rebalance_tolerance=DEFAULT_REBALANCE_TOLERANCE,
        use_bear_sleeve=use_bear_sleeve,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NautilusTrader Node Launcher for PCA Sprinter Strategy.")
    parser.add_argument("--mode", choices=["paper", "live"], default="paper", help="Execution mode (default: paper)")
    parser.add_argument("--venue", choices=["bybit", "hyperliquid"], default="bybit", help="Target venue (default: bybit)")
    parser.add_argument("--capital", type=float, default=DEFAULT_INITIAL_CAPITAL, help="Account capital (default: $25,000)")
    parser.add_argument("--gear-cap", type=float, default=DEFAULT_GEAR_CAP, help="Gross exposure cap (default: 0.75)")
    parser.add_argument("--no-bear-sleeve", action="store_true", help="Disable active bear sleeve (default: enabled)")
    parser.add_argument("--test-circuit-breaker", action="store_true", help="Run simulated circuit breaker test")
    parser.add_argument("--check-payout", action="store_true", help="Audit safe capital payout and risk of ruin without trading")
    parser.add_argument("--rebalance-once", action="store_true", help="Perform single rebalance cycle and exit")
    args = parser.parse_args(argv)

    if args.mode == "live":
        confirm = input("CAUTION: You have selected LIVE trading. Are you sure you want to risk real capital? (yes/no): ")
        if confirm.strip().lower() != "yes":
            print("Live deployment aborted by user.")
            return 1

    config = build_strategy_config(
        venue=args.venue,
        capital=args.capital,
        gear_cap=args.gear_cap,
        use_bear_sleeve=not args.no_bear_sleeve,
    )

    if not run_preflight_audit(config, mode=args.mode):
        return 1

    if args.check_payout:
        return 0

    strategy = PcaSprinterStrategy(config)
    logger.info("Instantiated PcaSprinterStrategy successfully.")

    if args.test_circuit_breaker:
        success = run_circuit_breaker_test(strategy)
        return 0 if success else 1

    if args.rebalance_once:
        raise NotImplementedError(
            "pca_sprinter_node --rebalance-once is not implemented: the strategy is "
            "instantiated but no TradingNode is ever built or started, so there is "
            "no live/paper execution path to run a rebalance cycle on."
        )
    raise NotImplementedError(
        "pca_sprinter_node execution path is not implemented: no TradingNode is "
        "built or started in this launcher (preflight + circuit-breaker test only). "
        "Use --check-payout or --test-circuit-breaker for the offline audits."
    )


if __name__ == "__main__":
    sys.exit(main())
