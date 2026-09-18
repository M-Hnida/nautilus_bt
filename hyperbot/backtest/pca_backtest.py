#!/usr/bin/env python3
"""
NautilusTrader Native Backtest Engine for PCA Sprinter Strategy
===============================================================
Executes PcaSprinterStrategy directly inside NautilusTrader's native
event-driven BacktestEngine:
1. Constructs CryptoPerpetual instruments for the 10-asset universe.
2. Converts historical daily OHLCV bars into native Nautilus Bar objects.
3. Attaches PcaSprinterStrategy with dynamic CPPI gearing & intraday circuit breaker.
4. Executes native engine.run() and produces audited performance reports.

Shared wiring (instruments, bar loader) lives in hyperbot.backtest.engine.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any, Dict, Optional
import pandas as pd

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Currency, Money

from hyperbot.strategies.pca_sprinter import (
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_STATIC_FLOOR,
    DEFAULT_TARGET_PROFIT_HALT,
    DEFAULT_GEAR_CAP,
    DEFAULT_DAILY_LOSS_LIMIT_BPS,
    PcaSprinterConfig,
    PcaSprinterStrategy,
)
from hyperbot.backtest.engine import (
    SYMBOLS,
    create_crypto_perpetual,
    load_nautilus_bars,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("NautilusBacktest")


def run_nautilus_sprinter_backtest(
    capital: float = DEFAULT_INITIAL_CAPITAL,
    gear_cap: float = DEFAULT_GEAR_CAP,
    use_bear_sleeve: bool = True,
    continuous: bool = False,
    timeframe: str = "1D",
    venue_str: str = "BYBIT",
) -> Dict[str, Any]:
    """Execute PcaSprinterStrategy through NautilusTrader BacktestEngine."""
    mode_str = "Continuous 3-Year Compounding" if continuous else "Prop Firm Sprint Mode (Target Halt +$2,500)"
    bar_tf = "1-HOUR" if timeframe.upper() == "1H" else "1-DAY"
    logger.info(f"Configuring native Nautilus BacktestEngine (Capital: ${capital:,.2f}, Timeframe: {bar_tf}, Mode: {mode_str}, Venue: {venue_str})...")

    engine = BacktestEngine(
        BacktestEngineConfig(
            logging=LoggingConfig(log_level="WARN", log_colors=False, bypass_logging=True),
        )
    )

    venue = Venue(venue_str)
    usdt = Currency.from_str("USDT")

    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=usdt,
        starting_balances=[Money(capital, usdt)],
    )

    # Add instruments
    instruments = {}
    for sym in SYMBOLS:
        inst = create_crypto_perpetual(sym, venue_str=venue_str)
        engine.add_instrument(inst)
        instruments[inst.id.value] = inst

    # Load and add data
    logger.info(f"Loading and converting historical {bar_tf} bars for the 10-asset universe...")
    bars_dict, funding_lookup = load_nautilus_bars(SYMBOLS, timeframe=timeframe, venue_str=venue_str)

    total_bars = sum(len(b) for b in bars_dict.values())
    logger.info(f"Adding {total_bars:,} total {bar_tf} bars across 10 instruments into BacktestEngine...")

    for inst_str, bars in bars_dict.items():
        engine.add_data(bars)

    # Build and add strategy
    inst_ids = tuple(f"{sym}-PERP.{venue_str}" for sym in SYMBOLS)
    target_profit = float("inf") if continuous else DEFAULT_TARGET_PROFIT_HALT

    strategy_config = PcaSprinterConfig(
        instrument_ids=inst_ids,
        venue=venue_str,
        initial_capital=capital,
        static_floor=DEFAULT_STATIC_FLOOR,
        target_profit_halt=target_profit,
        cushion_multiplier=4.0,
        gear_cap=gear_cap,
        daily_loss_limit_bps=DEFAULT_DAILY_LOSS_LIMIT_BPS,
        use_funding_filter=True,
        use_bear_sleeve=use_bear_sleeve,
        funding_lookup=funding_lookup,
        bar_timeframe=bar_tf,
    )

    strategy = PcaSprinterStrategy(strategy_config)
    engine.add_strategy(strategy)

    logger.info("Running event-driven backtest simulation through NautilusTrader...")
    engine.run()

    account = engine.portfolio.account(venue)
    ending_equity = float(account.balance_total()) if account else capital
    total_ret = (ending_equity - capital) / capital

    logger.info(f"Nautilus Backtest Finished! Final Equity: ${ending_equity:,.2f} (Total Return: {total_ret:+.2%})")

    orders_report = engine.trader.generate_orders_report()
    fills_report = engine.trader.generate_fills_report()
    positions_report = engine.trader.generate_positions_report()
    account_report = engine.trader.generate_account_report(venue)

    if hasattr(strategy, "equity_history") and len(strategy.equity_history) > 0:
        eq_ts, eq_vals = zip(*strategy.equity_history)
        totals = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_ts), name="equity")
        totals = totals[~totals.index.duplicated(keep="last")].sort_index()
    elif account_report is not None and "total" in account_report:
        totals = account_report["total"].astype(float)
    else:
        totals = pd.Series([capital], index=[pd.Timestamp.now(tz="UTC")])

    max_balance = float(totals.max())
    min_balance = float(totals.min())
    running_peak = totals.cummax()
    max_dd_pct = float(((totals - running_peak) / running_peak).min()) if len(totals) > 0 else 0.0

    hits = totals[totals >= DEFAULT_TARGET_PROFIT_HALT]
    target_passed_date = str(hits.index[0]) if len(hits) > 0 else None

    engine.reset()
    engine.dispose()

    return {
        "initial_capital": capital,
        "ending_equity": ending_equity,
        "total_return": total_ret,
        "max_balance": max_balance,
        "min_balance": min_balance,
        "max_dd_pct": max_dd_pct,
        "target_reached": strategy.target_reached,
        "target_passed_date": target_passed_date,
        "total_orders": len(orders_report) if orders_report is not None else 0,
        "total_fills": len(fills_report) if fills_report is not None else 0,
        "orders_report": orders_report,
        "fills_report": fills_report,
        "positions_report": positions_report,
        "account_report": account_report,
        "equity_series": totals,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run NautilusTrader Native Backtest for PCA Sprinter.")
    parser.add_argument("--capital", type=float, default=DEFAULT_INITIAL_CAPITAL, help="Starting capital (default: $25,000)")
    parser.add_argument("--gear-cap", type=float, default=DEFAULT_GEAR_CAP, help="Gross gear cap (default: 0.75)")
    parser.add_argument("--timeframe", type=str, default="1d", choices=["1d", "1h", "1D", "1H"], help="Bar timeframe (1d or 1h, default: 1d)")
    parser.add_argument("--continuous", action="store_true", help="Run 3-year continuous compounding instead of sprint milestone halt")
    parser.add_argument("--no-bear-sleeve", action="store_true", help="Disable active bear sleeve")
    args = parser.parse_args(argv)

    res = run_nautilus_sprinter_backtest(
        capital=args.capital,
        gear_cap=args.gear_cap,
        use_bear_sleeve=not args.no_bear_sleeve,
        continuous=args.continuous,
        timeframe=args.timeframe,
    )

    print("\n" + "=" * 76)
    print("           NAUTILUS TRADER NATIVE BACKTEST AUDIT REPORT             ")
    print("=" * 76)
    print(f"  Execution Venue:        BYBIT (Netting Margin Account)")
    print(f"  Timeframe:              {args.timeframe.upper()}")
    print(f"  Mode:                   {'Continuous 3-Year Compounding' if args.continuous else 'Prop Firm Sprint (+10.0% Target Lock-in)'}")
    print(f"  Starting Balance:       ${res['initial_capital']:,.2f}")
    print(f"  Ending Realized Equity: ${res['ending_equity']:,.2f}")
    print(f"  Peak Account Balance:   ${res['max_balance']:,.2f}")
    print(f"  Minimum Account Balance:${res['min_balance']:,.2f} (Floor was ${DEFAULT_STATIC_FLOOR:,.2f})")
    print(f"  Max Drawdown (Peak):    {res['max_dd_pct']:>+8.2%}")
    print(f"  Target Milestone Passed:{res['target_reached']} (Passed on: {res['target_passed_date']})")
    print(f"  Total Cumulative Return:{res['total_return']:>+8.2%}")
    print(f"  Total Orders Submitted: {res['total_orders']:,}")
    print(f"  Total Fills Executed:   {res['total_fills']:,}")
    print("=" * 76 + "\n")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
