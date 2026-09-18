#!/usr/bin/env python3
"""
NautilusTrader Native Backtest for the Residual Momentum & FIP Multi-Factor Strategy
====================================================================================
Executes hyperbot.strategies.residual_fip_dispersion.ResidualFipDispersionStrategy
directly inside NautilusTrader's native event-driven BacktestEngine.

Research-config match (config/residual_fip_multi_factor.yaml):
  capital $25,000, static_floor $23,500, cushion_multiplier 5.0, gear_cap 0.40,
  rebalance_tolerance 0.05, daily_loss_limit_bps 220, top_assets_count 4,
  max_asset_weight 0.25, residual_weight 0.30, base_score_weight 0.70.

Venue: BYBIT Netting Margin Account (taker 0.00055 fee model).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Currency, Money, Price, Quantity

from hyperbot.strategies.residual_fip_dispersion import (
    ResidualFipDispersionStrategy,
    ResidualFipStrategyConfig,
)
from hyperbot.backtest.equity_recorder import (
    DailyEquityRecorder,
    DailyEquityRecorderConfig,
)
from hyperbot.backtest.engine import (
    SYMBOLS,
    create_crypto_perpetual,
)
from vectorflow.core.paths import get_artifact_path, get_data_path
from vectorflow.strategies.daily_multi_factor import extract_resampled_series
from vectorflow.strategies.residual_fip_multi_factor import compute_propr_cppi_allocations

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ResidualFipNautilusBacktest")

PROPR_CAPITAL: float = 25000.0
PROPR_STATIC_FLOOR: float = 23500.0
PROPR_TARGET_EQUITY: float = 27500.0
PROPR_STATIC_BARRIER: float = 0.06
PROPR_DAILY_LOSS: float = 0.03
CUSHION_MULTIPLIER: float = 5.0
GEAR_CAP: float = 0.40
VENUE_STR: str = "BYBIT"
VOLUME_SCALE: float = 1_000_000.0


def load_propr_bars(
    raw_data: Dict[str, pd.DataFrame],
    venue_str: str = VENUE_STR,
) -> Dict[str, List[Bar]]:
    """Daily Nautilus bars in mega-units volume scale."""
    nautilus_bars: Dict[str, List[Bar]] = {}
    for sym, df in raw_data.items():
        inst_str = f"{sym}-PERP.{venue_str}"
        bar_type = BarType.from_str(f"{inst_str}-1-DAY-LAST-EXTERNAL")
        df_bars = df.resample("1D").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "funding": "mean",
        }).dropna()
        bars_list: List[Bar] = []
        for ts, row in df_bars.iterrows():
            o = float(row["open"])
            h = max(float(row["high"]), o)
            l = min(float(row["low"]), o)
            c = float(row["close"])
            h = max(h, c)
            l = min(l, c)
            v = max(float(row["volume"]), 0.0) / VOLUME_SCALE
            ts_ns = int(ts.timestamp() * 1e9)
            bars_list.append(Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{o:.4f}"),
                high=Price.from_str(f"{h:.4f}"),
                low=Price.from_str(f"{l:.4f}"),
                close=Price.from_str(f"{c:.4f}"),
                volume=Quantity.from_str(f"{v:.4f}"),
                ts_event=ts_ns,
                ts_init=ts_ns,
            ))
        nautilus_bars[inst_str] = bars_list
    return nautilus_bars


def load_raw_hourly(symbols: Tuple[str, ...] = SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Load the raw hourly futures frames with funding."""
    data: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        file_path = get_data_path(f"{sym}_1h_futures_with_funding.csv")
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing data file: {file_path}")
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        elif df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        data[sym] = df
    return data


def build_research_funding_lookup(
    data: Dict[str, pd.DataFrame],
    venue_str: str = VENUE_STR,
) -> Dict[str, Dict[Any, float]]:
    """Funding lookup from daily sums."""
    _, _, fundings = extract_resampled_series(data, "1D")
    lookup: Dict[str, Dict[Any, float]] = {}
    for sym in data.keys():
        inst_str = f"{sym}-PERP.{venue_str}"
        by_date: Dict[Any, float] = {}
        for ts, rate in fundings[sym].items():
            ts = pd.Timestamp(ts)
            if ts.tz is None:
                ts = ts.tz_localize("UTC")
            val = float(rate)
            by_date[ts] = val
            by_date[ts.normalize()] = val
            by_date[ts.date()] = val
        lookup[inst_str] = by_date
    return lookup


def run_residual_fip_nautilus_backtest(
    capital: float = PROPR_CAPITAL,
    gear_cap: float = GEAR_CAP,
    venue_str: str = VENUE_STR,
) -> Dict[str, Any]:
    """Execute ResidualFipDispersionStrategy through NautilusTrader BacktestEngine."""
    logger.info(
        f"Configuring Nautilus BacktestEngine for Residual FIP Strategy (m=5.0, cap={gear_cap:.2f}, "
        f"capital ${capital:,.2f}, venue {venue_str})..."
    )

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

    for sym in SYMBOLS:
        engine.add_instrument(create_crypto_perpetual(sym, venue_str=venue_str))

    logger.info("Loading raw hourly universe + building daily bars (10 assets)...")
    raw_data = load_raw_hourly(SYMBOLS)
    bars_dict = load_propr_bars(raw_data, venue_str=venue_str)

    # Trim to common UTC-date intersection
    date_sets = {
        inst: {pd.Timestamp(b.ts_init, unit="ns", tz="UTC").normalize() for b in bars}
        for inst, bars in bars_dict.items()
    }
    common_dates = set.intersection(*date_sets.values())
    for inst, bars in bars_dict.items():
        bars_dict[inst] = [
            b for b in bars
            if pd.Timestamp(b.ts_init, unit="ns", tz="UTC").normalize() in common_dates
        ]
    total_bars = sum(len(b) for b in bars_dict.values())
    logger.info(f"Adding {total_bars:,} daily bars across 10 instruments...")
    for _inst_str, bars in bars_dict.items():
        engine.add_data(bars)

    first_ts = min(b.ts_init for bars in bars_dict.values() for b in bars)
    last_ts = max(b.ts_init for bars in bars_dict.values() for b in bars)
    date_range = (
        pd.Timestamp(first_ts, unit="ns", tz="UTC").isoformat(),
        pd.Timestamp(last_ts, unit="ns", tz="UTC").isoformat(),
    )

    logger.info("Building research funding lookup...")
    funding_lookup = build_research_funding_lookup(raw_data, venue_str=venue_str)

    inst_ids = tuple(f"{sym}-PERP.{venue_str}" for sym in SYMBOLS)
    strategy_config = ResidualFipStrategyConfig(
        instrument_ids=inst_ids,
        venue=venue_str,
        initial_capital=capital,
        static_floor=PROPR_STATIC_FLOOR,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=gear_cap,
        rebalance_tolerance=0.05,
        daily_loss_limit_bps=220,
        top_assets_count=4,
        max_asset_weight=0.25,
        benchmark_symbol=f"BTCUSDT-PERP.{venue_str}",
        residual_weight=0.30,
        base_score_weight=0.70,
        use_correlation_governor=True,
        funding_lookup=funding_lookup,
    )
    strategy = ResidualFipDispersionStrategy(strategy_config)
    engine.add_strategy(strategy)

    # Sample true net-liquidation equity once per daily bar (see equity_recorder).
    equity_recorder = DailyEquityRecorder(
        DailyEquityRecorderConfig(
            venue=venue_str,
            base_currency="USDT",
            bar_types=tuple(
                f"{sym}-PERP.{venue_str}-1-DAY-LAST-EXTERNAL" for sym in SYMBOLS
            ),
        )
    )
    engine.add_actor(equity_recorder)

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

    n_orders = len(orders_report) if orders_report is not None else 0
    n_fills = len(fills_report) if fills_report is not None else 0

    # Prefer the recorder's true daily net-liquidation curve. The raw account_report
    # "total" column is CASH BALANCE sampled only when the account changes: it is
    # sparse, irregularly spaced and excludes unrealised P&L, so Sharpe/drawdown
    # computed from it are distorted. Fall back to it only if recording failed.
    recorded_equity = equity_recorder.series()
    if len(recorded_equity) >= 30:
        totals = recorded_equity
        equity_source = "daily_equity_recorder"
    elif account_report is not None and "total" in account_report:
        totals = account_report["total"].astype(float)
        totals = totals[~totals.index.duplicated(keep="last")].sort_index()
        equity_source = "account_report_cash_balance_FALLBACK"
    else:
        totals = pd.Series([capital], index=[pd.Timestamp.now(tz="UTC")])
        equity_source = "single_point_FALLBACK"

    gaps = totals.index.to_series().diff().dropna().dt.days
    sampling_quality = {
        "source": equity_source,
        "n_points": int(len(totals)),
        "max_gap_days": float(gaps.max()) if len(gaps) else 0.0,
        "is_evenly_daily": bool(len(gaps) == 0 or (gaps <= 1).all()),
        "recorder_bars_seen": int(equity_recorder.bars_seen),
        "recorder_missing_equity": int(equity_recorder.missing_equity_samples),
        "recorder_first_error": equity_recorder.first_error,
        "recorder_currencies_seen": equity_recorder.currencies_seen,
    }
    if not sampling_quality["is_evenly_daily"]:
        logger.warning(
            "Equity curve is NOT evenly daily sampled (%d points, max gap %.0fd); "
            "Sharpe and drawdown from this curve will be distorted.",
            sampling_quality["n_points"], sampling_quality["max_gap_days"],
        )

    # Ending equity is net liquidation (includes unrealised P&L), not cash balance.
    ending_equity = float(totals.iloc[-1])
    total_ret = (ending_equity - capital) / capital

    running_peak = totals.cummax()
    max_dd_pct = float(((totals - running_peak) / running_peak).min()) if len(totals) > 0 else 0.0
    daily_rets = totals.pct_change().dropna()
    worst_day = float(daily_rets.min()) if len(daily_rets) else 0.0
    floor_breaches = int((totals < PROPR_STATIC_FLOOR).sum())
    daily_breaches = int((daily_rets <= -PROPR_DAILY_LOSS).sum())
    target_hit = bool((totals >= PROPR_TARGET_EQUITY).any())

    # Signal-parity check: trailing 60 research days vs strategy hook
    closes_r, volumes_r, fundings_r = extract_resampled_series(raw_data, "1D")
    parity_n = min(60, len(closes_r))
    parity_equity = float(getattr(strategy, "last_rebalance_equity", ending_equity))
    parity_params = {
        "top_assets_count": 4,
        "max_asset_weight": 0.25,
        "benchmark_symbol": "BTCUSDT",
        "residual_weight": 0.30,
        "base_score_weight": 0.70,
        "use_correlation_governor": True,
        "use_orthogonal_bear_sleeve": True,
        "bear_sleeve_scale": 0.04,
    }
    direct_weights = compute_propr_cppi_allocations(
        closes=closes_r.iloc[-parity_n:],
        volumes=volumes_r.iloc[-parity_n:],
        fundings=fundings_r.iloc[-parity_n:],
        current_equity=parity_equity,
        static_floor=PROPR_STATIC_FLOOR,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=gear_cap,
        params=parity_params,
    )
    hook_weights = {k: float(v) for k, v in getattr(strategy, "last_target_weights", {}).items()}
    hook_raw = {k.split("-PERP")[0]: v for k, v in hook_weights.items()}

    # Determinism check on identical inputs
    buf_close = pd.DataFrame(getattr(strategy, "daily_closes", {}))
    buf_vol = pd.DataFrame(getattr(strategy, "daily_volumes", {}))
    buf_fund = pd.DataFrame(getattr(strategy, "daily_fundings", {}))
    rerun_weights: Dict[str, float] = {}
    if len(buf_close) >= parity_n and hook_weights:
        rerun_weights = compute_propr_cppi_allocations(
            closes=buf_close.iloc[-parity_n:],
            volumes=buf_vol.iloc[-parity_n:],
            fundings=buf_fund.iloc[-parity_n:],
            current_equity=parity_equity,
            static_floor=PROPR_STATIC_FLOOR,
            cushion_multiplier=CUSHION_MULTIPLIER,
            gear_cap=gear_cap,
            params={
                **parity_params,
                "benchmark_symbol": f"BTCUSDT-PERP.{venue_str}",
            },
        )
    keys = sorted(set(direct_weights) | set(hook_raw))
    abs_diffs = [abs(float(direct_weights.get(k, 0.0)) - float(hook_raw.get(k, 0.0))) for k in keys]
    max_abs_diff = float(max(abs_diffs)) if abs_diffs else float("nan")
    rerun_raw = {k.split("-PERP")[0]: float(v) for k, v in rerun_weights.items()} if rerun_weights else {}
    rerun_diffs = [
        abs(float(rerun_raw.get(k, 0.0)) - float(hook_raw.get(k, 0.0))) for k in keys
    ] if rerun_raw else []
    max_rerun_diff = float(max(rerun_diffs)) if rerun_diffs else float("nan")
    direct_gear = float(sum(abs(v) for v in direct_weights.values()))
    hook_gear = float(sum(abs(v) for v in hook_weights.values()))
    parity_pass = bool(
        hook_raw
        and (not rerun_diffs or max_rerun_diff < 1e-9)
        and (max_abs_diff < 5e-3 if abs_diffs else False)
    )

    engine.reset()
    engine.dispose()

    return {
        "config": {
            "strategy": "residual_fip_multi_factor",
            "capital": capital,
            "static_floor": PROPR_STATIC_FLOOR,
            "target_equity": PROPR_TARGET_EQUITY,
            "cushion_multiplier": CUSHION_MULTIPLIER,
            "gear_cap": gear_cap,
            "rebalance_tolerance": 0.05,
            "daily_loss_limit_bps": 220,
            "top_assets_count": 4,
            "max_asset_weight": 0.25,
            "residual_weight": 0.30,
            "base_score_weight": 0.70,
            "venue": venue_str,
        },
        "initial_capital": capital,
        "ending_equity": ending_equity,
        "total_return": total_ret,
        "max_balance": float(totals.max()),
        "min_balance": float(totals.min()),
        "max_dd_pct": max_dd_pct,
        "worst_day_close_to_close": worst_day,
        "floor_breach_count": floor_breaches,
        "daily_loss_breach_count": daily_breaches,
        "target_hit": target_hit,
        "total_orders": n_orders,
        "total_fills": n_fills,
        "fill_rate": (float(n_fills) / float(n_orders)) if n_orders else 0.0,
        "orders_report": orders_report,
        "fills_report": fills_report,
        "positions_report": positions_report,
        "account_report": account_report,
        "equity_series": totals,
        "sampling_quality": sampling_quality,
        "parity": {
            "pass": parity_pass,
            "n_days": parity_n,
            "parity_equity": parity_equity,
            "max_abs_diff_raw_vs_hook": max_abs_diff,
            "max_abs_diff_buffer_rerun_vs_hook": max_rerun_diff,
            "direct_gear": direct_gear,
            "hook_gear": hook_gear,
            "direct_weights": {k: float(v) for k, v in direct_weights.items()},
            "hook_weights": hook_weights,
            "rebalance_count": int(getattr(strategy, "rebalance_count", 0)),
            "last_rebalance_bars": int(getattr(strategy, "last_rebalance_bars", 0)),
            "buffer_lengths": {k: len(v) for k, v in getattr(strategy, "daily_closes", {}).items()},
        },
        "data_provenance": {
            "source": "Binance USDT-perp proxy hourly files (data/*_1h_futures_with_funding.csv)",
            "venue_label": venue_str,
            "date_range": list(date_range),
            "n_daily_bars_per_symbol": {k: len(v) for k, v in bars_dict.items()},
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run NautilusTrader native backtest for Residual FIP Multi-Factor Strategy.")
    parser.add_argument("--capital", type=float, default=PROPR_CAPITAL, help="Starting capital (default: $25,000)")
    parser.add_argument("--gear-cap", type=float, default=GEAR_CAP, help="Gross gear cap (default: 0.40)")
    parser.add_argument(
        "--output", type=str, default="artifacts/residual_fip_nautilus_backtest.json",
        help="JSON artifact path (default: artifacts/residual_fip_nautilus_backtest.json)",
    )
    args = parser.parse_args(argv)

    res = run_residual_fip_nautilus_backtest(capital=args.capital, gear_cap=args.gear_cap)

    print("\n" + "=" * 80)
    print(" RESIDUAL MOMENTUM & FIP STRATEGY -- NAUTILUS EVENT-DRIVEN BACKTEST AUDIT")
    print("=" * 80)
    print(f"  Execution Venue:        {res['config']['venue']} (Netting Margin Account, taker 0.00055)")
    print(f"  CPPI Rule:              m={res['config']['cushion_multiplier']:.1f} cap={res['config']['gear_cap']:.2f}")
    print(f"  Residual Weight:        {res['config']['residual_weight']:.2f} (Base Multi-Factor: {res['config']['base_score_weight']:.2f})")
    print(f"  Starting Balance:       ${res['initial_capital']:,.2f}")
    print(f"  Ending Realized Equity: ${res['ending_equity']:,.2f} (Target ${PROPR_TARGET_EQUITY:,.2f} -> "
          f"{'HIT' if res['target_hit'] else 'NOT HIT'})")
    print(f"  Total Return:           {res['total_return']:>+8.2%}")
    print(f"  Peak Balance:           ${res['max_balance']:,.2f}")
    print(f"  Lowest Balance:         ${res['min_balance']:,.2f} (Static Floor: ${PROPR_STATIC_FLOOR:,.0f} -> "
          f"{'PASS' if res['floor_breach_count'] == 0 else 'BREACH'})")
    print(f"  Max Drawdown (close):   {res['max_dd_pct']:>+8.2%}")
    print(f"  Worst Day (close-cl):   {res['worst_day_close_to_close']:>+8.2%} (Limit -3.0% -> "
          f"{'PASS' if res['worst_day_close_to_close'] > -PROPR_DAILY_LOSS else 'BREACH'})")
    print(f"  Floor Breach Count:     {res['floor_breach_count']}")
    print(f"  Daily-Loss Breach Ct:   {res['daily_loss_breach_count']}")
    print(f"  Total Orders:           {res['total_orders']:,}")
    print(f"  Total Fills:            {res['total_fills']:,}")
    print(f"  Fill Rate:              {res['fill_rate']:.3f}")
    print(f"  Signal Parity:          {'PASS' if res['parity']['pass'] else 'FAIL'} "
          f"(raw-vs-hook max|dw|={res['parity']['max_abs_diff_raw_vs_hook']:.2e}, "
          f"gear {res['parity']['hook_gear']:.4f})")
    sq = res["sampling_quality"]
    print(f"  Equity Sampling:        {sq['source']} | {sq['n_points']} points | "
          f"max gap {sq['max_gap_days']:.0f}d | evenly daily: {sq['is_evenly_daily']}")
    print("=" * 80 + "\n")

    artifact = {
        "config": res["config"],
        "initial_capital": res["initial_capital"],
        "ending_equity": res["ending_equity"],
        "total_return": res["total_return"],
        "max_balance": res["max_balance"],
        "min_balance": res["min_balance"],
        "max_dd_pct": res["max_dd_pct"],
        "worst_day_close_to_close": res["worst_day_close_to_close"],
        "floor_breach_count": res["floor_breach_count"],
        "daily_loss_breach_count": res["daily_loss_breach_count"],
        "target_hit": res["target_hit"],
        "total_orders": res["total_orders"],
        "total_fills": res["total_fills"],
        "fill_rate": res["fill_rate"],
        "parity": res["parity"],
        "data_provenance": res["data_provenance"],
        "sampling_quality": res["sampling_quality"],
    }
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=2, default=str)
    print(f"Artifact written to {out_path}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
