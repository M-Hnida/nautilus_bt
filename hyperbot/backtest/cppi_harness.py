"""
Shared NautilusTrader backtest harness for CPPI dispersion strategies.

One engine wiring for every `CppiDispersionStrategyBase` subclass: daily Nautilus bars
from the research hourly files, BYBIT netting margin venue, daily net-liquidation
equity sampling, and the research-parity check that re-computes the last rebalance
through the SAME VectorFlow allocation function the vectorized backtest uses.

Per-strategy runners (`propr_backtest.py`, `residual_fip_backtest.py`) only declare a
`CppiBacktestSpec` and forward to `run_cppi_nautilus_backtest`.

Data provenance: Binance USDT-perp proxy hourly files (`data/*_1h_futures_with_funding.csv`),
Bybit taker fee model 0.00055. There is no Hyperliquid venue adapter, so BYBIT is the
honest venue label.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Currency, Money, Price, Quantity

from hyperbot.backtest.engine import SYMBOLS, create_crypto_perpetual
from hyperbot.backtest.equity_recorder import DailyEquityRecorder, DailyEquityRecorderConfig
from vectorflow.core.cppi import DEFAULT_CUSHION_MULTIPLIER, DEFAULT_GEAR_CAP, DEFAULT_STATIC_FLOOR
from vectorflow.core.paths import get_data_path
from vectorflow.strategies.daily_multi_factor import extract_resampled_series
from vectorflow.utils.stats import max_drawdown

logger = logging.getLogger("CppiNautilusHarness")

# Research config shared by the Propr Classic 1-Step family (config/*.yaml)
PROPR_CAPITAL: float = 25000.0
PROPR_STATIC_FLOOR: float = DEFAULT_STATIC_FLOOR
PROPR_TARGET_EQUITY: float = 27500.0
PROPR_STATIC_BARRIER: float = 0.06
PROPR_DAILY_LOSS: float = 0.03
CUSHION_MULTIPLIER: float = DEFAULT_CUSHION_MULTIPLIER
GEAR_CAP: float = DEFAULT_GEAR_CAP
VENUE_STR: str = "BYBIT"
# Bar volumes are carried in MEGA native units: raw daily volumes (~2e11 for DOGE)
# overflow Nautilus Quantity (uint64 fixed-point), while capping destroys the
# cross-sectional volume-vol sleeve. Dividing by 1e6 is exactly signal-neutral because
# the pipeline consumes volumes only through pct_change().rolling().std() + z-score.
VOLUME_SCALE: float = 1_000_000.0
PARITY_DAYS: int = 60
DATA_SOURCE_LABEL: str = "Binance USDT-perp proxy hourly files (data/*_1h_futures_with_funding.csv)"


# ── Data loaders ─────────────────────────────────────────────────────────────

def load_raw_hourly(symbols: Tuple[str, ...] = SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Load the raw hourly futures frames (Binance USDT-perp proxy with funding)."""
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


def load_propr_bars(
    raw_data: Dict[str, pd.DataFrame],
    venue_str: str = VENUE_STR,
) -> Dict[str, List[Bar]]:
    """Daily Nautilus bars (volumes in mega-units, see VOLUME_SCALE)."""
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
            c = float(row["close"])
            hi = max(float(row["high"]), o, c)
            lo = min(float(row["low"]), o, c)
            v = max(float(row["volume"]), 0.0) / VOLUME_SCALE
            ts_ns = int(ts.timestamp() * 1e9)
            bars_list.append(Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{o:.4f}"),
                high=Price.from_str(f"{hi:.4f}"),
                low=Price.from_str(f"{lo:.4f}"),
                close=Price.from_str(f"{c:.4f}"),
                volume=Quantity.from_str(f"{v:.4f}"),
                ts_event=ts_ns,
                ts_init=ts_ns,
            ))
        nautilus_bars[inst_str] = bars_list
    return nautilus_bars


def build_research_funding_lookup(
    data: Dict[str, pd.DataFrame],
    venue_str: str = VENUE_STR,
) -> Dict[str, Dict[Any, float]]:
    """
    Funding lookup from the SAME daily frame the research used
    (`extract_resampled_series`, daily SUM convention), keyed in triple form
    (exact ts, normalized ts, python date) so the strategy finds the rate
    regardless of key convention.
    """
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


def trim_to_common_dates(bars_dict: Dict[str, List[Bar]]) -> Dict[str, List[Bar]]:
    """
    Backtest-only alignment: per-symbol resample/dropna leaves different start dates.
    Trim to the common UTC-date intersection so every instrument delivers the same
    dates in the same order (live, all feeds start together).
    """
    date_sets = {
        inst: {pd.Timestamp(b.ts_init, unit="ns", tz="UTC").normalize() for b in bars}
        for inst, bars in bars_dict.items()
    }
    common_dates = set.intersection(*date_sets.values())
    return {
        inst: [b for b in bars if pd.Timestamp(b.ts_init, unit="ns", tz="UTC").normalize() in common_dates]
        for inst, bars in bars_dict.items()
    }


# ── Spec ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CppiBacktestSpec:
    """Everything that differs between two CPPI dispersion Nautilus backtests."""

    name: str                                   # registered research strategy name
    strategy_cls: type
    config_cls: type
    allocation_fn: Callable[..., Dict[str, float]]   # VectorFlow compute_propr_cppi_allocations
    symbols: Optional[Tuple[str, ...]] = None   # Universe override (defaults to SYMBOLS)
    # Extra strategy-config kwargs (venue_str -> kwargs), on top of the shared CPPI fields.
    strategy_config_extra: Callable[[str], Dict[str, Any]] = lambda venue: {}
    # `params` handed to `allocation_fn` for the research-side parity call.
    parity_params: Dict[str, Any] = field(default_factory=dict)
    # Overrides for the buffer re-run (buffers are keyed by instrument id, not raw symbol).
    parity_rerun_overrides: Callable[[str], Dict[str, Any]] = lambda venue: {}
    # Extra keys surfaced in the result "config" summary.
    config_summary_extra: Dict[str, Any] = field(default_factory=dict)


# ── Runner ───────────────────────────────────────────────────────────────────

def run_cppi_nautilus_backtest(
    spec: CppiBacktestSpec,
    capital: Optional[float] = None,
    gear_cap: Optional[float] = None,
    cushion_multiplier: Optional[float] = None,
    venue_str: str = VENUE_STR,
    symbols: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    """Execute `spec.strategy_cls` through the NautilusTrader BacktestEngine."""
    active_symbols = symbols or spec.symbols or SYMBOLS
    extra_cfg = dict(spec.strategy_config_extra(venue_str))

    cfg_cushion = extra_cfg.pop("cushion_multiplier", getattr(spec.config_cls, "cushion_multiplier", CUSHION_MULTIPLIER))
    cfg_gear_cap = extra_cfg.pop("gear_cap", getattr(spec.config_cls, "gear_cap", GEAR_CAP))
    cfg_capital = extra_cfg.pop("initial_capital", PROPR_CAPITAL)
    cfg_static_floor = extra_cfg.pop("static_floor", getattr(spec.config_cls, "static_floor", PROPR_STATIC_FLOOR))
    cfg_rebalance_tol = extra_cfg.pop("rebalance_tolerance", getattr(spec.config_cls, "rebalance_tolerance", 0.02))
    cfg_warmup = extra_cfg.pop("warmup_bars", getattr(spec.config_cls, "warmup_bars", 5))

    actual_capital = float(capital if capital is not None else cfg_capital)
    actual_cushion_mult = float(cushion_multiplier if cushion_multiplier is not None else cfg_cushion)
    actual_gear_cap = float(gear_cap if gear_cap is not None else cfg_gear_cap)
    actual_static_floor = float(cfg_static_floor)
    actual_rebalance_tolerance = float(cfg_rebalance_tol)
    actual_warmup_bars = int(cfg_warmup)

    logger.info(
        f"Configuring Nautilus BacktestEngine for {spec.name} (m={actual_cushion_mult:.1f} "
        f"cap={actual_gear_cap:.2f}, capital ${actual_capital:,.2f}, venue {venue_str})..."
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
        starting_balances=[Money(actual_capital, usdt)],
    )
    for sym in active_symbols:
        engine.add_instrument(create_crypto_perpetual(sym, venue_str=venue_str))

    logger.info(f"Loading raw hourly universe + building daily bars ({len(active_symbols)} assets)...")
    raw_data = load_raw_hourly(active_symbols)
    bars_dict = trim_to_common_dates(load_propr_bars(raw_data, venue_str=venue_str))
    total_bars = sum(len(b) for b in bars_dict.values())
    logger.info(f"Adding {total_bars:,} daily bars across {len(bars_dict)} instruments...")
    for bars in bars_dict.values():
        engine.add_data(bars)

    first_ts = min(b.ts_init for bars in bars_dict.values() for b in bars)
    last_ts = max(b.ts_init for bars in bars_dict.values() for b in bars)
    date_range = (
        pd.Timestamp(first_ts, unit="ns", tz="UTC").isoformat(),
        pd.Timestamp(last_ts, unit="ns", tz="UTC").isoformat(),
    )

    funding_lookup = build_research_funding_lookup(raw_data, venue_str=venue_str)
    inst_ids = tuple(f"{sym}-PERP.{venue_str}" for sym in active_symbols)
    strategy_config = spec.config_cls(
        instrument_ids=inst_ids,
        venue=venue_str,
        initial_capital=actual_capital,
        static_floor=actual_static_floor,
        cushion_multiplier=actual_cushion_mult,
        gear_cap=actual_gear_cap,
        rebalance_tolerance=actual_rebalance_tolerance,
        warmup_bars=actual_warmup_bars,
        top_assets_count=int(extra_cfg.pop("top_assets_count", 4)),
        max_asset_weight=float(extra_cfg.pop("max_asset_weight", 0.25)),
        funding_lookup=funding_lookup,
        **extra_cfg,
    )

    # True net-liquidation equity sampled once per daily bar with perpetual funding settlement.
    # The raw account_report "total" column is CASH BALANCE sampled only when the account changes
    # (sparse, excludes unrealised P&L and funding payments), so it is used only as a fallback.
    equity_recorder = DailyEquityRecorder(
        DailyEquityRecorderConfig(
            venue=venue_str,
            base_currency="USDT",
            bar_types=tuple(f"{sym}-PERP.{venue_str}-1-DAY-LAST-EXTERNAL" for sym in active_symbols),
            funding_lookup=funding_lookup,
        )
    )
    engine.add_actor(equity_recorder)

    strategy = spec.strategy_cls(strategy_config)
    engine.add_strategy(strategy)

    logger.info("Running event-driven backtest simulation through NautilusTrader...")
    engine.run()

    orders_report = engine.trader.generate_orders_report()
    fills_report = engine.trader.generate_fills_report()
    positions_report = engine.trader.generate_positions_report()
    account_report = engine.trader.generate_account_report(venue)
    n_orders = len(orders_report) if orders_report is not None else 0
    n_fills = len(fills_report) if fills_report is not None else 0

    totals, sampling_quality = _select_equity_curve(equity_recorder, account_report, actual_capital)
    ending_equity = float(totals.iloc[-1])
    total_ret = (ending_equity - actual_capital) / actual_capital
    logger.info(f"Nautilus Backtest Finished! Final Equity: ${ending_equity:,.2f} (Total Return: {total_ret:+.2%})")

    # Signed (negative) peak-to-trough drawdown, same estimator as vectorflow.validation.
    max_dd_pct = -max_drawdown(totals) if len(totals) > 0 else 0.0
    daily_rets = totals.pct_change().dropna()
    worst_day = float(daily_rets.min()) if len(daily_rets) else 0.0

    parity = _research_parity(spec, strategy, raw_data, actual_gear_cap, venue_str, ending_equity)

    engine.reset()
    engine.dispose()

    target_profit = float(spec.config_summary_extra.get("target_profit", 0.10))
    actual_target_equity = actual_capital * (1.0 + target_profit)
    prop_daily_loss_limit = float(spec.config_summary_extra.get("daily_loss_limit", PROPR_DAILY_LOSS))
    daily_loss_limit_frac = prop_daily_loss_limit

    return {
        "config": {
            "strategy": spec.name,
            "capital": actual_capital,
            "static_floor": actual_static_floor,
            "target_equity": actual_target_equity,
            "cushion_multiplier": float(strategy_config.cushion_multiplier),
            "gear_cap": float(strategy_config.gear_cap),
            "rebalance_tolerance": float(strategy_config.rebalance_tolerance),
            "warmup_bars": int(strategy_config.warmup_bars),
            "daily_loss_limit_bps": int(strategy_config.daily_loss_limit_bps),
            "top_assets_count": int(strategy_config.top_assets_count),
            "max_asset_weight": float(strategy_config.max_asset_weight),
            "venue": venue_str,
            **spec.config_summary_extra,
        },

        "initial_capital": actual_capital,
        "ending_equity": ending_equity,
        "total_return": total_ret,
        "total_funding_pnl": float(equity_recorder.cumulative_funding),
        "max_balance": float(totals.max()),
        "min_balance": float(totals.min()),
        "max_dd_pct": max_dd_pct,
        "worst_day_close_to_close": worst_day,
        "floor_breach_count": int((totals < actual_static_floor).sum()),
        "daily_loss_breach_count": int((daily_rets <= -daily_loss_limit_frac).sum()),
        "target_hit": bool((totals >= actual_target_equity).any()),
        "total_orders": n_orders,
        "total_fills": n_fills,
        "fill_rate": (float(n_fills) / float(n_orders)) if n_orders else 0.0,
        "orders_report": orders_report,
        "fills_report": fills_report,
        "positions_report": positions_report,
        "account_report": account_report,
        "equity_series": totals,
        "sampling_quality": sampling_quality,
        "parity": parity,
        "data_provenance": {
            "source": DATA_SOURCE_LABEL,
            "venue_label": venue_str,
            "date_range": list(date_range),
            "n_daily_bars_per_symbol": {k: len(v) for k, v in bars_dict.items()},
        },
    }


def _select_equity_curve(
    equity_recorder: DailyEquityRecorder,
    account_report: Optional[pd.DataFrame],
    capital: float,
) -> Tuple[pd.Series, Dict[str, Any]]:
    recorded_equity = equity_recorder.series()
    if len(recorded_equity) >= 30:
        totals, source = recorded_equity, "daily_equity_recorder"
    elif account_report is not None and "total" in account_report:
        totals = account_report["total"].astype(float)
        totals = totals[~totals.index.duplicated(keep="last")].sort_index()
        source = "account_report_cash_balance_FALLBACK"
    else:
        totals = pd.Series([capital], index=[pd.Timestamp.now(tz="UTC")])
        source = "single_point_FALLBACK"

    gaps = totals.index.to_series().diff().dropna().dt.days
    quality = {
        "source": source,
        "n_points": int(len(totals)),
        "max_gap_days": float(gaps.max()) if len(gaps) else 0.0,
        "is_evenly_daily": bool(len(gaps) == 0 or (gaps <= 1).all()),
        "recorder_bars_seen": int(equity_recorder.bars_seen),
        "recorder_missing_equity": int(equity_recorder.missing_equity_samples),
        "recorder_first_error": equity_recorder.first_error,
        "recorder_currencies_seen": equity_recorder.currencies_seen,
    }
    if not quality["is_evenly_daily"]:
        logger.warning(
            "Equity curve is NOT evenly daily sampled (%d points, max gap %.0fd); "
            "Sharpe and drawdown from this curve will be distorted.",
            quality["n_points"], quality["max_gap_days"],
        )
    return totals, quality


def _research_parity(
    spec: CppiBacktestSpec,
    strategy: Any,
    raw_data: Dict[str, pd.DataFrame],
    gear_cap: float,
    venue_str: str,
    ending_equity: float,
) -> Dict[str, Any]:
    """
    Signal-parity check: the research allocation function on the trailing research
    panel vs the weights the Nautilus strategy actually produced at its last rebalance,
    plus a determinism re-run on the strategy's own buffers.
    """
    closes_r, volumes_r, fundings_r = extract_resampled_series(raw_data, "1D")
    parity_n = min(PARITY_DAYS, len(closes_r))
    parity_equity = float(getattr(strategy, "last_rebalance_equity", ending_equity))
    cushion_mult = getattr(strategy.cfg, "cushion_multiplier", CUSHION_MULTIPLIER)
    actual_gear_cap = getattr(strategy.cfg, "gear_cap", gear_cap)
    common = dict(
        current_equity=parity_equity,
        static_floor=PROPR_STATIC_FLOOR,
        cushion_multiplier=cushion_mult,
        gear_cap=actual_gear_cap,
    )
    direct_weights = spec.allocation_fn(
        closes=closes_r.iloc[-parity_n:],
        volumes=volumes_r.iloc[-parity_n:],
        fundings=fundings_r.iloc[-parity_n:],
        params=dict(spec.parity_params),
        **common,
    )
    hook_weights = {k: float(v) for k, v in getattr(strategy, "last_target_weights", {}).items()}
    # Strategy buffers are keyed by instrument id ("BTCUSDT-PERP.BYBIT"); research
    # panels by raw symbol ("BTCUSDT"). Map for apples-to-apples.
    hook_raw = {k.split("-PERP")[0]: v for k, v in hook_weights.items()}

    buf_close = pd.DataFrame(getattr(strategy, "daily_closes", {}))
    buf_vol = pd.DataFrame(getattr(strategy, "daily_volumes", {}))
    buf_fund = pd.DataFrame(getattr(strategy, "daily_fundings", {}))
    rerun_weights: Dict[str, float] = {}
    if len(buf_close) >= parity_n and hook_weights:
        rerun_weights = spec.allocation_fn(
            closes=buf_close.iloc[-parity_n:],
            volumes=buf_vol.iloc[-parity_n:],
            fundings=buf_fund.iloc[-parity_n:],
            params={**spec.parity_params, **spec.parity_rerun_overrides(venue_str)},
            **common,
        )
    keys = sorted(set(direct_weights) | set(hook_raw))
    abs_diffs = [abs(float(direct_weights.get(k, 0.0)) - float(hook_raw.get(k, 0.0))) for k in keys]
    max_abs_diff = float(max(abs_diffs)) if abs_diffs else float("nan")
    rerun_raw = {k.split("-PERP")[0]: float(v) for k, v in rerun_weights.items()}
    rerun_diffs = (
        [abs(float(rerun_raw.get(k, 0.0)) - float(hook_raw.get(k, 0.0))) for k in keys] if rerun_raw else []
    )
    max_rerun_diff = float(max(rerun_diffs)) if rerun_diffs else float("nan")
    return {
        "pass": bool(
            hook_raw
            and (not rerun_diffs or max_rerun_diff < 1e-9)
            and (max_abs_diff < 5e-3 if abs_diffs else False)
        ),
        "n_days": parity_n,
        "parity_equity": parity_equity,
        "max_abs_diff_raw_vs_hook": max_abs_diff,
        "max_abs_diff_buffer_rerun_vs_hook": max_rerun_diff,
        "direct_gear": float(sum(abs(v) for v in direct_weights.values())),
        "hook_gear": float(sum(abs(v) for v in hook_weights.values())),
        "direct_weights": {k: float(v) for k, v in direct_weights.items()},
        "hook_weights": hook_weights,
        "rebalance_count": int(getattr(strategy, "rebalance_count", 0)),
        "last_rebalance_bars": int(getattr(strategy, "last_rebalance_bars", 0)),
        "buffer_lengths": {k: len(v) for k, v in getattr(strategy, "daily_closes", {}).items()},
    }


# ── Reporting ────────────────────────────────────────────────────────────────

def print_audit_summary(res: Dict[str, Any], title: str, extra_lines: Tuple[str, ...] = ()) -> None:
    """Console audit block shared by every CPPI Nautilus runner."""
    width = 80
    print("\n" + "=" * width)
    print(f" {title}")
    print("=" * width)
    print(f"  Execution Venue:        {res['config']['venue']} (Netting Margin Account, taker 0.00055)")
    print("  Price Data:             Binance USDT-perp proxy (NOT the live venue book)")
    print(f"  CPPI Rule:              m={res['config']['cushion_multiplier']:.1f} cap={res['config']['gear_cap']:.2f}")
    for line in extra_lines:
        print(f"  {line}")
    target_equity = float(res['config'].get('target_equity', PROPR_TARGET_EQUITY))
    static_floor = float(res['config'].get('static_floor', PROPR_STATIC_FLOOR))
    daily_loss_limit = float(res['config'].get('daily_loss_limit_bps', 300)) / 10000.0

    print(f"  Starting Balance:       ${res['initial_capital']:,.2f}")
    print(f"  Ending Net-Liq Equity:  ${res['ending_equity']:,.2f} (target ${target_equity:,.2f} -> "
          f"{'HIT' if res['target_hit'] else 'NOT HIT'})")
    print(f"  Total Return:           {res['total_return']:>+8.2%}")
    print(f"  Total Funding Drag:     ${res.get('total_funding_pnl', 0.0):>+8.2f}")
    print(f"  Peak Balance:           ${res['max_balance']:,.2f}")
    print(f"  Lowest Balance:         ${res['min_balance']:,.2f} (static floor ${static_floor:,.0f} -> "
          f"{'PASS' if res['floor_breach_count'] == 0 else 'BREACH'})")
    print(f"  Max Drawdown (close):   {res['max_dd_pct']:>+8.2%} (peak-to-trough, reporting only)")
    print(f"  Worst Day (close-cl):   {res['worst_day_close_to_close']:>+8.2%} (limit -{daily_loss_limit*100:.1f}% -> "
          f"{'PASS' if res['worst_day_close_to_close'] > -daily_loss_limit else 'BREACH'})")
    print("  NOTE: close-to-close proxy only; the intraday 3% touch is covered by the")
    print("        vectorized hourly path (python -m vectorflow.cli backtest propr_classic_1step --propr).")
    print(f"  Floor Breach Count:     {res['floor_breach_count']}")
    print(f"  Daily-Loss Breach Ct:   {res['daily_loss_breach_count']}")
    print(f"  Total Orders:           {res['total_orders']:,}")
    print(f"  Total Fills:            {res['total_fills']:,}")
    print(f"  Fill Rate:              {res['fill_rate']:.3f}")
    p = res["parity"]
    print(f"  Signal Parity:          {'PASS' if p['pass'] else 'FAIL'} "
          f"(raw-vs-hook max|dw|={p['max_abs_diff_raw_vs_hook']:.2e}, "
          f"rerun-vs-hook={p['max_abs_diff_buffer_rerun_vs_hook']:.2e}, gear {p['hook_gear']:.4f})")
    sq = res["sampling_quality"]
    print(f"  Equity Sampling:        {sq['source']} | {sq['n_points']} points | "
          f"max gap {sq['max_gap_days']:.0f}d | evenly daily: {sq['is_evenly_daily']}")
    print("=" * width + "\n")


def write_backtest_artifact(
    res: Dict[str, Any],
    output: str,
    include_fills: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist the JSON audit artifact (reports/DataFrames excluded unless requested)."""
    artifact = {
        key: res[key]
        for key in (
            "config", "initial_capital", "ending_equity", "total_return", "total_funding_pnl", "max_balance",
            "min_balance", "max_dd_pct", "worst_day_close_to_close", "floor_breach_count",
            "daily_loss_breach_count", "target_hit", "total_orders", "total_fills", "fill_rate",
            "parity", "data_provenance", "sampling_quality",
        )
    }
    if "equity_series" in res and res["equity_series"] is not None:
        eq_s = res["equity_series"]
        artifact["equity_curve"] = {str(k): float(v) for k, v in (eq_s.items() if hasattr(eq_s, "items") else eq_s.to_dict().items())}
    if include_fills:
        artifact["fills"] = res["fills_report"].to_dict(orient="records") if res["fills_report"] is not None else []
        artifact["orders"] = res["orders_report"].to_dict(orient="records") if res["orders_report"] is not None else []
    if extra:
        artifact.update(extra)

    out_path = Path(output)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=2, default=str)
    print(f"Artifact written to {out_path}")
    return out_path


__all__ = [
    "PROPR_CAPITAL", "PROPR_STATIC_FLOOR", "PROPR_TARGET_EQUITY", "PROPR_STATIC_BARRIER",
    "PROPR_DAILY_LOSS", "CUSHION_MULTIPLIER", "GEAR_CAP", "VENUE_STR", "VOLUME_SCALE",
    "CppiBacktestSpec", "load_raw_hourly", "load_propr_bars", "build_research_funding_lookup",
    "trim_to_common_dates", "run_cppi_nautilus_backtest", "print_audit_summary",
    "write_backtest_artifact",
]
