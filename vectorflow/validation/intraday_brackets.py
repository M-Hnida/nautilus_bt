#!/usr/bin/env python3
"""
Intraday Bracket Execution Simulator
====================================
Rebuilds the prop-firm equity path on hourly bars with *real* bracket orders
attached to every position:

* a fixed stop-loss anchored to the entry price, and
* a trailing take-profit anchored to the most favorable price since entry.

The daily-bar backtest (`vbt.Portfolio.from_orders`) can only mark equity once
per day and models no brackets at all, so it cannot answer the question this
module exists for: **does a high-frequency stop-loss mathematically cap the
drawdown below -5.0%?**

Execution model (deliberately conservative)
-------------------------------------------
1. Signals are computed from day D-1's close and the book is rebalanced at the
   **open of the 00:00 UTC bar of day D** (causal t+1 lag).
2. Brackets are refreshed at every daily rebalance: the stop re-anchors to that
   day's open and the trailing extreme resets. Positions are sized as a
   fraction of the equity available at the open.
3. Within a bar only OHLC is known, so triggers are tested against the extreme
   of the *current* bar while the trailing anchor is the extreme observed
   through the *end of the previous bar* (no intra-bar lookahead). The
   stop-loss is tested before the trailing take-profit, i.e. the ordering that
   hurts us most.
4. Fills are gap-aware: if the bar opens beyond the trigger level the position
   exits at the open, not at the trigger price. This is what actually happens in
   a flash crash and it is the reason a stop-loss cannot *guarantee* a bound.
5. Liquidity-vacuum bars -- bars whose high/low range exceeds
   `cascade_range_threshold` -- are filled at the worst of the trigger level,
   the bar open and the bar close. On the 2025-10-10 21:00 UTC cascade the
   hourly ranges reached 200%+ and the intra-bar lows were single printed
   trades with no book behind them; assuming a stop fills at its own level
   there is fiction. The close is the first price at which liquidity
   demonstrably returned.
6. Once a bracket fires the asset stays flat until the next daily rebalance.
7. Fees and slippage are charged on the traded notional at every rebalance and
   at every bracket exit.

Scale linearity
---------------
Bracket trigger prices depend only on prices, never on position size, and every
cash flow is proportional to `equity * gross_exposure_scale`. Therefore the
fractional equity path at scale g is exactly

    equity_g(D, t) = E_D(g) * (1 + g * u[D, t])

where `u[D, t]` is the fractional equity change from the open of day D to hour
t measured once at g = 1. The simulator therefore runs **once** and every other
exposure scale is a cheap linear rebuild -- which is what makes the survival
calibration in `scripts/run_survival_calibration.py` exact rather than fitted.

Each day's baseline `E_D` is the post-rebalance equity at the 00:00 OPEN, not
the previous 23:00 close. A close baseline would introduce a g^2 (overnight x
intraday) cross term and break the exact linearity above. The approximation is
measured, not assumed: on this universe `mean |open[D]/close[D-1] - 1| = 0.55 bp`
and the total drift the open baseline does not capture is 0.82% over 1094 days.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from vectorflow.strategies.daily_multi_factor import (
    DEFAULT_SLIGHT_SLIPPAGE,
    apply_tolerance_band,
    compute_composite_scores,
    compute_target_allocations,
    extract_resampled_series,
)
from vectorflow.strategies.prop_firm_multi_factor import (
    DEFAULT_PROP_ALLOCATION_METHOD,
    DEFAULT_PROP_ASSET_TREND_WINDOW,
    DEFAULT_PROP_DISPERSION_MULTIPLIER,
    DEFAULT_PROP_DISPERSION_WINDOW,
    DEFAULT_PROP_MAX_ASSET_WEIGHT,
    DEFAULT_PROP_MIN_CONFIDENCE,
    DEFAULT_PROP_REBALANCE_TOLERANCE,
    DEFAULT_PROP_TARGET_VOL,
    DEFAULT_PROP_TOP_ASSETS_COUNT,
    DEFAULT_PROP_USE_ASSET_TREND_GATE,
    DEFAULT_PROP_USE_DISPERSION_SCALING,
    DEFAULT_PROP_VOL_WINDOW,
)
from vectorflow.validation.quant_validator import (
    estimate_optimal_block_length,
    stationary_block_resample,
)

# =====================================================================
# Bracket & Execution Defaults
# =====================================================================
DEFAULT_STOP_LOSS_PCT: float = 0.04             # 4.0% adverse move from entry
DEFAULT_TRAILING_TAKE_PROFIT_PCT: float = 0.02  # 2.0% retracement from the running peak
DEFAULT_GROSS_EXPOSURE_SCALE: float = 0.115
DEFAULT_INITIAL_CAPITAL: float = 50000.0
DEFAULT_EXECUTION_LAG_DAYS: int = 1
DEFAULT_TAKER_FEE: float = 0.00055               # Bybit V5 perpetual taker fee
DEFAULT_SLIPPAGE: float = DEFAULT_SLIGHT_SLIPPAGE
# A bar whose high/low range exceeds this is treated as a liquidity vacuum:
# bracket orders fill at the worst of the trigger, the open and the close.
DEFAULT_CASCADE_RANGE_THRESHOLD: float = 0.10

BARS_PER_DAY: int = 24
ANNUAL_DAYS: int = 365
HOURLY_FREQ: str = "1h"
OHLC_FIELDS: Tuple[str, ...] = ("open", "high", "low", "close")


# =====================================================================
# Data preparation
# =====================================================================
def build_hourly_ohlc(
    data: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], List[str], pd.DatetimeIndex]:
    """
    Align every symbol's hourly OHLC onto one complete, gap-free UTC index.

    Missing hours become flat bars (open = high = low = close = previous close)
    so that every calendar day carries exactly `BARS_PER_DAY` bars. A flat bar
    can never trigger a bracket, so it is the neutral choice.
    """
    symbols = list(data.keys())
    if not symbols:
        raise ValueError("build_hourly_ohlc requires at least one symbol.")

    raw: Dict[str, pd.DataFrame] = {}
    for field_name in OHLC_FIELDS:
        frame = pd.DataFrame({symbol: data[symbol][field_name] for symbol in symbols}).sort_index()
        if not isinstance(frame.index, pd.DatetimeIndex):
            frame.index = pd.to_datetime(frame.index, utc=True)
        elif frame.index.tz is None:
            frame.index = frame.index.tz_localize("UTC")
        raw[field_name] = frame

    observed_index = raw["close"].index
    complete_hour_index = pd.date_range(observed_index[0], observed_index[-1], freq=HOURLY_FREQ, tz="UTC")
    close_reference = raw["close"].ffill().reindex(complete_hour_index)

    ohlc: Dict[str, pd.DataFrame] = {}
    for field_name in OHLC_FIELDS:
        frame = raw[field_name].reindex(complete_hour_index)
        ohlc[field_name] = frame.fillna(close_reference)

    valid_mask = np.ones(len(complete_hour_index), dtype=bool)
    for field_name in OHLC_FIELDS:
        valid_mask &= ohlc[field_name].notna().all(axis=1).to_numpy()
    hour_index = complete_hour_index[valid_mask]

    # Trim to whole UTC days so the (n_days, BARS_PER_DAY) matrix is rectangular.
    day_keys = hour_index.normalize()
    bar_counts = pd.Series(1, index=hour_index).groupby(day_keys).size()
    full_days = bar_counts[bar_counts == BARS_PER_DAY].index
    hour_index = hour_index[day_keys.isin(full_days)]
    ohlc = {field_name: frame.reindex(hour_index) for field_name, frame in ohlc.items()}

    # Enforce OHLC consistency (some venues publish bars where high < close).
    ohlc["high"] = pd.DataFrame(
        np.maximum.reduce([ohlc["high"].to_numpy(), ohlc["open"].to_numpy(), ohlc["close"].to_numpy()]),
        index=hour_index,
        columns=symbols,
    )
    ohlc["low"] = pd.DataFrame(
        np.minimum.reduce([ohlc["low"].to_numpy(), ohlc["open"].to_numpy(), ohlc["close"].to_numpy()]),
        index=hour_index,
        columns=symbols,
    )
    return ohlc, symbols, hour_index


def build_signal_weights(
    data: Dict[str, pd.DataFrame],
    params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Reproduce the production daily allocation pipeline at **unit gross scale**.

    The returned frame holds raw target weights (summing to ~1.0 when the regime
    gate is open). Multiplying by `gross_exposure_scale` happens inside the
    simulator so the survival calibration can sweep that single number.
    """
    if params is None:
        params = {}

    closes, volumes, fundings = extract_resampled_series(data, timeframe="1D")

    composite_scores = compute_composite_scores(
        closes=closes,
        volumes=volumes,
        fundings=fundings,
        lookback_fast=params.get("lookback_fast", 3),
        lookback_slow=params.get("lookback_slow", 14),
        trend_window=params.get("trend_window", 30),
        funding_window=params.get("funding_window", 3),
        volume_vol_window=params.get("volume_vol_window", 14),
        use_dynamic_ic=params.get("use_dynamic_ic", True),
        ic_lookback_days=params.get("ic_lookback_days", 30),
    )

    raw_allocations = compute_target_allocations(
        closes=closes,
        composite_scores=composite_scores,
        top_assets_count=int(params.get("top_assets_count", DEFAULT_PROP_TOP_ASSETS_COUNT)),
        volatility_window=int(params.get(
            "volatility_window", params.get("vol_window", DEFAULT_PROP_VOL_WINDOW))),
        btc_regime_window=int(params.get("btc_regime_window", 50)),
        bars_per_day=1,
        use_confidence_gate=bool(params.get("use_confidence_gate", True)),
        min_confidence=float(params.get("min_confidence", DEFAULT_PROP_MIN_CONFIDENCE)),
        use_entropy_filter=bool(params.get("use_entropy_filter", False)),
        allocation_method=str(params.get("allocation_method", DEFAULT_PROP_ALLOCATION_METHOD)),
        use_asset_trend_gate=bool(params.get("use_asset_trend_gate", DEFAULT_PROP_USE_ASSET_TREND_GATE)),
        asset_trend_window=int(params.get("asset_trend_window", DEFAULT_PROP_ASSET_TREND_WINDOW)),
        use_dispersion_scaling=bool(params.get("use_dispersion_scaling", DEFAULT_PROP_USE_DISPERSION_SCALING)),
        dispersion_window=int(params.get("dispersion_window", DEFAULT_PROP_DISPERSION_WINDOW)),
        dispersion_multiplier=float(params.get("dispersion_multiplier", DEFAULT_PROP_DISPERSION_MULTIPLIER)),
        # Every fallback above is the SAME constant create_portfolio uses, so this
        # simulator cannot silently diverge from production when the config omits a
        # key. That matters most for target_vol / max_asset_weight: the target-vol
        # scaler rescales gross |w| by roughly 2x, so a divergent fallback here
        # would mis-price the whole survival calibration while every test still
        # passed.
        target_vol=float(params.get("target_vol", DEFAULT_PROP_TARGET_VOL)),
        max_asset_weight=float(params.get("max_asset_weight", DEFAULT_PROP_MAX_ASSET_WEIGHT)),
    )

    tolerance = float(params.get("rebalance_tolerance", DEFAULT_PROP_REBALANCE_TOLERANCE))
    return apply_tolerance_band(raw_allocations, tolerance_band=tolerance)


# =====================================================================
# Core simulator
# =====================================================================
@dataclass
class BracketSimulation:
    """Result of one bracket simulation run at unit gross exposure."""

    day_index: pd.DatetimeIndex
    hour_index: pd.DatetimeIndex
    symbols: List[str]
    unit_intraday_paths: np.ndarray  # (n_days, BARS_PER_DAY) fractional move from day open at g = 1
    day_open_equities: np.ndarray    # (n_days,) absolute unit-scale equity after each daily rebalance
    stop_loss_pct: Optional[float]
    trailing_take_profit_pct: Optional[float]
    fee_rate: float
    slippage: float
    execution_lag_days: int
    cascade_range_threshold: Optional[float] = DEFAULT_CASCADE_RANGE_THRESHOLD
    stop_out_count: int = 0
    trailing_exit_count: int = 0
    cascade_fill_count: int = 0
    flat_day_count: int = 0
    gross_turnover: float = 0.0

    @property
    def n_days(self) -> int:
        return int(self.unit_intraday_paths.shape[0])

    @property
    def unit_daily_paths(self) -> np.ndarray:
        """Fractional daily return of each day measured at gross exposure 1.0."""
        return self.unit_intraday_paths[:, -1]


def simulate_bracket_execution(
    ohlc: Dict[str, pd.DataFrame],
    symbols: List[str],
    hour_index: pd.DatetimeIndex,
    signal_weights: pd.DataFrame,
    stop_loss_pct: Optional[float] = DEFAULT_STOP_LOSS_PCT,
    trailing_take_profit_pct: Optional[float] = DEFAULT_TRAILING_TAKE_PROFIT_PCT,
    fee_rate: float = DEFAULT_TAKER_FEE,
    slippage: float = DEFAULT_SLIPPAGE,
    execution_lag_days: int = DEFAULT_EXECUTION_LAG_DAYS,
    cascade_range_threshold: Optional[float] = DEFAULT_CASCADE_RANGE_THRESHOLD,
) -> BracketSimulation:
    """
    Walk the hourly bars once at unit gross exposure and record the fractional
    intraday equity path of every day (see the module docstring for the
    linearity argument that makes a single pass sufficient).

    Pass `stop_loss_pct=None` and/or `trailing_take_profit_pct=None` to disable
    the corresponding leg; disabling both reproduces the unbracketed daily
    rebalance and is the correct baseline for measuring what brackets cost.
    Pass `cascade_range_threshold=None` to assume stops always fill at their own
    level (the optimistic convention this module deliberately does not use).
    """
    n_symbols = len(symbols)
    opens = ohlc["open"][symbols].to_numpy(dtype=np.float64)
    highs = ohlc["high"][symbols].to_numpy(dtype=np.float64)
    lows = ohlc["low"][symbols].to_numpy(dtype=np.float64)
    closes = ohlc["close"][symbols].to_numpy(dtype=np.float64)

    n_bars = len(hour_index)
    if n_bars % BARS_PER_DAY != 0:
        raise ValueError(f"Hourly index must contain whole UTC days, got {n_bars} bars.")
    n_days = n_bars // BARS_PER_DAY
    day_index = hour_index.normalize()[::BARS_PER_DAY]

    executed_weights = (
        signal_weights.reindex(columns=symbols)
        .fillna(0.0)
        .reindex(day_index)
        .fillna(0.0)
        .shift(execution_lag_days)
        .fillna(0.0)
    )
    weight_matrix = executed_weights.to_numpy(dtype=np.float64)

    cost_rate = float(fee_rate) + float(slippage)
    unit_paths = np.zeros((n_days, BARS_PER_DAY), dtype=np.float64)
    day_open_equity_log = np.zeros(n_days, dtype=np.float64)

    units = np.zeros(n_symbols, dtype=np.float64)
    cash = 1.0  # unit equity at g = 1
    extreme = np.zeros(n_symbols, dtype=np.float64)
    stop_price = np.zeros(n_symbols, dtype=np.float64)
    direction = np.zeros(n_symbols, dtype=np.float64)
    active = np.zeros(n_symbols, dtype=bool)

    stop_out_count = 0
    trailing_exit_count = 0
    cascade_fill_count = 0
    flat_day_count = 0
    gross_turnover = 0.0

    for day in range(n_days):
        base = day * BARS_PER_DAY
        first_open = opens[base]

        # ---- daily rebalance at the open of the 00:00 bar ------------------
        tradable = np.isfinite(first_open) & (first_open > 0.0)
        open_price = np.where(tradable, first_open, 1.0)

        held_value = np.where(tradable, units * open_price, 0.0)
        equity_open = cash + float(held_value.sum())

        targets = np.where(tradable, weight_matrix[day], 0.0)
        desired_units = equity_open * targets / open_price
        delta_units = desired_units - units
        traded_notional = np.abs(delta_units * open_price)

        cash -= float((delta_units * open_price).sum())
        cash -= float(traded_notional.sum()) * cost_rate
        gross_turnover += float(traded_notional.sum()) / max(equity_open, 1e-12)

        units = desired_units
        direction = np.sign(units)
        active = units != 0.0
        entry_price = np.where(active, open_price, 0.0)
        extreme = entry_price.copy()
        if stop_loss_pct is None:
            stop_price = np.where(direction > 0.0, -np.inf, np.inf)
        else:
            stop_price = entry_price * (1.0 - direction * float(stop_loss_pct))

        if not bool(active.any()):
            flat_day_count += 1

        day_open_equity = cash + float((units * open_price).sum())
        day_open_equity_log[day] = day_open_equity

        # ---- walk the 24 hourly bars --------------------------------------
        for offset in range(BARS_PER_DAY):
            bar = base + offset
            bar_open = np.nan_to_num(opens[bar])
            bar_high = np.nan_to_num(highs[bar])
            bar_low = np.nan_to_num(lows[bar])
            bar_close = np.nan_to_num(closes[bar])

            long_mask = active & (direction > 0.0)
            short_mask = active & (direction < 0.0)

            # Trailing level anchored to the extreme through the PREVIOUS bar.
            if trailing_take_profit_pct is None:
                trail_level = np.where(direction > 0.0, -np.inf, np.inf)
            else:
                trail_level = extreme * (1.0 - direction * float(trailing_take_profit_pct))

            stop_long = long_mask & (bar_low <= stop_price)
            stop_short = short_mask & (bar_high >= stop_price)
            trail_long = long_mask & ~stop_long & (bar_low <= trail_level)
            trail_short = short_mask & ~stop_short & (bar_high >= trail_level)

            exit_mask = stop_long | stop_short | trail_long | trail_short
            if bool(exit_mask.any()):
                level = np.where(stop_long | stop_short, stop_price, trail_level)
                # Gap-aware: never fill better than the bar's open.
                long_fill = np.minimum(bar_open, level)
                short_fill = np.maximum(bar_open, level)
                if cascade_range_threshold is not None:
                    # Liquidity vacuum: the trigger level is fiction, so fall
                    # back to the bar close (the first price that actually traded
                    # with a book behind it) when it is worse.
                    bar_range = bar_high / np.maximum(bar_low, 1e-12) - 1.0
                    vacuum = bar_range > float(cascade_range_threshold)
                    long_fill = np.where(vacuum, np.minimum(long_fill, bar_close), long_fill)
                    short_fill = np.where(vacuum, np.maximum(short_fill, bar_close), short_fill)
                    cascade_fill_count += int(np.count_nonzero(exit_mask & vacuum))
                fill_price = np.where(direction > 0.0, long_fill, short_fill)

                exit_notional = units[exit_mask] * fill_price[exit_mask]
                cash += float(exit_notional.sum())
                cash -= float(np.abs(exit_notional).sum()) * cost_rate
                gross_turnover += float(np.abs(exit_notional).sum()) / max(day_open_equity, 1e-12)

                stop_out_count += int((stop_long | stop_short).sum())
                trailing_exit_count += int((trail_long | trail_short).sum())

                units = np.where(exit_mask, 0.0, units)
                active = active & ~exit_mask

            # Update the trailing extreme with this bar (survivors only).
            extreme = np.where(long_mask & active, np.maximum(extreme, bar_high), extreme)
            extreme = np.where(short_mask & active, np.minimum(extreme, bar_low), extreme)

            equity_bar = cash + float((units * bar_close).sum())
            # Measured from the PRE-cost open: the rebalance is value-neutral
            # except for cost, so this captures the fee as a step at the start
            # of the day plus the overnight gap. Measuring from the post-cost
            # base would shrink the denominator and normalize the cost away.
            unit_paths[day, offset] = equity_bar / equity_open - 1.0

        # `cash` stays FREE cash and `units` stay open positions: both are
        # carried across the day boundary untouched, so the next day's
        # `equity_open` marks the carried book at the new open. Overwriting cash
        # with the marked equity here would double-count the carried positions.
        #
        # The day baseline is the PRE-cost 00:00 OPEN equity rather than the
        # previous 23:00 close. In a 24/7 market open[D] == close[D-1] to within
        # a few bp, and using the open keeps the path exactly linear in g (a
        # close baseline would introduce a g^2 overnight x intraday cross term).
        # Cost stays linear too (proportional to g * notional), so the exact
        # scale-rebuild in equity_path_at / _resampled_equity_paths is preserved.
        # day_open_equity (post-cost) is logged separately for reporting only.
        # `scripts/run_survival_calibration.py` reports the day-boundary
        # continuity so that approximation is measured, not assumed.

    return BracketSimulation(
        day_index=day_index,
        hour_index=hour_index,
        symbols=list(symbols),
        unit_intraday_paths=unit_paths,
        day_open_equities=day_open_equity_log,
        stop_loss_pct=None if stop_loss_pct is None else float(stop_loss_pct),
        trailing_take_profit_pct=None if trailing_take_profit_pct is None else float(trailing_take_profit_pct),
        fee_rate=float(fee_rate),
        slippage=float(slippage),
        execution_lag_days=int(execution_lag_days),
        cascade_range_threshold=(
            None if cascade_range_threshold is None else float(cascade_range_threshold)
        ),
        stop_out_count=int(stop_out_count),
        trailing_exit_count=int(trailing_exit_count),
        cascade_fill_count=int(cascade_fill_count),
        flat_day_count=int(flat_day_count),
        gross_turnover=float(gross_turnover),
    )


# =====================================================================
# Linear rebuild at an arbitrary gross exposure scale
# =====================================================================
def equity_path_at(simulation: BracketSimulation, gross_exposure_scale: float, capital: float = 1.0) -> np.ndarray:
    """Hourly equity curve (length n_days * BARS_PER_DAY) at the given scale."""
    g = float(gross_exposure_scale)
    intraday_factor = 1.0 + g * simulation.unit_intraday_paths          # (n_days, 24)
    day_end_factor = intraday_factor[:, -1]
    open_equity = capital * np.concatenate(([1.0], np.cumprod(day_end_factor)[:-1]))
    return (open_equity[:, None] * intraday_factor).ravel()


def daily_returns_at(simulation: BracketSimulation, gross_exposure_scale: float) -> np.ndarray:
    """Close-to-close daily returns at the given gross exposure scale."""
    return float(gross_exposure_scale) * simulation.unit_daily_paths


def max_drawdown_of(equity: np.ndarray, capital: float = 1.0) -> float:
    """Signed maximum drawdown (negative number) of an equity curve."""
    path = np.concatenate(([capital], np.asarray(equity, dtype=np.float64).ravel()))
    peak = np.maximum.accumulate(path)
    return float(np.min(path / peak - 1.0))


def performance_at(
    simulation: BracketSimulation,
    gross_exposure_scale: float,
    capital: float = DEFAULT_INITIAL_CAPITAL,
) -> Dict[str, float]:
    """Full performance / risk report for one exposure scale."""
    hourly_equity = equity_path_at(simulation, gross_exposure_scale, capital)
    daily_returns = daily_returns_at(simulation, gross_exposure_scale)

    hourly_grid = hourly_equity.reshape(simulation.n_days, BARS_PER_DAY)
    daily_equity = hourly_grid[:, -1]
    years = simulation.n_days / ANNUAL_DAYS
    total_return = float(daily_equity[-1] / capital - 1.0)
    cagr = float((daily_equity[-1] / capital) ** (1.0 / years) - 1.0) if daily_equity[-1] > 0 else -1.0

    mean_return = float(np.mean(daily_returns))
    std_return = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 0.0
    downside = daily_returns[daily_returns < 0.0]
    downside_std = float(np.sqrt(np.mean(downside ** 2))) if downside.size else 0.0

    # Worst day measured from the 00:00 UTC baseline (prop-firm convention).
    open_equity = capital * np.concatenate(([1.0], np.cumprod(1.0 + daily_returns)[:-1]))
    worst_intraday_day = float(np.min(hourly_grid.min(axis=1) / open_equity - 1.0))

    intraday_dd = max_drawdown_of(hourly_equity, capital)
    daily_dd = max_drawdown_of(daily_equity, capital)

    return {
        "gross_exposure_scale": float(gross_exposure_scale),
        "total_return": total_return,
        "annualized_return": cagr,
        "sharpe_ratio": float((mean_return / (std_return + 1e-12)) * np.sqrt(ANNUAL_DAYS)),
        "sortino_ratio": float((mean_return / (downside_std + 1e-12)) * np.sqrt(ANNUAL_DAYS)),
        "calmar_ratio": float(cagr / abs(intraday_dd)) if intraday_dd < 0 else 0.0,
        "max_drawdown_intraday": intraday_dd,
        "max_drawdown_daily_close": daily_dd,
        "worst_daily_close": float(np.min(daily_returns)) if len(daily_returns) else 0.0,
        "worst_intraday_day": worst_intraday_day,
        "best_daily_close": float(np.max(daily_returns)) if len(daily_returns) else 0.0,
        "daily_volatility": std_return,
    }


def hourly_equity_series(
    simulation: BracketSimulation,
    gross_exposure_scale: float,
    capital: float = DEFAULT_INITIAL_CAPITAL,
) -> pd.Series:
    """Hourly equity as a timestamped Series (for plotting / persistence)."""
    return pd.Series(
        equity_path_at(simulation, gross_exposure_scale, capital),
        index=simulation.hour_index,
        name="equity",
    )


def daily_equity_series(
    simulation: BracketSimulation,
    gross_exposure_scale: float,
    capital: float = DEFAULT_INITIAL_CAPITAL,
) -> pd.Series:
    """End-of-day (23:00 bar close) equity as a timestamped Series."""
    hourly_grid = equity_path_at(simulation, gross_exposure_scale, capital).reshape(
        simulation.n_days, BARS_PER_DAY
    )
    return pd.Series(hourly_grid[:, -1], index=simulation.day_index, name="equity")


def daily_return_series(
    simulation: BracketSimulation,
    gross_exposure_scale: float,
) -> pd.Series:
    """Close-to-close daily returns as a timestamped Series."""
    return pd.Series(
        daily_returns_at(simulation, gross_exposure_scale),
        index=simulation.day_index,
        name="daily_return",
    )


def worst_intraday_day_series(
    simulation: BracketSimulation,
    gross_exposure_scale: float,
) -> pd.Series:
    """
    Worst equity draw inside each UTC day measured from the 00:00 open baseline,
    which is the convention prop firms use for the daily loss limit.
    """
    hourly_grid = equity_path_at(simulation, gross_exposure_scale, 1.0).reshape(
        simulation.n_days, BARS_PER_DAY
    )
    open_baseline = np.concatenate(([1.0], np.cumprod(1.0 + daily_returns_at(simulation, gross_exposure_scale))[:-1]))
    return pd.Series(
        hourly_grid.min(axis=1) / open_baseline - 1.0,
        index=simulation.day_index,
        name="worst_intraday_draw",
    )


def daily_loss_gate_report(
    simulation: BracketSimulation,
    gross_exposure_scale: float,
    daily_loss_limit: float = 0.05,
) -> Dict[str, Any]:
    """
    Proxied worst-intraday-day report for the -5% daily-loss gate.

    The daily-bar backtest can only mark equity at the close, so the gate is
    proxied by the worst hourly print inside each UTC day measured from the
    00:00 open baseline (see `worst_intraday_day_series`). All existing APIs
    are unchanged; this is an additive reporter.
    """
    series = worst_intraday_day_series(simulation, gross_exposure_scale)
    worst_day = float(series.min()) if len(series) else 0.0
    worst_day_date = series.idxmin() if len(series) else None
    breaches = series[series <= -abs(float(daily_loss_limit))]
    return {
        "gross_exposure_scale": float(gross_exposure_scale),
        "daily_loss_limit": float(daily_loss_limit),
        "worst_intraday_day": worst_day,
        "worst_intraday_day_date": worst_day_date,
        "n_breach_days": int(len(breaches)),
        "breach_dates": [str(timestamp) for timestamp in breaches.index.tolist()],
        "passed": bool(worst_day > -abs(float(daily_loss_limit))),
    }


# =====================================================================
# Block-bootstrap drawdown VaR (used by the survival calibration)
# =====================================================================
def bootstrap_day_paths(
    simulation: BracketSimulation,
    n_simulations: int = 2000,
    seed: Optional[int] = 42,
    mean_block_length: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    Draw the stationary block-bootstrap (Politis & Romano, 1994) day-index paths.

    Returns an `(n_simulations, n_days)` int array of resampled day indices plus
    the mean block length actually used. The paths depend only on the empirical
    day sequence, never on the exposure scale, so they are drawn once and reused
    for every g -- which keeps the VaR surface a smooth deterministic function
    of g and makes the survival bisection well posed.
    """
    n_days = simulation.n_days
    if mean_block_length is None:
        mean_block_length = estimate_optimal_block_length(simulation.unit_daily_paths)
    mean_block_length = float(np.clip(mean_block_length, 1.0, float(n_days)))

    day_space = np.arange(n_days, dtype=np.int64)
    rng = np.random.default_rng(seed)
    paths = np.stack(
        [
            stationary_block_resample(day_space, n_days, mean_block_length, rng).astype(np.int64)
            for _ in range(n_simulations)
        ]
    )
    return paths, mean_block_length


def _resampled_equity_paths(
    simulation: BracketSimulation,
    sampled: np.ndarray,
    gross_exposure_scale: float,
    measure: str,
) -> np.ndarray:
    """
    Equity curves (starting at 1.0) of a batch of resampled day sequences.

    Shape is `(batch, n_days + 1)` for `measure="daily"` and
    `(batch, n_days * BARS_PER_DAY + 1)` for `measure="intraday"`.
    """
    unit_paths = simulation.unit_intraday_paths
    g = float(gross_exposure_scale)
    batch = int(sampled.shape[0])

    if measure == "daily":
        factors = 1.0 + g * unit_paths[sampled, -1]
        path = np.cumprod(factors, axis=1)
    else:
        factors = 1.0 + g * unit_paths[sampled, :]
        day_end = factors[:, :, -1]
        open_equity = np.concatenate((np.ones((batch, 1)), np.cumprod(day_end, axis=1)[:, :-1]), axis=1)
        path = (open_equity[:, :, None] * factors).reshape(batch, -1)

    return np.concatenate((np.ones((batch, 1)), path), axis=1)


def maxdd_distribution(
    simulation: BracketSimulation,
    day_paths: np.ndarray,
    gross_exposure_scale: float,
    measure: str = "intraday",
    chunk_size: int = 50,
) -> np.ndarray:
    """
    Maximum drawdown (negative fractions) of every bootstrap path at scale g.

    `measure="intraday"` marks the drawdown on the full hourly path (what a prop
    firm monitoring live equity sees); `measure="daily"` uses the close-to-close
    daily path (what the daily-bar backtest reports).
    """
    if measure not in ("intraday", "daily"):
        raise ValueError("measure must be 'intraday' or 'daily'")

    n_paths = int(day_paths.shape[0])
    out = np.empty(n_paths, dtype=np.float64)

    for start in range(0, n_paths, chunk_size):
        stop = int(min(start + chunk_size, n_paths))
        path = _resampled_equity_paths(simulation, day_paths[start:stop], gross_exposure_scale, measure)
        peak = np.maximum.accumulate(path, axis=1)
        out[start:stop] = (path / peak - 1.0).min(axis=1)

    return out


def bootstrap_barrier_outcomes(
    simulation: BracketSimulation,
    day_paths: np.ndarray,
    gross_exposure_scale: float,
    target_profit_pct: float = 0.08,
    barrier_drawdown_pct: float = 0.10,
    is_static_drawdown: bool = False,
    horizon_days: int = 548,
    measure: str = "intraday",
    chunk_size: int = 50,
    daily_loss_limit_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Prop-firm knock-out barrier statistics on the *bracketed* bootstrap paths.

    Evaluates, over the first `horizon_days` of every resampled path, whether
    equity reaches `target_profit_pct` before breaching `barrier_drawdown_pct`
    (static floor off the starting balance, or trailing off the high-water
    mark). A same-step tie is scored as a breach (conservative).

    `daily_loss_limit_pct` adds the second equity limit prop firms such as
    Propr enforce: the equity floor at start-of-day balance * (1 - limit),
    recalculated every 00:00 UTC and breached the moment equity touches it,
    open P&L included. The book here is rebalanced at the 00:00 open, so the
    marked equity at the rebalance equals the balance (positions are freshly
    entered at open prices, zero unrealized P&L) and within a day
    equity_t = open_equity * (1 + g * u[d, t]). The touch test therefore
    reduces to the scale-free condition min_t (1 + g * u[d, t]) <= 1 - limit,
    evaluated on the hourly path -- exact under the linear-in-g model. Ruin
    is attributed to whichever limit touches first (a same-step tie is
    charged to the daily loss); requires measure="intraday" because daily
    closes cannot observe an intraday touch.
    """
    if measure not in ("intraday", "daily"):
        raise ValueError("measure must be 'intraday' or 'daily'")
    if daily_loss_limit_pct is not None and measure != "intraday":
        raise ValueError(
            "daily_loss_limit_pct requires measure='intraday' "
            "(the daily loss limit is an intraday equity touch)"
        )

    horizon_days = int(min(horizon_days, simulation.n_days))
    sampled_all = day_paths[:, :horizon_days]
    steps_per_day = BARS_PER_DAY if measure == "intraday" else 1
    never = np.iinfo(np.int64).max

    passed_count = 0
    ruined_count = 0
    daily_loss_ruined_count = 0
    barrier_ruined_count = 0
    days_to_pass: List[np.ndarray] = []
    n_paths = int(sampled_all.shape[0])

    for start in range(0, n_paths, chunk_size):
        stop = int(min(start + chunk_size, n_paths))
        equity = _resampled_equity_paths(simulation, sampled_all[start:stop], gross_exposure_scale, measure)
        peak = np.maximum.accumulate(equity, axis=1)
        drawdown = (equity - 1.0) if is_static_drawdown else (equity / peak - 1.0)

        barrier_hit = drawdown <= -abs(barrier_drawdown_pct)
        target_hit = (equity - 1.0) >= target_profit_pct

        barrier_step = np.argmax(barrier_hit, axis=1)
        barrier_step = np.where(barrier_hit.any(axis=1), barrier_step, never)
        target_step = np.argmax(target_hit, axis=1)
        target_step = np.where(target_hit.any(axis=1), target_step, never)

        if daily_loss_limit_pct is not None:
            # Within a day equity is open_equity * (1 + g * u), so touching the
            # daily floor is a scale-free test on the unit intraday path of the
            # sampled day. Equity-path coordinates: column 0 is the starting
            # mark, day d's hour t sits at column 1 + d * 24 + t.
            factors = 1.0 + float(gross_exposure_scale) * simulation.unit_intraday_paths[sampled_all[start:stop]]
            touch = factors <= (1.0 - abs(float(daily_loss_limit_pct)))
            first_hour = np.argmax(touch, axis=2)
            day_touch = touch.any(axis=2)
            day_offsets = np.arange(touch.shape[1]) * BARS_PER_DAY
            daily_step = 1 + day_offsets[None, :] + first_hour
            daily_step = np.where(day_touch, daily_step, never)
            daily_first = daily_step.min(axis=1)
        else:
            daily_first = np.full(equity.shape[0], never, dtype=np.int64)

        ruin_step = np.minimum(barrier_step, daily_first)
        batch_passed = target_step < ruin_step
        batch_ruined = ~batch_passed & (ruin_step < never)
        batch_daily_ruined = batch_ruined & (daily_first <= barrier_step)
        batch_barrier_ruined = batch_ruined & ~batch_daily_ruined
        passed_count += int(batch_passed.sum())
        ruined_count += int(batch_ruined.sum())
        daily_loss_ruined_count += int(batch_daily_ruined.sum())
        barrier_ruined_count += int(batch_barrier_ruined.sum())
        days_to_pass.append(np.ceil(target_step[batch_passed] / steps_per_day))

    pass_days = np.concatenate(days_to_pass) if days_to_pass else np.array([], dtype=np.float64)
    undecided = n_paths - passed_count - ruined_count

    def quantile(value: float) -> float:
        return float(np.percentile(pass_days, value)) if pass_days.size else 0.0

    return {
        "model_type": "static_drawdown" if is_static_drawdown else "trailing_drawdown",
        "measure": measure,
        "gross_exposure_scale": float(gross_exposure_scale),
        "target_profit_pct": float(target_profit_pct),
        "barrier_drawdown_pct": float(barrier_drawdown_pct),
        "daily_loss_limit_pct": None if daily_loss_limit_pct is None else float(daily_loss_limit_pct),
        "horizon_days": horizon_days,
        "n_simulations": n_paths,
        "pass_probability": float(passed_count / n_paths),
        "ruin_probability": float(ruined_count / n_paths),
        "ruin_by_daily_loss_probability": float(daily_loss_ruined_count / n_paths),
        "ruin_by_max_drawdown_probability": float(barrier_ruined_count / n_paths),
        "undecided_probability": float(undecided / n_paths),
        "pass_timeline_days": {
            "fastest_25_percent": quantile(25.0),
            "median": quantile(50.0),
            "slowest_75_percent": quantile(75.0),
        },
    }


def dynamic_gear_walk(
    simulation: BracketSimulation,
    day_indices: np.ndarray,
    cushion_multiplier: float,
    gear_cap: float,
    barrier_drawdown_pct: float = 0.10,
    is_static_drawdown: bool = False,
    cushion_exponent: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-day gross exposure and open equity of the cushion-proportional rule
    on ONE day-index sequence, with no barriers applied.

    Exposure for day d is decided at the 00:00 open, before that day's marks:

        g_d = min(multiplier * ((E_d - F_d) / E_d)^exponent, gear_cap)

    where E_d is the open equity and F_d the ruin floor (static: the fixed
    starting-balance floor 1 - barrier; trailing: peak * (1 - barrier)).
    Exponent = 1.0 recovers standard CPPI; exponent < 1.0 implements Browne (1997)
    non-linear optimal stochastic barrier control.
    Returns `(gears, open_equities)`, each of length `len(day_indices)`.
    """
    barrier = abs(float(barrier_drawdown_pct))
    static_floor = 1.0 - barrier
    unit_paths = simulation.unit_intraday_paths

    equity = 1.0
    peak = 1.0
    gears = np.empty(len(day_indices), dtype=np.float64)
    opens = np.empty(len(day_indices), dtype=np.float64)
    for d, raw_idx in enumerate(day_indices):
        floor_now = static_floor if is_static_drawdown else peak * (1.0 - barrier)
        cushion = max(equity - floor_now, 0.0)
        cushion_ratio = cushion / equity
        scaled_cushion = (cushion_ratio ** cushion_exponent) if cushion_exponent != 1.0 else cushion_ratio
        gear = min(float(cushion_multiplier) * scaled_cushion, float(gear_cap))
        gears[d] = gear
        opens[d] = equity
        equity *= 1.0 + gear * unit_paths[int(raw_idx), -1]
        peak = max(peak, equity)
    return gears, opens


def dynamic_gear_barrier_outcomes(
    simulation: BracketSimulation,
    day_paths: np.ndarray,
    cushion_multiplier: float,
    gear_cap: float,
    target_profit_pct: float = 0.08,
    barrier_drawdown_pct: float = 0.10,
    is_static_drawdown: bool = False,
    horizon_days: Optional[int] = None,
    daily_loss_limit_pct: Optional[float] = None,
    chunk_size: int = 1000,
    cushion_exponent: float = 1.0,
) -> Dict[str, Any]:
    """
    Cushion-proportional (CPPI-style) gross exposure against prop-firm barriers.

    Instead of a constant gear, the exposure for day d is decided at the 00:00
    open, before that day's marks:

        g_d = min(multiplier * (E_d - F_d) / E_d, gear_cap)

    where E_d is the open equity and F_d the ruin floor (static: the fixed
    starting-balance floor; trailing: peak * (1 - barrier)). Losses shrink the
    cushion and therefore the gear -- the drawdown decelerates -- while profits
    widen the cushion and let the gear ramp toward `gear_cap`. On a STATIC
    floor the cushion grows without bound as equity rises, which is exactly the
    asymmetry a constant gear leaves unused.

    One-period floor guarantee (no gap risk): the hourly mark is
    E * (1 + g_d * u), so if multiplier * |min_t u[j, t]| < 1 for every realized
    day j, no single day can touch the floor even at full cushion deployment.
    The block bootstrap only resamples realized days, so that guarantee holds
    exactly inside the model. `gear_cap` additionally bounds the daily-loss
    touch test g_d * |min_t u[j, t]| <= limit.

    Only the intraday measure exists (no `measure` parameter): the daily-loss
    limit is an intraday equity touch and the gear itself is set at the daily
    open. Same-step ties are scored as breaches (conservative), and a tie
    between the daily-loss and drawdown floors is charged to the daily loss --
    the same conventions as `bootstrap_barrier_outcomes`.
    """
    if cushion_multiplier <= 0.0:
        raise ValueError("cushion_multiplier must be positive")
    if gear_cap <= 0.0:
        raise ValueError("gear_cap must be positive")

    horizon_days = int(simulation.n_days if horizon_days is None else min(int(horizon_days), simulation.n_days))
    unit_paths = simulation.unit_intraday_paths
    n_paths = int(day_paths.shape[0])
    never = np.iinfo(np.int64).max
    barrier = abs(float(barrier_drawdown_pct))
    static_floor = 1.0 - barrier
    target_level = 1.0 + float(target_profit_pct)
    daily_floor_factor = None if daily_loss_limit_pct is None else 1.0 - abs(float(daily_loss_limit_pct))

    passed_count = 0
    ruined_count = 0
    daily_loss_ruined_count = 0
    barrier_ruined_count = 0
    days_to_pass: List[np.ndarray] = []
    gear_integral_total = 0.0
    walked_days_total = 0

    def _first_hour(touch: np.ndarray) -> np.ndarray:
        hit_any = touch.any(axis=1)
        first = np.argmax(touch, axis=1)
        return np.where(hit_any, first, BARS_PER_DAY)

    for start in range(0, n_paths, chunk_size):
        stop = int(min(start + chunk_size, n_paths))
        sampled = day_paths[start:stop, :horizon_days]
        batch = int(sampled.shape[0])

        equity = np.ones(batch)
        peak = np.ones(batch)
        verdict = np.zeros(batch, dtype=np.int8)  # 0 live, 1 pass, 2 barrier ruin, 3 daily-loss ruin
        pass_step = np.full(batch, never, dtype=np.int64)
        gear_integral = np.zeros(batch)
        days_live = np.zeros(batch, dtype=np.int64)

        for d in range(horizon_days):
            live = verdict == 0
            if not live.any():
                break

            u = unit_paths[sampled[:, d]]
            floor_now = static_floor if is_static_drawdown else peak * (1.0 - barrier)
            cushion = np.maximum(equity - floor_now, 0.0)
            cushion_ratio = cushion / equity
            scaled_cushion = (cushion_ratio ** cushion_exponent) if cushion_exponent != 1.0 else cushion_ratio
            gear = np.minimum(float(cushion_multiplier) * scaled_cushion, float(gear_cap))

            factors = 1.0 + gear[:, None] * u
            marks = equity[:, None] * factors

            target_hit = marks >= target_level
            if is_static_drawdown:
                barrier_hit = marks <= static_floor
            else:
                running_peak = np.maximum.accumulate(marks, axis=1)
                barrier_hit = marks <= np.maximum(peak[:, None], running_peak) * (1.0 - barrier)
            if daily_floor_factor is None:
                daily_hit = np.zeros_like(barrier_hit)
            else:
                daily_hit = factors <= daily_floor_factor

            target_h = _first_hour(target_hit)
            barrier_h = _first_hour(barrier_hit)
            daily_h = _first_hour(daily_hit)
            ruin_h = np.minimum(barrier_h, daily_h)

            step_base = 1 + d * BARS_PER_DAY
            newly_passed = live & (target_h < ruin_h)
            newly_daily = live & ~newly_passed & (daily_h < BARS_PER_DAY) & (daily_h <= barrier_h)
            newly_barrier = live & ~newly_passed & ~newly_daily & (barrier_h < BARS_PER_DAY)

            verdict[newly_passed] = 1
            pass_step[newly_passed] = step_base + target_h[newly_passed]
            verdict[newly_daily] = 3
            verdict[newly_barrier] = 2

            survive = live & (verdict == 0)
            equity[survive] = marks[survive, -1]
            peak[survive] = np.maximum(peak[survive], marks[survive].max(axis=1))
            gear_integral[live] += gear[live]
            days_live[live] += 1

        passed_count += int((verdict == 1).sum())
        ruined_count += int((verdict >= 2).sum())
        daily_loss_ruined_count += int((verdict == 3).sum())
        barrier_ruined_count += int((verdict == 2).sum())
        days_to_pass.append(np.ceil(pass_step[verdict == 1] / BARS_PER_DAY))
        gear_integral_total += float(gear_integral.sum())
        walked_days_total += int(days_live.sum())

    pass_days = np.concatenate(days_to_pass) if days_to_pass else np.array([], dtype=np.float64)
    undecided = n_paths - passed_count - ruined_count

    def quantile(value: float) -> float:
        return float(np.percentile(pass_days, value)) if pass_days.size else 0.0

    return {
        "model_type": "dynamic_gear_" + ("static_drawdown" if is_static_drawdown else "trailing_drawdown"),
        "measure": "intraday",
        "cushion_multiplier": float(cushion_multiplier),
        "cushion_exponent": float(cushion_exponent),
        "gear_cap": float(gear_cap),
        "initial_gear": float(min(float(cushion_multiplier) * barrier, float(gear_cap))),
        "target_profit_pct": float(target_profit_pct),
        "barrier_drawdown_pct": float(barrier_drawdown_pct),
        "daily_loss_limit_pct": None if daily_loss_limit_pct is None else float(daily_loss_limit_pct),
        "horizon_days": horizon_days,
        "n_simulations": n_paths,
        "pass_probability": float(passed_count / n_paths),
        "ruin_probability": float(ruined_count / n_paths),
        "ruin_by_daily_loss_probability": float(daily_loss_ruined_count / n_paths),
        "ruin_by_max_drawdown_probability": float(barrier_ruined_count / n_paths),
        "undecided_probability": float(undecided / n_paths),
        "pass_timeline_days": {
            "fastest_25_percent": quantile(25.0),
            "median": quantile(50.0),
            "slowest_75_percent": quantile(75.0),
        },
        "mean_realized_gear": float(gear_integral_total / walked_days_total) if walked_days_total else 0.0,
    }


def attach_barrier_diagnostics(
    portfolio: Any,
    data: Dict[str, pd.DataFrame],
    params: Optional[Dict[str, Any]] = None,
    fee_rate: float = 0.0,
    slippage_rate: float = 0.0,
    execution_lag_days: int = 1,
    signal_weights: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Attach the hourly bracket audit to a portfolio, from config alone.

    Orchestrates this module's primitives so that every strategy which models prop-firm barriers
    shares ONE implementation instead of copy-pasting the block. Attaches three attributes:

    * ``_bracket_simulation``       -- the hourly bracket simulation;
    * ``_barrier_verdict_realized`` -- first-passage along the single historical day order
      (deterministic; its probabilities are 0/1 flags);
    * ``_barrier_verdict``          -- stationary block bootstrap (Politis & Romano 1994, with the
      Politis & White 2004 automatic block length) over resampled day orders. Only this one
      supports a probability statement.

    Every input is read from ``params`` so a config fully determines the audit:
    ``bracket_stop_loss_pct`` / ``bracket_trailing_take_profit_pct`` /
    ``bracket_cascade_range_threshold`` (an explicit ``null`` disables a bracket),
    ``barrier_target_profit_pct``, ``barrier_drawdown_pct``, ``barrier_daily_loss_limit_pct``,
    ``cushion_multiplier`` / ``gear_cap`` (also honoured under a ``cppi:`` mapping),
    ``bootstrap_simulations`` and ``bootstrap_seed``. ``signal_weights`` may be supplied
    by the strategy when the generic daily multi-factor signal builder is not the strategy
    being audited; when omitted, the historical prop-firm multi-factor builder is used.
    """
    params = params or {}
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    if signal_weights is None:
        signal_weights = build_signal_weights(data, params)
    simulation = simulate_bracket_execution(
        ohlc,
        symbols,
        hour_index,
        signal_weights,
        stop_loss_pct=params.get("bracket_stop_loss_pct", DEFAULT_STOP_LOSS_PCT),
        trailing_take_profit_pct=params.get(
            "bracket_trailing_take_profit_pct", DEFAULT_TRAILING_TAKE_PROFIT_PCT
        ),
        cascade_range_threshold=params.get(
            "bracket_cascade_range_threshold", DEFAULT_CASCADE_RANGE_THRESHOLD
        ),
        fee_rate=fee_rate,
        slippage=slippage_rate,
        execution_lag_days=execution_lag_days,
    )

    cppi_config = params.get("cppi") if isinstance(params.get("cppi"), dict) else None

    def cppi_value(key: str, default: float) -> float:
        if cppi_config and key in cppi_config:
            return float(cppi_config[key])
        return float(params.get(key, default))

    barrier_kwargs: Dict[str, Any] = {
        "cushion_multiplier": cppi_value("cushion_multiplier", 5.0),
        "gear_cap": cppi_value("gear_cap", 0.40),
        "target_profit_pct": float(params.get("barrier_target_profit_pct", 0.10)),
        "barrier_drawdown_pct": float(params.get("barrier_drawdown_pct", 0.06)),
        "is_static_drawdown": bool(params.get("barrier_is_static_drawdown", True)),
        "horizon_days": simulation.n_days,
        "daily_loss_limit_pct": params.get("barrier_daily_loss_limit_pct", 0.03),
    }

    realized_paths = np.arange(simulation.n_days, dtype=np.int64)[None, :]
    realized_verdict = dynamic_gear_barrier_outcomes(simulation, realized_paths, **barrier_kwargs)

    n_simulations = int(params.get("bootstrap_simulations", 2000))
    day_paths, block_length = bootstrap_day_paths(
        simulation,
        n_simulations=n_simulations,
        seed=params.get("bootstrap_seed", 42),
    )
    verdict = dynamic_gear_barrier_outcomes(simulation, day_paths, **barrier_kwargs)
    verdict["n_simulations"] = n_simulations
    verdict["block_length_days"] = float(block_length)

    portfolio._bracket_simulation = simulation  # type: ignore[attr-defined]
    portfolio._barrier_verdict = verdict  # type: ignore[attr-defined]
    portfolio._barrier_verdict_realized = realized_verdict  # type: ignore[attr-defined]
    return verdict


def analytic_days_to_target(
    simulation: BracketSimulation,
    gross_exposure_scale: float,
    target_profit_pct: float = 0.08,
) -> Dict[str, float]:
    """
    Horizon-free first-passage estimate: with daily mean mu = g * mean(u) and
    daily volatility sigma = g * std(u), the deterministic crossing time of
    +target is target / mu. This is the number to quote when the answer exceeds
    the bootstrap's own 3-year window.
    """
    unit_daily = simulation.unit_daily_paths
    mu = float(gross_exposure_scale) * float(np.mean(unit_daily))
    sigma = float(gross_exposure_scale) * float(np.std(unit_daily, ddof=1))
    if mu <= 0.0:
        return {"daily_mean_return": mu, "daily_volatility": sigma, "days_to_target": float("inf"), "months_to_target": float("inf")}
    days = float(target_profit_pct / mu)
    return {
        "daily_mean_return": mu,
        "daily_volatility": sigma,
        "days_to_target": days,
        "months_to_target": days / 30.4375,
    }


def exposure_var_frontier(
    simulation: BracketSimulation,
    day_paths: np.ndarray,
    gross_exposure_grid: np.ndarray,
    measure: str = "intraday",
) -> pd.DataFrame:
    """
    VaR95 / VaR99 of MaxDD across a grid of gross exposure scales.

    Doubles as the monotonicity check that justifies bisecting on g.
    """
    rows = []
    for g in np.asarray(gross_exposure_grid, dtype=np.float64):
        drawdowns = maxdd_distribution(simulation, day_paths, g, measure=measure)
        severity = -drawdowns
        rows.append(
            {
                "gross_exposure_scale": float(g),
                "median_max_dd": float(-np.median(severity)),
                "var_95_max_dd": float(np.percentile(severity, 95.0)),
                "var_99_max_dd": float(np.percentile(severity, 99.0)),
                "prob_breach_5pct": float(np.mean(severity >= 0.05)),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_drawdown_var(
    simulation: BracketSimulation,
    gross_exposure_scale: float,
    n_simulations: int = 2000,
    seed: Optional[int] = 42,
    mean_block_length: Optional[float] = None,
    measure: str = "intraday",
    var_limit: float = 0.05,
    chunk_size: int = 50,
) -> Dict[str, Any]:
    """Convenience wrapper: draw bootstrap paths and summarize the MaxDD VaR."""
    day_paths, used_block_length = bootstrap_day_paths(
        simulation, n_simulations=n_simulations, seed=seed, mean_block_length=mean_block_length
    )
    drawdowns = maxdd_distribution(
        simulation, day_paths, gross_exposure_scale, measure=measure, chunk_size=chunk_size
    )
    severity = -drawdowns
    return {
        "measure": measure,
        "resampling_method": "stationary_block_bootstrap",
        "mean_block_length_days": used_block_length,
        "n_simulations": int(n_simulations),
        "gross_exposure_scale": float(gross_exposure_scale),
        "median_max_dd": float(-np.median(severity)),
        "mean_max_dd": float(-np.mean(severity)),
        "var_95_max_dd": float(np.percentile(severity, 95.0)),
        "var_99_max_dd": float(np.percentile(severity, 99.0)),
        "prob_max_dd_worse_than_limit": float(np.mean(severity >= var_limit)),
    }


def solve_survival_exposure(
    simulation: BracketSimulation,
    var_limit: float = 0.05,
    day_paths: Optional[np.ndarray] = None,
    n_simulations: int = 2000,
    seed: Optional[int] = 42,
    mean_block_length: Optional[float] = None,
    measure: str = "intraday",
    lower_bound: float = 0.0025,
    upper_bound: float = 1.0,
    tolerance: float = 1e-4,
) -> Dict[str, Any]:
    """
    Largest gross exposure scale g* whose block-bootstrap VaR99(MaxDD) stays
    strictly below `var_limit`.

    MaxDD severity is monotonically increasing in g on the fixed bootstrap path
    set (every daily return is g * u, so scaling g scales the whole log-path),
    hence a bisection on g converges to the exact threshold. Pass a precomputed
    `day_paths` array to reuse one draw across several architectures.
    """
    if day_paths is None:
        day_paths, used_block_length = bootstrap_day_paths(
            simulation, n_simulations=n_simulations, seed=seed, mean_block_length=mean_block_length
        )
    elif mean_block_length is not None:
        used_block_length = float(mean_block_length)
    else:
        used_block_length = float(estimate_optimal_block_length(simulation.unit_daily_paths))

    def var99_at(g: float) -> float:
        severity = -maxdd_distribution(simulation, day_paths, g, measure=measure)
        return float(np.percentile(severity, 99.0))

    var_lower = var99_at(lower_bound)
    var_upper = var99_at(upper_bound)

    if var_lower >= var_limit:
        return {
            "solved": False,
            "reason": "even the smallest tested exposure breaches the VaR limit",
            "gross_exposure_scale": float(lower_bound),
            "var_99_max_dd": float(var_lower),
            "var_limit": float(var_limit),
            "measure": measure,
            "n_simulations": int(day_paths.shape[0]),
            "mean_block_length_days": used_block_length,
            "iterations": 0,
        }
    if var_upper < var_limit:
        return {
            "solved": True,
            "reason": "the VaR limit is not binding up to gross exposure 1.0",
            "gross_exposure_scale": float(upper_bound),
            "var_99_max_dd": float(var_upper),
            "var_limit": float(var_limit),
            "measure": measure,
            "n_simulations": int(day_paths.shape[0]),
            "mean_block_length_days": used_block_length,
            "iterations": 0,
        }

    low, high = float(lower_bound), float(upper_bound)
    iterations = 0
    while (high - low) > tolerance and iterations < 60:
        mid = 0.5 * (low + high)
        if var99_at(mid) < var_limit:
            low = mid
        else:
            high = mid
        iterations += 1

    return {
        "solved": True,
        "reason": "bisection converged",
        "gross_exposure_scale": float(low),
        "var_99_max_dd": float(var99_at(low)),
        "var_limit": float(var_limit),
        "measure": measure,
        "n_simulations": int(day_paths.shape[0]),
        "mean_block_length_days": used_block_length,
        "iterations": int(iterations),
    }
