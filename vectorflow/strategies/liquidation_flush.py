#!/usr/bin/env python3
"""
BTC Liquidation-Flush Mean-Reversion Strategy (Pure OHLC)
=========================================================
Exploits forced liquidation cascades using price and volume only:
1. Detects crowded positioning via parabolic acceleration of the pre-flush
   move (abnormal steepening = market overexposed in one direction).
2. Identifies capitulation flushes: sharp move + volume spike well above
   average (forced selling, not organic drift).
3. Enters mean-reversion positions upon confirmed deceleration (price stall
   on recent returns).
4. Applies a cooldown period and exits after a fixed holding window.
No funding or leverage data required.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.data_loader import to_ohlc

# Calibrated strategy parameter constants for real crypto OHLC data
DEFAULT_FLUSH_LOOKBACK_HOURS = 16
DEFAULT_FLUSH_PERCENT = 0.05
DEFAULT_VOLUME_LOOKBACK_HOURS = 480
DEFAULT_VOLUME_SPIKE_MULT = 2.5
DEFAULT_ACCEL_MULT = 1.5
DEFAULT_DECELERATION_BOUNCE_PERCENT = 0.015
DEFAULT_TARGET_MA_HOURS = 24
DEFAULT_STOP_LOSS_PERCENT = 0.035
DEFAULT_TAKE_PROFIT_PERCENT = 0.045
DEFAULT_HOLDING_HOURS = 16
DEFAULT_COOLDOWN_HOURS = 8

DEFAULT_DIRECTION = "longonly"
DEFAULT_INITIAL_CASH = 10000.0
DEFAULT_FEE = 0.0004
DEFAULT_FREQUENCY = "1h"


@dataclass
class LiquidationFlushParameters:
    """Strategy configuration parameters."""
    flush_lookback_hours: int = DEFAULT_FLUSH_LOOKBACK_HOURS
    flush_percent: float = DEFAULT_FLUSH_PERCENT
    volume_lookback_hours: int = DEFAULT_VOLUME_LOOKBACK_HOURS
    volume_spike_mult: float = DEFAULT_VOLUME_SPIKE_MULT
    accel_mult: float = DEFAULT_ACCEL_MULT
    deceleration_bounce_percent: float = DEFAULT_DECELERATION_BOUNCE_PERCENT
    target_ma_hours: int = DEFAULT_TARGET_MA_HOURS
    stop_loss_percent: float = DEFAULT_STOP_LOSS_PERCENT
    take_profit_percent: float = DEFAULT_TAKE_PROFIT_PERCENT
    holding_hours: int = DEFAULT_HOLDING_HOURS
    cooldown_hours: int = DEFAULT_COOLDOWN_HOURS
    direction: str = DEFAULT_DIRECTION
    initial_cash: float = DEFAULT_INITIAL_CASH
    fee: float = DEFAULT_FEE
    frequency: str = DEFAULT_FREQUENCY
    use_accel_filter: bool = True
    use_volume_filter: bool = True
    use_reversal_filter: bool = True

    @classmethod
    def from_dict(cls, parameters_dict: Optional[Dict[str, Any]] = None) -> "LiquidationFlushParameters":
        """Build parameters from a configuration dictionary with default fallbacks."""
        if not parameters_dict:
            return cls()

        return cls(
            flush_lookback_hours=int(parameters_dict.get("flush_lookback_h", parameters_dict.get("flush_lookback_hours", DEFAULT_FLUSH_LOOKBACK_HOURS))),
            flush_percent=float(parameters_dict.get("flush_pct", parameters_dict.get("flush_percent", DEFAULT_FLUSH_PERCENT))),
            volume_lookback_hours=int(parameters_dict.get("volume_lookback_h", parameters_dict.get("volume_lookback_hours", DEFAULT_VOLUME_LOOKBACK_HOURS))),
            volume_spike_mult=float(parameters_dict.get("volume_spike_mult", DEFAULT_VOLUME_SPIKE_MULT)),
            accel_mult=float(parameters_dict.get("accel_mult", DEFAULT_ACCEL_MULT)),
            deceleration_bounce_percent=float(parameters_dict.get("decel_bounce_pct", parameters_dict.get("deceleration_bounce_percent", DEFAULT_DECELERATION_BOUNCE_PERCENT))),
            target_ma_hours=int(parameters_dict.get("target_ma_hours", DEFAULT_TARGET_MA_HOURS)),
            stop_loss_percent=float(parameters_dict.get("sl_pct", parameters_dict.get("stop_loss_percent", DEFAULT_STOP_LOSS_PERCENT))),
            take_profit_percent=float(parameters_dict.get("tp_pct", parameters_dict.get("take_profit_percent", DEFAULT_TAKE_PROFIT_PERCENT))),
            holding_hours=int(parameters_dict.get("hold_h", parameters_dict.get("holding_hours", DEFAULT_HOLDING_HOURS))),
            cooldown_hours=int(parameters_dict.get("cooldown_h", parameters_dict.get("cooldown_hours", DEFAULT_COOLDOWN_HOURS))),
            direction=str(parameters_dict.get("direction", DEFAULT_DIRECTION)),
            initial_cash=float(parameters_dict.get("initial_cash", DEFAULT_INITIAL_CASH)),
            fee=float(parameters_dict.get("fee", DEFAULT_FEE)),
            frequency=str(parameters_dict.get("freq", parameters_dict.get("frequency", DEFAULT_FREQUENCY))),
            use_accel_filter=bool(parameters_dict.get("use_accel_filter", True)),
            use_volume_filter=bool(parameters_dict.get("use_volume_filter", True)),
            use_reversal_filter=bool(parameters_dict.get("use_reversal_filter", True)),
        )


def apply_cooldown_filter(signals: np.ndarray, cooldown_bars: int) -> np.ndarray:
    """
    Filter consecutive True signals: keep only the first occurrence within cooldown_bars.
    """
    total_bars = len(signals)
    filtered_signals = np.zeros(total_bars, dtype=np.bool_)
    last_signal_index = -cooldown_bars - 1

    for bar_index in range(total_bars):
        if signals[bar_index]:
            if (bar_index - last_signal_index) >= cooldown_bars:
                filtered_signals[bar_index] = True
                last_signal_index = bar_index

    return filtered_signals


def calculate_fixed_holding_exits(entries: np.ndarray, holding_bars: int) -> np.ndarray:
    """
    Generate exit signals exactly holding_bars after each active entry.
    """
    total_bars = len(entries)
    exits = np.zeros(total_bars, dtype=np.bool_)
    in_position = False
    entry_bar = -1

    for bar_index in range(total_bars):
        if not in_position and entries[bar_index]:
            in_position = True
            entry_bar = bar_index
        elif in_position and (bar_index - entry_bar) >= holding_bars:
            exits[bar_index] = True
            in_position = False

    return exits


def simulate_dynamic_exits(
    close: np.ndarray,
    target_ma: np.ndarray,
    raw_entries: np.ndarray,
    cooldown_bars: int,
    max_holding_bars: int,
    stop_loss_percent: float,
    take_profit_percent: float,
    is_short: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate position lifecycle with cooldown, dynamic mean-reversion target,
    stop loss, and maximum holding window.
    """
    total_bars = len(close)
    entries = np.zeros(total_bars, dtype=np.bool_)
    exits = np.zeros(total_bars, dtype=np.bool_)

    in_position = False
    entry_bar = -1
    entry_price = 0.0
    last_entry_bar = -cooldown_bars - 1

    for bar_index in range(total_bars):
        current_price = close[bar_index]

        if in_position:
            bars_held = bar_index - entry_bar
            price_change = (current_price - entry_price) / entry_price
            pnl_percent = -price_change if is_short else price_change

            hit_stop_loss = pnl_percent <= -stop_loss_percent
            hit_take_profit = pnl_percent >= take_profit_percent
            
            if is_short:
                hit_target_ma = (bars_held >= 1) and (current_price <= target_ma[bar_index])
            else:
                hit_target_ma = (bars_held >= 1) and (current_price >= target_ma[bar_index])

            hit_timeout = bars_held >= max_holding_bars

            if hit_stop_loss or hit_take_profit or hit_target_ma or hit_timeout:
                exits[bar_index] = True
                in_position = False
        else:
            if raw_entries[bar_index] and (bar_index - last_entry_bar >= cooldown_bars):
                entries[bar_index] = True
                in_position = True
                entry_bar = bar_index
                entry_price = current_price
                last_entry_bar = bar_index

    return entries, exits


def generate_liquidation_flush_signals(
    dataframe: pd.DataFrame,
    parameters: LiquidationFlushParameters,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Calculate signals and exit points for liquidation flush mean-reversion.

    Returns:
        (long_entries, long_exits, short_entries, short_exits)
    """
    if "close" not in dataframe.columns:
        raise ValueError("DataFrame must contain a 'close' column.")

    close_series = dataframe["close"]
    open_series = dataframe["open"] if "open" in dataframe.columns else close_series
    low_series = dataframe["low"] if "low" in dataframe.columns else close_series
    high_series = dataframe["high"] if "high" in dataframe.columns else close_series

    # 1. Price flush (fast move over lookback)
    rolling_flush_return = close_series.pct_change(parameters.flush_lookback_hours)
    secondary_return = close_series.pct_change(max(parameters.flush_lookback_hours, 24))

    # 2. Capitulation proxy: volume spike well above average = forced selling,
    #    not organic drift. Skipped when no volume column is available.
    if "volume" in dataframe.columns:
        avg_volume = (
            dataframe["volume"]
            .rolling(parameters.volume_lookback_hours, min_periods=parameters.volume_lookback_hours)
            .mean()
            .shift(1)
        )
        volume_spike = dataframe["volume"] >= parameters.volume_spike_mult * avg_volume
        volume_spike = volume_spike.fillna(False)
    else:
        volume_spike = pd.Series(True, index=dataframe.index)

    # 3. Crowding proxy: parabolic acceleration of the pre-flush move.
    #    Split the flush window in halves; the second half must be steeper
    #    than the first in the same direction (abnormal steepening = market
    #    overexposed in one direction, no leverage data needed).
    half_window = max(1, parameters.flush_lookback_hours // 2)
    first_half_return = close_series.pct_change(half_window).shift(half_window)
    second_half_return = close_series.pct_change(half_window)
    accelerating_down = (
        (first_half_return < 0)
        & (second_half_return < 0)
        & (second_half_return.abs() >= parameters.accel_mult * first_half_return.abs())
    )
    accelerating_up = (
        (first_half_return > 0)
        & (second_half_return > 0)
        & (second_half_return.abs() >= parameters.accel_mult * first_half_return.abs())
    )

    # Long conditions: accelerating selloff + capitulation volume + deceleration reversal
    long_flushed = (rolling_flush_return <= -parameters.flush_percent) | (secondary_return <= -parameters.flush_percent * 1.25)
    long_bounce = close_series / low_series.rolling(3).min() - 1.0
    long_reversal = (close_series > open_series) & (
        (long_bounce >= parameters.deceleration_bounce_percent) | 
        (close_series.pct_change(1) >= parameters.deceleration_bounce_percent)
    )

    long_gate = long_flushed.copy()
    if parameters.use_accel_filter:
        long_gate &= accelerating_down
    if parameters.use_volume_filter:
        long_gate &= volume_spike
    if parameters.use_reversal_filter:
        long_gate &= long_reversal
    raw_long_signals = long_gate.to_numpy()

    # Short conditions: accelerating pump + capitulation volume + deceleration reversal down
    short_pumped = (rolling_flush_return >= parameters.flush_percent) | (secondary_return >= parameters.flush_percent * 1.25)
    short_drop = 1.0 - close_series / high_series.rolling(3).max()
    short_reversal = (close_series < open_series) & (
        (short_drop >= parameters.deceleration_bounce_percent) | 
        (close_series.pct_change(1) <= -parameters.deceleration_bounce_percent)
    )

    short_gate = short_pumped.copy()
    if parameters.use_accel_filter:
        short_gate &= accelerating_up
    if parameters.use_volume_filter:
        short_gate &= volume_spike
    if parameters.use_reversal_filter:
        short_gate &= short_reversal
    raw_short_signals = short_gate.to_numpy()

    # Mean-reversion target moving average
    target_ma = close_series.rolling(parameters.target_ma_hours, min_periods=1).mean().to_numpy()
    close_array = close_series.to_numpy()

    # Simulate position lifecycles with dynamic exits
    long_entries, long_exits = simulate_dynamic_exits(
        close=close_array,
        target_ma=target_ma,
        raw_entries=raw_long_signals,
        cooldown_bars=parameters.cooldown_hours,
        max_holding_bars=parameters.holding_hours,
        stop_loss_percent=parameters.stop_loss_percent,
        take_profit_percent=parameters.take_profit_percent,
        is_short=False,
    )

    short_entries, short_exits = simulate_dynamic_exits(
        close=close_array,
        target_ma=target_ma,
        raw_entries=raw_short_signals,
        cooldown_bars=parameters.cooldown_hours,
        max_holding_bars=parameters.holding_hours,
        stop_loss_percent=parameters.stop_loss_percent,
        take_profit_percent=parameters.take_profit_percent,
        is_short=True,
    )

    index = dataframe.index
    return (
        pd.Series(long_entries, index=index),
        pd.Series(long_exits, index=index),
        pd.Series(short_entries, index=index),
        pd.Series(short_exits, index=index),
    )


def create_portfolio(
    data: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
) -> vbt.Portfolio:
    """
    Create a VectorBT portfolio for the Liquidation-Flush strategy.
    Implements the standard VectorFlow strategy contract.
    """
    data = to_ohlc(data)

    parameters = LiquidationFlushParameters.from_dict(params)

    # Volume is optional: required for the capitulation filter, skipped when absent.
    long_entries, long_exits, short_entries, short_exits = generate_liquidation_flush_signals(
        dataframe=data,
        parameters=parameters,
    )

    direction = parameters.direction.lower()
    close = data["close"]

    if direction == "longonly":
        portfolio = vbt.Portfolio.from_signals(
            close=close,
            entries=long_entries,
            exits=long_exits,
            fees=parameters.fee,
            freq=parameters.frequency,
            init_cash=parameters.initial_cash,
            direction="longonly",
        )
    elif direction == "shortonly":
        portfolio = vbt.Portfolio.from_signals(
            close=close,
            short_entries=short_entries,
            short_exits=short_exits,
            fees=parameters.fee,
            freq=parameters.frequency,
            init_cash=parameters.initial_cash,
            direction="shortonly",
        )
    else:
        # Combined both directions (do not pass direction='both' as short_entries already specifies it)
        portfolio = vbt.Portfolio.from_signals(
            close=close,
            entries=long_entries,
            exits=long_exits,
            short_entries=short_entries,
            short_exits=short_exits,
            fees=parameters.fee,
            freq=parameters.frequency,
            init_cash=parameters.initial_cash,
        )

    return portfolio
