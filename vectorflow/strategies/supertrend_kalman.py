#!/usr/bin/env python3
"""
Supertrend Kalman Grid Strategy
===============================
Quantitative strategy combining a 1D Kalman-smoothed state filter with a
Supertrend regime detector and ATR-spaced grid accumulation with consecutive buy caps.

Economic Hypothesis:
Cryptocurrency price series exhibit extreme high-frequency noise that causes
classic trend filters (e.g. Supertrend, EMA) to suffer frequent whipsaws.
A Kalman state estimator separates true trend displacement from measurement noise,
while an ATR-spaced dynamic grid captures mean-reversion wicks within confirmed regimes.
"""

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

# =====================================================================
# Top-Level Constants
# =====================================================================
DEFAULT_TIMEFRAME: str = "1h"
DEFAULT_KALMAN_PROCESS_VARIANCE: float = 1e-4
DEFAULT_KALMAN_MEASURE_VARIANCE: float = 1.0
DEFAULT_SUPERTREND_LENGTH: int = 10
DEFAULT_SUPERTREND_MULTIPLIER: float = 3.0
DEFAULT_ATR_LENGTH: int = 14
DEFAULT_ATR_MULTIPLIER: float = 2.0
DEFAULT_MAX_CONSECUTIVE_BUYS: int = 8
DEFAULT_GRID_LEVELS: int = 10
DEFAULT_INITIAL_CASH: float = 10000.0
DEFAULT_FEE_RATE: float = 0.0004         # 0.04% taker fee
DEFAULT_SLIPPAGE_RATE: float = 0.0001    # 0.01% slippage
MINIMUM_HISTORY_BARS: int = 30


def compute_kalman_smoother(
    prices: np.ndarray,
    process_variance: float = DEFAULT_KALMAN_PROCESS_VARIANCE,
    measure_variance: float = DEFAULT_KALMAN_MEASURE_VARIANCE,
) -> np.ndarray:
    """
    1D random-walk Kalman smoother for price noise suppression.

    Args:
        prices: Array of closing prices
        process_variance: Process noise covariance (Q)
        measure_variance: Measurement noise covariance (R)

    Returns:
        Smoothed price array
    """
    total_bars = len(prices)
    if total_bars == 0:
        return np.array([], dtype=np.float64)

    smoothed_estimates = np.zeros(total_bars, dtype=np.float64)
    state_estimate = float(prices[0])
    error_covariance = 1.0

    for index in range(total_bars):
        # Time update (Predict)
        error_covariance += process_variance

        # Measurement update (Correct)
        kalman_gain = error_covariance / (error_covariance + measure_variance)
        state_estimate += kalman_gain * (prices[index] - state_estimate)
        error_covariance *= (1.0 - kalman_gain)
        smoothed_estimates[index] = state_estimate

    return smoothed_estimates


def compute_average_true_range(
    highs: pd.Series,
    lows: pd.Series,
    closes: pd.Series,
    length: int = DEFAULT_ATR_LENGTH,
) -> pd.Series:
    """Compute Wilder's Average True Range (ATR)."""
    shifted_close = closes.shift(1)
    true_range_1 = highs - lows
    true_range_2 = (highs - shifted_close).abs()
    true_range_3 = (lows - shifted_close).abs()

    true_range = pd.concat([true_range_1, true_range_2, true_range_3], axis=1).max(axis=1)
    average_true_range = true_range.ewm(alpha=1.0 / length, adjust=False).mean()
    return average_true_range.fillna(0.0)


def compute_supertrend(
    highs: pd.Series,
    lows: pd.Series,
    closes: pd.Series,
    length: int = DEFAULT_SUPERTREND_LENGTH,
    multiplier: float = DEFAULT_SUPERTREND_MULTIPLIER,
    use_kalman: bool = True,
    process_variance: float = DEFAULT_KALMAN_PROCESS_VARIANCE,
    measure_variance: float = DEFAULT_KALMAN_MEASURE_VARIANCE,
) -> Tuple[pd.Series, pd.Series]:
    """
    Compute Supertrend bands and regime direction (+1 Bullish, -1 Bearish).
    Optionally applies Kalman smoothing to the reference price.
    """
    average_true_range = compute_average_true_range(highs, lows, closes, length)

    if use_kalman:
        smoothed_prices = compute_kalman_smoother(closes.to_numpy(), process_variance, measure_variance)
        reference_prices = pd.Series(smoothed_prices, index=closes.index)
    else:
        reference_prices = closes

    basic_upper_band = (highs + lows) / 2.0 + multiplier * average_true_range
    basic_lower_band = (highs + lows) / 2.0 - multiplier * average_true_range

    total_bars = len(closes)
    final_upper_band = np.zeros(total_bars, dtype=np.float64)
    final_lower_band = np.zeros(total_bars, dtype=np.float64)
    trend_direction = np.ones(total_bars, dtype=np.int64)

    upper_array = basic_upper_band.to_numpy()
    lower_array = basic_lower_band.to_numpy()
    close_array = reference_prices.to_numpy()

    for index in range(1, total_bars):
        # Final lower band
        if lower_array[index] > final_lower_band[index - 1] or close_array[index - 1] < final_lower_band[index - 1]:
            final_lower_band[index] = lower_array[index]
        else:
            final_lower_band[index] = final_lower_band[index - 1]

        # Final upper band
        if upper_array[index] < final_upper_band[index - 1] or close_array[index - 1] > final_upper_band[index - 1]:
            final_upper_band[index] = upper_array[index]
        else:
            final_upper_band[index] = final_upper_band[index - 1]

        # Trend direction determination
        if trend_direction[index - 1] == 1:
            if close_array[index] < final_lower_band[index]:
                trend_direction[index] = -1
            else:
                trend_direction[index] = 1
        else:
            if close_array[index] > final_upper_band[index]:
                trend_direction[index] = 1
            else:
                trend_direction[index] = -1

    supertrend_band = np.where(trend_direction == 1, final_lower_band, final_upper_band)
    return pd.Series(supertrend_band, index=closes.index), pd.Series(trend_direction, index=closes.index)


def generate_grid_orders(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trend_direction: np.ndarray,
    average_true_range: np.ndarray,
    initial_cash: float = DEFAULT_INITIAL_CASH,
    grid_levels: int = DEFAULT_GRID_LEVELS,
    atr_multiplier: float = DEFAULT_ATR_MULTIPLIER,
    max_consecutive_buys: int = DEFAULT_MAX_CONSECUTIVE_BUYS,
) -> np.ndarray:
    """Generate order size series based on ATR grid accumulation within trend regime."""
    total_bars = len(closes)
    order_sizes = np.zeros(total_bars, dtype=np.float64)
    dollars_per_level = initial_cash / max(1, grid_levels)

    active_grid = np.array([], dtype=np.float64)
    grid_pointer = -1
    current_inventory = 0.0
    regime_buys_count = 0

    for index in range(1, total_bars):
        previous_bullish = (trend_direction[index - 1] == 1)
        current_bullish = (trend_direction[index] == 1)

        if current_bullish and not previous_bullish:
            # Regime flip to Bull: initialize dynamic grid around current price
            close_price = closes[index]
            atr_val = average_true_range[index]
            spacing = float(np.clip(atr_multiplier * atr_val / close_price, 0.003, 0.05))

            half_levels = grid_levels // 2
            relative_multipliers = [k * spacing for k in range(-half_levels, half_levels + 1) if k != 0]
            active_grid = np.array(sorted([close_price * (1.0 + m) for m in relative_multipliers]), dtype=np.float64)
            grid_pointer = int(np.searchsorted(active_grid, close_price))
            current_inventory = 0.0
            regime_buys_count = 0

        elif not current_bullish and previous_bullish:
            # Regime flip to Bear: liquidate all accumulated inventory
            if current_inventory > 0.0:
                order_sizes[index] = -current_inventory
                current_inventory = 0.0
            active_grid = np.array([], dtype=np.float64)
            grid_pointer = -1

        elif current_bullish and len(active_grid) > 0:
            # Buy limit execution on dip
            if grid_pointer > 0 and lows[index] <= active_grid[grid_pointer - 1]:
                while grid_pointer > 0 and lows[index] <= active_grid[grid_pointer - 1] and regime_buys_count < max_consecutive_buys:
                    grid_pointer -= 1
                    purchased_units = dollars_per_level / closes[index]
                    order_sizes[index] += purchased_units
                    current_inventory += purchased_units
                    regime_buys_count += 1

            # Sell limit execution on rip
            elif current_inventory > 0.0 and grid_pointer < len(active_grid) and highs[index] >= active_grid[grid_pointer]:
                while grid_pointer < len(active_grid) and highs[index] >= active_grid[grid_pointer]:
                    sold_units = min(dollars_per_level / closes[index], current_inventory)
                    if sold_units <= 0.0:
                        break
                    order_sizes[index] -= sold_units
                    current_inventory -= sold_units
                    grid_pointer += 1

    return order_sizes


def create_portfolio(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Instantiate VectorBT Portfolio for Supertrend Kalman Grid Strategy.

    Args:
        data: OHLCV DataFrame or dictionary of DataFrames
        params: Strategy parameters dictionary
        **kwargs: Additional parameters passed to Portfolio.from_orders

    Returns:
        vbt.Portfolio backtest instance
    """
    if params is None:
        params = {}

    # Extract single DataFrame if dict passed
    if isinstance(data, dict):
        first_symbol = next(iter(data.keys()))
        data_frame = data[first_symbol]
    elif isinstance(data, pd.DataFrame):
        data_frame = data
    else:
        raise TypeError(f"Unsupported data type: {type(data)}. Expected DataFrame or Dict[str, DataFrame].")

    if not isinstance(data_frame.index, pd.DatetimeIndex):
        data_frame.index = pd.to_datetime(data_frame.index, utc=True)

    required_columns = ["close", "high", "low"]
    for column in required_columns:
        if column not in data_frame.columns:
            raise ValueError(f"Missing required column '{column}' in input data.")

    if len(data_frame) < MINIMUM_HISTORY_BARS:
        raise ValueError(f"Insufficient history: {len(data_frame)} bars available, {MINIMUM_HISTORY_BARS} required.")

    # Extract parameters
    use_kalman = bool(params.get("use_kalman", True))
    process_variance = float(params.get("kalman_process_variance", DEFAULT_KALMAN_PROCESS_VARIANCE))
    measure_variance = float(params.get("kalman_measure_variance", DEFAULT_KALMAN_MEASURE_VARIANCE))
    supertrend_length = int(params.get("supertrend_length", DEFAULT_SUPERTREND_LENGTH))
    supertrend_multiplier = float(params.get("supertrend_multiplier", DEFAULT_SUPERTREND_MULTIPLIER))
    atr_length = int(params.get("atr_length", DEFAULT_ATR_LENGTH))
    atr_multiplier = float(params.get("atr_multiplier", DEFAULT_ATR_MULTIPLIER))
    grid_levels = int(params.get("grid_levels", DEFAULT_GRID_LEVELS))
    max_buys = int(params.get("max_consecutive_buys", DEFAULT_MAX_CONSECUTIVE_BUYS))
    initial_cash = float(params.get("initial_cash", DEFAULT_INITIAL_CASH))
    fee_rate = float(params.get("fee_rate", DEFAULT_FEE_RATE))
    slippage_rate = float(params.get("slippage", DEFAULT_SLIPPAGE_RATE))
    timeframe = str(params.get("timeframe", DEFAULT_TIMEFRAME))

    highs = data_frame["high"].astype(float)
    lows = data_frame["low"].astype(float)
    closes = data_frame["close"].astype(float)

    # 1. Compute Supertrend with optional Kalman smoothing
    _, trend_direction = compute_supertrend(
        highs=highs,
        lows=lows,
        closes=closes,
        length=supertrend_length,
        multiplier=supertrend_multiplier,
        use_kalman=use_kalman,
        process_variance=process_variance,
        measure_variance=measure_variance,
    )

    # 2. Compute ATR for dynamic grid spacing
    average_true_range = compute_average_true_range(highs, lows, closes, length=atr_length)

    # 3. Generate grid order sizes
    order_sizes = generate_grid_orders(
        highs=highs.to_numpy(),
        lows=lows.to_numpy(),
        closes=closes.to_numpy(),
        trend_direction=trend_direction.to_numpy(),
        average_true_range=average_true_range.to_numpy(),
        initial_cash=initial_cash,
        grid_levels=grid_levels,
        atr_multiplier=atr_multiplier,
        max_consecutive_buys=max_buys,
    )

    size_series = pd.Series(order_sizes, index=data_frame.index)

    # 4. Generate portfolio
    portfolio = vbt.Portfolio.from_orders(
        close=closes,
        size=size_series,
        size_type="amount",
        init_cash=initial_cash,
        fees=fee_rate,
        slippage=slippage_rate,
        freq=timeframe,
        direction="longonly",
        **kwargs,
    )

    return portfolio
