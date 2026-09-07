#!/usr/bin/env python3
"""
Walk-Forward Analysis Engine.
Implements robust rolling out-of-sample parameter optimization and validation.
Dynamically handles candle frequency to ensure time intervals accurately reflect calendar days.
Data may be a single OHLC DataFrame or a dict {symbol: DataFrame}; all access goes through the
data-shape adapters so both forms walk forward identically.
"""

from itertools import product
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.data_loader import data_index, data_length, slice_data, to_ohlc
from vectorflow.core.portfolio_builder import create_portfolio, get_optimization_grid
from vectorflow.optimization.grid_search import expand_parameter_grid

DEFAULT_TRAIN_DAYS = 365
DEFAULT_TEST_DAYS = 90
MAX_WINDOWS = 10
MAX_PARAM_COMBINATIONS = 200

STABILITY_THRESHOLD_STABLE = 0.7
STABILITY_THRESHOLD_MODERATE = 0.4
SIMPLE_WALKFORWARD_TRAIN_RATIO = 0.8


def infer_bars_per_day_and_freq(index: pd.DatetimeIndex) -> Tuple[int, str]:
    """
    Infer the number of bars per day and frequency string from DatetimeIndex.
    """
    if len(index) < 2:
        return 24, "1h"

    diffs = pd.Series(index).diff().dropna()
    median_seconds = diffs.median().total_seconds()

    if median_seconds <= 0:
        return 24, "1h"

    seconds_in_day = 86400
    bars_per_day = max(1, int(round(seconds_in_day / median_seconds)))

    if 3500 <= median_seconds <= 3700:
        frequency_string = "1h"
    elif 85000 <= median_seconds <= 87000:
        frequency_string = "1d"
    elif 55 <= median_seconds <= 65:
        frequency_string = "1m"
    elif 290 <= median_seconds <= 310:
        frequency_string = "5m"
    elif 890 <= median_seconds <= 910:
        frequency_string = "15m"
    elif 14300 <= median_seconds <= 14500:
        frequency_string = "4h"
    else:
        frequency_string = "1h"

    return bars_per_day, frequency_string


def optimize_window(
    strategy_name: str,
    data: Any,
    expanded_grid: Dict[str, List[Any]],
    max_combinations: int = MAX_PARAM_COMBINATIONS,
) -> Tuple[Dict[str, Any], float]:
    """Optimize parameters on a single train window."""
    from vectorflow.core.portfolio_builder import get_default_parameters

    parameter_names = list(expanded_grid.keys())
    parameter_values = list(expanded_grid.values())
    combinations = list(product(*parameter_values))

    best_parameters = get_default_parameters(strategy_name)
    best_sharpe = -float("inf")

    test_limit = min(len(combinations), max_combinations)

    for combination in combinations[:test_limit]:
        parameters = dict(zip(parameter_names, combination))
        try:
            portfolio = create_portfolio(strategy_name, data, parameters)
            stats = portfolio.stats()
            sharpe_raw = stats.get("Sharpe Ratio") if stats is not None else None

            if sharpe_raw is not None and np.isfinite(float(sharpe_raw)):
                sharpe = float(sharpe_raw)
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_parameters = parameters
        except Exception:
            continue

    return best_parameters, best_sharpe if np.isfinite(best_sharpe) else 0.0


def calculate_stability(windows: List[Dict[str, Any]]) -> str:
    """Calculate parameter stability across walk-forward windows."""
    if len(windows) < 2:
        return "insufficient_data"

    parameter_sets = [w.get("best_params", {}) for w in windows if "best_params" in w]
    if not parameter_sets:
        return "no_optimization"

    unique_combinations = len(set(str(sorted(p.items())) for p in parameter_sets))
    stability_ratio = 1.0 - (unique_combinations / len(parameter_sets))

    if stability_ratio >= STABILITY_THRESHOLD_STABLE:
        return "stable"
    elif stability_ratio >= STABILITY_THRESHOLD_MODERATE:
        return "moderate"
    return "unstable"


def _finite_sharpe(stats: Any) -> float:
    """Extract Sharpe Ratio, coercing NaN/inf (e.g. zero-volatility windows) to 0.0."""
    if stats is None:
        return 0.0
    try:
        value = float(stats.get("Sharpe Ratio", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return value if np.isfinite(value) else 0.0


def run_walkforward_analysis(
    strategy_context: Any,
    data: Any,
    train_days: int = DEFAULT_TRAIN_DAYS,
    test_days: int = DEFAULT_TEST_DAYS,
) -> Dict[str, Any]:
    """
    Run walk-forward optimization and out-of-sample testing.
    Dynamically converts days into bar counts based on data frequency.
    """
    strategy_name = getattr(strategy_context, "name", str(strategy_context))
    optimization_grid = get_optimization_grid(strategy_name)

    if not optimization_grid:
        return simple_walkforward(strategy_context, data)

    expanded_grid = expand_parameter_grid(optimization_grid)

    index = data_index(data)
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Walk-forward analysis requires data with a DatetimeIndex.")

    bars_per_day, frequency_string = infer_bars_per_day_and_freq(index)
    train_bars = train_days * bars_per_day
    test_bars = test_days * bars_per_day
    total_bars = data_length(data)

    # If dataset is smaller than required, adaptively scale windows
    if total_bars < (train_bars + test_bars):
        # Scale to fit at least 2 windows (e.g. 60% train, 20% test, 20% second test)
        train_bars = max(50, int(total_bars * 0.5))
        test_bars = max(20, int(total_bars * 0.25))

    number_of_windows = min(MAX_WINDOWS, max(1, (total_bars - train_bars) // test_bars))

    windows = []
    for window_idx in range(number_of_windows):
        start_index = window_idx * test_bars
        train_end_index = start_index + train_bars
        test_end_index = train_end_index + test_bars

        if test_end_index > total_bars:
            break

        train_data = slice_data(data, start_index, train_end_index)
        test_data = slice_data(data, train_end_index, test_end_index)

        best_params, train_sharpe = optimize_window(strategy_name, train_data, expanded_grid)

        # Out of sample test
        test_portfolio = create_portfolio(strategy_name, test_data, best_params)
        test_sharpe = _finite_sharpe(test_portfolio.stats())

        # Holding benchmark
        try:
            close_col = to_ohlc(test_data)["close"]
            hold_portfolio = vbt.Portfolio.from_holding(close_col, freq=frequency_string)
            hold_sharpe = _finite_sharpe(hold_portfolio.stats())
        except Exception:
            hold_sharpe = 0.0

        train_index = data_index(train_data)
        test_index = data_index(test_data)
        windows.append(
            {
                "window": window_idx + 1,
                "train_start": str(train_index[0]),
                "train_end": str(train_index[-1]),
                "test_start": str(test_index[0]),
                "test_end": str(test_index[-1]),
                "best_params": best_params,
                "train_sharpe": train_sharpe,
                "test_sharpe": test_sharpe,
                "hold_sharpe": hold_sharpe,
            }
        )

    if not windows:
        raise ValueError("Insufficient data to complete any walk-forward window.")

    test_sharpes = [w["test_sharpe"] for w in windows]
    hold_sharpes = [w["hold_sharpe"] for w in windows]

    return {
        "windows": windows,
        "avg_test_sharpe": float(np.mean(test_sharpes)),
        "avg_hold_sharpe": float(np.mean(hold_sharpes)),
        "parameter_stability": calculate_stability(windows),
        "frequency": frequency_string,
        "summary": f"Completed {len(windows)} windows, avg test Sharpe: {np.mean(test_sharpes):.3f}",
    }


def simple_walkforward(strategy_context: Any, data: Any) -> Dict[str, Any]:
    """Simple 80/20 train/test split without optimization."""
    strategy_name = getattr(strategy_context, "name", str(strategy_context))
    strategy_parameters = getattr(strategy_context, "parameters", None)

    total_bars = data_length(data)
    split_point = int(total_bars * SIMPLE_WALKFORWARD_TRAIN_RATIO)
    train_data = slice_data(data, 0, split_point)
    test_data = slice_data(data, split_point, total_bars)

    train_portfolio = create_portfolio(strategy_name, train_data, strategy_parameters)
    test_portfolio = create_portfolio(strategy_name, test_data, strategy_parameters)

    train_sharpe = _finite_sharpe(train_portfolio.stats())
    test_sharpe = _finite_sharpe(test_portfolio.stats())

    return {
        "windows": [
            {
                "window": 1,
                "train_sharpe": train_sharpe,
                "test_sharpe": test_sharpe,
            }
        ],
        "avg_test_sharpe": test_sharpe,
        "parameter_stability": "no_optimization",
        "summary": "Simple train/test split without optimization",
    }
