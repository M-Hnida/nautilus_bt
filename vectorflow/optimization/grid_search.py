#!/usr/bin/env python3
"""
Parameter optimization using grid search.
Evaluates strategy performance across parameter grids and selects optimal configurations.
"""

from itertools import product
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import vectorbt as vbt

DEFAULT_MAX_COMBINATIONS = 500
SHARPE_RATIO_KEY = "Sharpe Ratio"
TOTAL_RETURN_KEY = "Total Return [%]"
MAX_DRAWDOWN_KEY = "Max Drawdown [%]"


def _expand_range(parameter_name: str, start: Any, end: Any, step: Any) -> List[Any]:
    """Expand an explicit {start, end, step} range into a list of values."""
    if step <= 0:
        raise ValueError(f"Step for '{parameter_name}' must be positive, got {step}")
    if start > end:
        raise ValueError(f"Start ({start}) must be <= end ({end}) for '{parameter_name}'")

    if isinstance(start, int) and isinstance(end, int) and isinstance(step, int):
        return list(range(start, end + 1, step))

    values = []
    current = start
    while current <= end + (step / 1000.0):
        values.append(round(current, 6))
        current += step
    return values


def expand_parameter_grid(parameter_grid: Dict[str, Any]) -> Dict[str, List[Any]]:
    """
    Expand a parameter grid into explicit lists of candidate values.

    Two unambiguous forms are supported:
      - Discrete values: a list/tuple is ALWAYS taken literally.
            {"flush_lookback_h": [12, 24, 48]}  ->  [12, 24, 48]
      - Range: a dict with start/end/step is expanded.
            {"signal_window": {"start": 30, "end": 100, "step": 10}}  ->  [30, 40, ..., 100]

    A bare scalar becomes a single-value list.
    """
    expanded_grid = {}

    for parameter_name, parameter_values in parameter_grid.items():
        if isinstance(parameter_values, dict):
            try:
                start = parameter_values["start"]
                end = parameter_values["end"]
                step = parameter_values["step"]
            except KeyError as missing:
                raise ValueError(
                    f"Range for '{parameter_name}' must define start/end/step; missing {missing}."
                ) from missing
            expanded_grid[parameter_name] = _expand_range(parameter_name, start, end, step)
        elif isinstance(parameter_values, (list, tuple)):
            expanded_grid[parameter_name] = list(parameter_values)
        else:
            expanded_grid[parameter_name] = [parameter_values]

    return expanded_grid


def extract_portfolio_metrics(portfolio: vbt.Portfolio) -> Dict[str, float]:
    """Extract key metrics from portfolio with safe finite float extraction."""
    stats = portfolio.stats()
    if stats is None:
        raise ValueError("Portfolio stats returned None.")

    def get_metric(metric_name: str, fallback: float = 0.0) -> float:
        if metric_name not in stats.index:
            return fallback
        raw_val = stats[metric_name]
        try:
            val = float(raw_val)
            return val if np.isfinite(val) else fallback
        except (ValueError, TypeError):
            return fallback

    return {
        "sharpe_ratio": get_metric(SHARPE_RATIO_KEY),
        "total_return": get_metric(TOTAL_RETURN_KEY),
        "max_drawdown": get_metric(MAX_DRAWDOWN_KEY),
    }


def _extract_stat(stats: Any, key: str) -> Optional[float]:
    """Extract a single finite float metric from a portfolio stats object.

    Returns None when the metric is absent or non-finite, so callers can treat
    it as a failed evaluation rather than a real score.
    """
    if stats is None or key not in stats.index:
        return None
    try:
        value = float(stats[key])
    except (ValueError, TypeError):
        return None
    return value if np.isfinite(value) else None


def run_optimization(
    strategy_name: str,
    data: Any,
    parameter_grid: Optional[Dict[str, Any]] = None,
    max_combinations: Optional[int] = DEFAULT_MAX_COMBINATIONS,
    objective: str = SHARPE_RATIO_KEY,
) -> Dict[str, Any]:
    """
    Run parameter optimization using grid search.

    Args:
        strategy_name: Name of registered strategy
        data: DataFrame or dict of DataFrames
        parameter_grid: Parameter grid override
        max_combinations: Maximum parameter combinations to test (default 500)
        objective: vbt stats metric to maximize, e.g. "Sharpe Ratio" (default),
            "Calmar Ratio", "Sortino Ratio", "Total Return [%]", "Profit Factor".
    """
    from vectorflow.core.portfolio_builder import (
        create_portfolio,
        get_default_parameters,
        get_optimization_grid,
    )

    if parameter_grid is None:
        parameter_grid = get_optimization_grid(strategy_name)

    if not parameter_grid:
        default_parameters = get_default_parameters(strategy_name)
        return {
            "best_params": default_parameters,
            "best_score": 0.0,
            "best_portfolio": None,
            "tested_combinations": 0,
            "objective": objective,
        }

    expanded_grid = expand_parameter_grid(parameter_grid)
    default_parameters = get_default_parameters(strategy_name)

    parameter_names = list(expanded_grid.keys())
    parameter_values = list(expanded_grid.values())
    combinations = list(product(*parameter_values))

    total_combinations = len(combinations)
    limit = min(total_combinations, max_combinations) if max_combinations else total_combinations

    best_score = -float("inf")
    best_parameters = default_parameters.copy() if default_parameters else {}
    best_portfolio = None

    success_count = 0
    failure_count = 0

    for combination in combinations[:limit]:
        test_parameters = best_parameters.copy()
        for name, value in zip(parameter_names, combination):
            test_parameters[name] = value

        try:
            portfolio = create_portfolio(strategy_name, data, test_parameters)
            score = _extract_stat(portfolio.stats(), objective)

            if score is not None:
                success_count += 1
                if score > best_score:
                    best_score = score
                    best_parameters = test_parameters.copy()
                    best_portfolio = portfolio
            else:
                failure_count += 1
        except Exception:
            failure_count += 1

    return {
        "best_params": best_parameters,
        "best_score": best_score if np.isfinite(best_score) else 0.0,
        "best_portfolio": best_portfolio,
        "tested_combinations": limit,
        "success_count": success_count,
        "failure_count": failure_count,
        "objective": objective,
    }


def get_strategy_return(strategy_name: str, data: Any, parameters: Dict[str, Any]) -> float:
    """Get total strategy return percentage."""
    from vectorflow.core.portfolio_builder import create_portfolio

    portfolio = create_portfolio(strategy_name, data, parameters)
    metrics = extract_portfolio_metrics(portfolio)
    return metrics.get("total_return", 0.0)


def analyze_optimization(portfolio: vbt.Portfolio, metric: str = "Calmar Ratio") -> Tuple[Any, pd.DataFrame]:
    """Rank a broadcast optimization portfolio by any vbt metric.

    Intended for a vbt Portfolio whose columns are a MultiIndex of parameter
    combinations (vbt's native parameter-broadcasting output). Flattens the
    parameter index into columns, computes the core metrics, and returns the
    best run plus the full ranking table. Pure function: it returns data and
    leaves formatting/printing to the caller.

    Args:
        portfolio: vbt Portfolio, typically from a broadcast parameter sweep.
        metric: stats column to maximize, e.g. "Calmar Ratio", "Sharpe Ratio",
            "Total Return [%]", "Sortino Ratio".

    Returns:
        (best_run, stats_df): the winning row and the full table with the
        parameters flattened into columns.
    """
    stats = pd.DataFrame(
        {
            "Total Return [%]": portfolio.total_return(),
            "Max Drawdown [%]": portfolio.max_drawdown(),
            "Sharpe Ratio": portfolio.sharpe_ratio(),
            "Calmar Ratio": portfolio.calmar_ratio(),
            "Sortino Ratio": portfolio.sortino_ratio(),
            "Win Rate [%]": portfolio.trades.win_rate(),
        }
    )

    # Flatten the parameter MultiIndex into ordinary columns.
    if isinstance(stats.index, pd.MultiIndex):
        stats = stats.reset_index()

    if metric not in stats.columns:
        raise ValueError(
            f"Objective metric '{metric}' not present. Available: {list(stats.columns)}"
        )

    best_run = stats.loc[stats[metric].idxmax()]
    return best_run, stats
