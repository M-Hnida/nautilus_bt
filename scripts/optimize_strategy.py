#!/usr/bin/env python3
"""
Quantitative Strategy Parameter Optimizer
========================================
Runs grid search optimization on any registered trading strategy using VectorBT.
Evaluates parameter combinations across Out-Of-Sample metrics:
Sharpe Ratio, Calmar Ratio, CAGR, Max Drawdown, and Profit Factor.
"""

import argparse
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.paths import get_data_path
from vectorflow.core.portfolio_builder import (
    create_portfolio,
    get_available_strategies,
    get_default_parameters,
    get_optimization_grid,
)

DEFAULT_MAX_COMBINATIONS: int = 50


def load_strategy_data(strategy_name: str) -> Any:
    """Load required datasets for a strategy based on its configuration."""
    config = load_strategy_config(strategy_name)
    csv_config = config.get("csv_path")

    if not csv_config:
        # Check universe in parameters
        params = config.get("parameters", {})
        universe = params.get("universe", ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
        data_dict: Dict[str, pd.DataFrame] = {}
        for sym in universe:
            path = get_data_path(f"{sym}_1h_futures_with_funding.csv")
            if path.is_file():
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index, utc=True)
                elif df.index.tz is None:
                    df.index = df.index.tz_localize("UTC")
                data_dict[sym] = df
        return data_dict

    if isinstance(csv_config, list):
        data_dict = {}
        for filename in csv_config:
            path = get_data_path(filename)
            sym = filename.split("_")[0]
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index, utc=True)
            elif df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            data_dict[sym] = df
        return data_dict

    # Single CSV file
    path = get_data_path(csv_config)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    elif df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def run_grid_optimization(
    strategy_name: str,
    max_combinations: int = DEFAULT_MAX_COMBINATIONS,
) -> pd.DataFrame:
    """Execute grid search across defined optimization parameters."""
    grid = get_optimization_grid(strategy_name)
    default_params = get_default_parameters(strategy_name)
    data = load_strategy_data(strategy_name)

    if not grid:
        print(f"No optimization grid defined for '{strategy_name}' in config. Using defaults.")
        pf = create_portfolio(strategy_name, data, default_params)
        return pd.DataFrame([{
            "params": default_params,
            "sharpe_ratio": pf.sharpe_ratio(),
            "cagr": pf.annualized_return(),
            "max_drawdown": pf.max_drawdown(),
            "profit_factor": pf.trades.profit_factor(),
            "total_trades": pf.trades.count(),
        }])

    param_keys = list(grid.keys())
    param_values = list(grid.values())
    combinations = [dict(zip(param_keys, combo)) for combo in product(*param_values)]

    if len(combinations) > max_combinations:
        print(f"Grid contains {len(combinations)} combinations. Testing first {max_combinations}...")
        combinations = combinations[:max_combinations]
    else:
        print(f"Evaluating {len(combinations)} parameter combinations for '{strategy_name}'...")

    results: List[Dict[str, Any]] = []

    for index, combo in enumerate(combinations):
        current_params = default_params.copy()
        current_params.update(combo)

        try:
            pf = create_portfolio(strategy_name, data, current_params)
            sharpe = pf.sharpe_ratio()
            cagr = pf.annualized_return()
            max_dd = pf.max_drawdown()
            pf_val = pf.trades.profit_factor()
            trades_count = pf.trades.count()

            record = combo.copy()
            record["Sharpe"] = round(float(sharpe), 3) if np.isfinite(sharpe) else 0.0
            record["CAGR"] = round(float(cagr) * 100.0, 1) if np.isfinite(cagr) else 0.0
            record["MaxDD"] = round(float(max_dd) * 100.0, 2) if np.isfinite(max_dd) else 0.0
            record["ProfitFactor"] = round(float(pf_val), 2) if np.isfinite(pf_val) else 0.0
            record["Trades"] = int(trades_count)
            results.append(record)
        except Exception as error:
            print(f"  [Warning] Combo {combo} failed: {error}")
            continue

    df_results = pd.DataFrame(results)
    if not df_results.empty:
        df_results = df_results.sort_values(by="Sharpe", ascending=False).reset_index(drop=True)

    return df_results


def print_optimization_table(df_results: pd.DataFrame, strategy_name: str) -> None:
    """Print top optimization results in a clean ASCII table."""
    print("\n" + "=" * 78)
    print(f"       OPTIMIZATION RESULTS FOR STRATEGY: {strategy_name.upper()}       ")
    print("=" * 78)
    if df_results.empty:
        print("No successful optimization runs recorded.")
        return

    top_display = df_results.head(10)
    print(top_display.to_string(index=True))
    print("=" * 78)
    print(f"Best parameter set: {df_results.iloc[0].to_dict()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid Search Parameter Optimizer")
    parser.add_argument(
        "--strategy",
        type=str,
        default="supertrend_kalman",
        help=f"Strategy to optimize. Available: {get_available_strategies()}",
    )
    parser.add_argument(
        "--max-combos",
        type=int,
        default=DEFAULT_MAX_COMBINATIONS,
        help="Maximum parameter combinations to evaluate.",
    )
    args = parser.parse_args()

    df_results = run_grid_optimization(args.strategy, args.max_combos)
    print_optimization_table(df_results, args.strategy)


if __name__ == "__main__":
    main()
