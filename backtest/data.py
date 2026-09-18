#!/usr/bin/env python3
"""
Backtest Data Loading Module
============================
Reusable, generic data loading for VectorFlow strategy backtests.
Loads multi-asset panels or single-asset frames with standardized datetime indexes.
"""

from datetime import timedelta
from typing import Any, Dict, List, Optional, Union
import pandas as pd

from vectorflow.core.binance_client import build_hourly_frame, make_synthetic_data
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_ohlc_csv, symbol_from_path
from vectorflow.core.paths import DATA_DIRECTORY, get_data_path

TIME_RANGE_DAYS: Dict[str, int] = {
    "3m": 90,
    "6m": 180,
    "1y": 365,
    "2y": 730,
}


def load_universe_data(
    strategy_name: str,
    time_range: Optional[str] = None,
    use_demo_data: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Load data required for backtesting a strategy.

    Parameters:
        strategy_name: Registered strategy name.
        time_range: Optional time range string ('3m', '6m', '1y', '2y').
        use_demo_data: If True, generates synthetic BTC data.
        config: Optional pre-loaded strategy configuration dictionary.

    Returns:
        Union[pd.DataFrame, Dict[str, pd.DataFrame]]: Single OHLC frame or multi-asset panel.
    """
    if use_demo_data:
        px, funding = make_synthetic_data()
        return build_hourly_frame(px, funding)

    if config is None:
        try:
            config = load_strategy_config(strategy_name) or {}
        except FileNotFoundError:
            config = {}

    csv_paths = config.get("csv_path", [])
    if not csv_paths:
        csv_paths = config.get("parameters", {}).get("csv_path", [])
    if not csv_paths and "data" in config and "path" in config["data"]:
        csv_paths = [config["data"]["path"]]

    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]

    if not csv_paths and DATA_DIRECTORY.exists():
        csv_paths = [str(f.name) for f in DATA_DIRECTORY.glob("*.csv")]

    if not csv_paths:
        raise ValueError(f"No CSV data files configured or found for strategy '{strategy_name}'.")

    loaded_frames: Dict[str, pd.DataFrame] = {}
    for csv_path in csv_paths:
        target_csv = get_data_path(csv_path)
        frame = load_ohlc_csv(target_csv)

        if time_range and time_range in TIME_RANGE_DAYS:
            days = TIME_RANGE_DAYS[time_range]
            end_timestamp = frame.index.max()
            start_timestamp = end_timestamp - timedelta(days=days)
            frame = frame[frame.index >= start_timestamp]

        symbol = symbol_from_path(target_csv)
        loaded_frames[symbol] = frame

    if len(loaded_frames) == 1:
        return next(iter(loaded_frames.values()))

    return loaded_frames
