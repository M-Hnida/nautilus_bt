#!/usr/bin/env python3
"""
Unit tests for refactored VectorFlow core modules.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from vectorflow.core.paths import PROJECT_ROOT, CONFIG_DIRECTORY, DATA_DIRECTORY, get_config_path, get_data_path
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.portfolio_builder import get_available_strategies, get_default_parameters, get_optimization_grid
from vectorflow.validation.walk_forward import infer_bars_per_day_and_freq


def test_paths_resolution():
    assert PROJECT_ROOT.is_dir()
    assert CONFIG_DIRECTORY.is_dir()
    assert (PROJECT_ROOT / "vectorflow").is_dir()

    # Verify ts_momentum config path resolves
    config_path = get_config_path("ts_momentum")
    assert config_path.is_file()


def test_config_manager_loading():
    config = load_strategy_config("ts_momentum")
    assert "parameters" in config
    assert "optimization_grid" in config
    assert config["parameters"]["lookback_window"] == 720
    assert config["parameters"]["long_only"] is True


def test_portfolio_builder_registry():
    strategies = get_available_strategies()
    assert "prop_firm_multi_factor" in strategies
    assert "ts_momentum" in strategies

    default_params = get_default_parameters("ts_momentum")
    assert default_params["lookback_window"] == 720

    opt_grid = get_optimization_grid("ts_momentum")
    assert "lookback_window" in opt_grid


def test_infer_bars_per_day_and_freq():
    # 1-hour index
    hourly_index = pd.date_range("2024-01-01", periods=100, freq="1h", tz="UTC")
    bars_per_day, freq_str = infer_bars_per_day_and_freq(hourly_index)
    assert bars_per_day == 24
    assert freq_str == "1h"

    # Daily index
    daily_index = pd.date_range("2024-01-01", periods=100, freq="1d", tz="UTC")
    bars_per_day_d, freq_str_d = infer_bars_per_day_and_freq(daily_index)
    assert bars_per_day_d == 1
    assert freq_str_d == "1d"
