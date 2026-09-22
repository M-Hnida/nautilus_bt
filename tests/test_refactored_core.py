#!/usr/bin/env python3
"""
Unit tests for refactored VectorFlow core modules.
"""

import pandas as pd

from vectorflow.core.paths import PROJECT_ROOT, CONFIG_DIRECTORY, get_config_path
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.portfolio_builder import get_available_strategies, get_default_parameters, get_optimization_grid
from vectorflow.validation.walk_forward import infer_bars_per_day_and_freq


def test_paths_resolution():
    assert PROJECT_ROOT.is_dir()
    assert CONFIG_DIRECTORY.is_dir()
    assert (PROJECT_ROOT / "vectorflow").is_dir()

    # Verify adaptive_trend_reversion config path resolves
    config_path = get_config_path("adaptive_trend_reversion")
    assert config_path.is_file()


def test_config_manager_loading():
    config = load_strategy_config("adaptive_trend_reversion")
    assert "parameters" in config
    assert "optimization_grid" in config
    assert config["parameters"]["gross_exposure"] == 0.30
    assert config["parameters"]["kalman_q_ratio"] == 0.05


def test_portfolio_builder_registry():
    strategies = get_available_strategies()
    assert "prop_firm_multi_factor" in strategies
    assert "adaptive_trend_reversion" in strategies

    default_params = get_default_parameters("adaptive_trend_reversion")
    assert default_params["gross_exposure"] == 0.30

    opt_grid = get_optimization_grid("adaptive_trend_reversion")
    assert "kalman_q_ratio" in opt_grid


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
