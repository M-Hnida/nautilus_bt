#!/usr/bin/env python3
"""
Unit tests for Propr CPPI Dispersion Strategy and Nautilus Integration
"""

import numpy as np
import pandas as pd
import pytest

from vectorflow.strategies.prop_firm_multi_factor import compute_propr_cppi_allocations
from hyperbot.strategies.propr_cppi_dispersion import (
    ProprCppiDispersionStrategy,
    ProprCppiStrategyConfig,
)


def test_compute_propr_cppi_allocations_structure():
    """Verify that pure allocation calculator returns valid scaled weights."""
    dates = pd.date_range(start="2024-01-01", periods=60, freq="1D", tz="UTC")
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    
    np.random.seed(42)
    closes = pd.DataFrame(
        100.0 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, size=(60, 3)), axis=0)),
        index=dates,
        columns=symbols,
    )
    volumes = pd.DataFrame(
        np.random.uniform(1000, 5000, size=(60, 3)),
        index=dates,
        columns=symbols,
    )
    fundings = pd.DataFrame(
        np.random.normal(0.0001, 0.0002, size=(60, 3)),
        index=dates,
        columns=symbols,
    )

    weights = compute_propr_cppi_allocations(
        closes=closes,
        volumes=volumes,
        fundings=fundings,
        current_equity=25000.0,
        static_floor=23500.0,
        cushion_multiplier=5.0,
        gear_cap=0.40,
        params={"top_assets_count": 2, "max_asset_weight": 0.30},
    )

    assert isinstance(weights, dict)
    assert set(weights.keys()) == set(symbols)
    # Total gross exposure should not exceed the gear cap of 0.40
    total_gross = sum(abs(w) for w in weights.values())
    assert total_gross <= 0.40001
    assert total_gross >= 0.0


def test_cppi_zero_leverage_at_floor():
    """Verify that allocations scale to 0.0 when equity touches or falls below static floor."""
    dates = pd.date_range(start="2024-01-01", periods=60, freq="1D", tz="UTC")
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    
    closes = pd.DataFrame(100.0, index=dates, columns=symbols)
    volumes = pd.DataFrame(1000.0, index=dates, columns=symbols)
    fundings = pd.DataFrame(0.0001, index=dates, columns=symbols)

    weights = compute_propr_cppi_allocations(
        closes=closes,
        volumes=volumes,
        fundings=fundings,
        current_equity=23500.0,  # Exactly at the $23,500 static floor
        static_floor=23500.0,
        cushion_multiplier=5.0,
        gear_cap=0.40,
    )

    # Cushion is zero -> Gear is zero -> Allocations are all 0.0
    for sym, w in weights.items():
        assert w == 0.0


def test_propr_cppi_strategy_config_instantiation():
    """Verify Nautilus strategy config and instantiation."""
    cfg = ProprCppiStrategyConfig(
        initial_capital=25000.0,
        static_floor=23500.0,
        cushion_multiplier=5.0,
        gear_cap=0.40,
        daily_loss_limit_bps=220,
    )
    assert cfg.initial_capital == 25000.0
    assert cfg.static_floor == 23500.0
    assert cfg.daily_loss_limit_bps == 220
    assert cfg.gear_cap == 0.40
