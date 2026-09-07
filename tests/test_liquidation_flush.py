#!/usr/bin/env python3
"""
Unit tests for BTC Perpetual Liquidation-Flush Strategy and Data Client.
"""

import numpy as np
import pandas as pd
import pytest
import vectorbt as vbt

from vectorflow.core.binance_client import build_hourly_frame, make_synthetic_data
from vectorflow.core.portfolio_builder import create_portfolio
from vectorflow.strategies.liquidation_flush import (
    LiquidationFlushParameters,
    apply_cooldown_filter,
    calculate_fixed_holding_exits,
    generate_liquidation_flush_signals,
)


def test_synthetic_data_generation():
    px, funding = make_synthetic_data(number_of_hours=1000, seed=42)
    assert len(px) == 1000
    assert all(col in px.columns for col in ["open", "high", "low", "close", "volume"])
    assert "fundingRate" in funding.columns

    combined = build_hourly_frame(px, funding)
    assert len(combined) == 1000
    assert "funding" in combined.columns
    assert not combined["funding"].isna().any()


def test_cooldown_filter():
    # Array with signals at indices 0, 2, 5, 20
    raw_signals = np.zeros(30, dtype=bool)
    raw_signals[[0, 2, 5, 20]] = True

    # Cooldown of 10 bars
    filtered = apply_cooldown_filter(raw_signals, cooldown_bars=10)

    # 0 should fire, 2 and 5 should be blocked (< 10 bars from 0), 20 should fire (>= 10 bars)
    assert bool(filtered[0]) is True
    assert bool(filtered[2]) is False
    assert bool(filtered[5]) is False
    assert bool(filtered[20]) is True


def test_fixed_holding_exits():
    entries = np.zeros(20, dtype=bool)
    entries[2] = True

    # Holding 5 bars
    exits = calculate_fixed_holding_exits(entries, holding_bars=5)

    # Exit should trigger exactly at index 2 + 5 = 7
    assert bool(exits[7]) is True
    assert exits.sum() == 1


def test_liquidation_flush_strategy_execution():
    px, funding = make_synthetic_data(number_of_hours=5000, seed=7)
    df = build_hourly_frame(px, funding)

    params = {
        "flush_lookback_h": 48,
        "flush_pct": 0.05,
        "crowd_lookback_periods": 3,
        "crowd_funding_hi": 0.0001,
        "crowd_funding_lo": -0.0001,
        "decel_lookback_h": 6,
        "hold_h": 48,
        "cooldown_h": 24,
        "direction": "both",
    }

    portfolio = create_portfolio("liquidation_flush", df, params)
    assert isinstance(portfolio, vbt.Portfolio)
    assert hasattr(portfolio, "trades")

    stats = portfolio.stats()
    assert "Total Return [%]" in stats.index
    assert "Sharpe Ratio" in stats.index
