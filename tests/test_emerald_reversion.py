#!/usr/bin/env python3
"""
Unit tests for Emerald 2025 Market-Neutral Reversion Strategy.
"""

import pytest
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.strategies.emerald_reversion import (
    compute_emerald_reversion_weights,
    create_portfolio,
    DEFAULT_PARAMETERS,
)
from hyperbot.strategies.emerald_reversion import (
    EmeraldReversionConfig,
    EmeraldReversionStrategy,
)


@pytest.fixture
def sample_market_data():
    dates = pd.date_range("2025-01-01", periods=120, freq="1D")
    rng = np.random.default_rng(42)
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "LINKUSDT", "NEARUSDT"]
    
    closes_dict = {}
    # Make BTC downtrending initially to test bear regime
    btc_drift = np.linspace(0.0, -0.20, 120)
    for sym in symbols:
        drift = btc_drift if sym == "BTCUSDT" else btc_drift + rng.normal(0, 0.05, 120)
        p = 100.0 * np.exp(drift + np.cumsum(rng.normal(0.0, 0.015, size=120)))
        closes_dict[sym] = p
        
    return pd.DataFrame(closes_dict, index=dates)


def test_emerald_weights_structure_and_shape(sample_market_data):
    closes = sample_market_data
    weights = compute_emerald_reversion_weights(
        closes=closes,
        lookback_days=3,
        pairs_count=2,
        gross_gear=0.40,
        deadband=0.04,
        macro_sma_window=30,
        enable_challenge_lockin=False,
    )
    
    assert weights.shape == closes.shape
    assert isinstance(weights, pd.DataFrame)
    assert np.all(np.isfinite(weights.values))


def test_emerald_dollar_neutrality_in_bear_regime(sample_market_data):
    closes = sample_market_data
    weights = compute_emerald_reversion_weights(
        closes=closes,
        lookback_days=3,
        pairs_count=2,
        gross_gear=0.40,
        deadband=0.0,
        macro_sma_window=30,
        enable_challenge_lockin=False,
    )
    
    # In bear regime bars with non-zero weights, check dollar neutrality: sum(longs) == abs(sum(shorts))
    active_rows = weights[weights.abs().sum(axis=1) > 0.01]
    assert len(active_rows) > 0
    
    for idx, row in active_rows.iterrows():
        pos_sum = row[row > 0].sum()
        neg_sum = row[row < 0].sum()
        # Net market exposure should be near 0.0
        assert abs(pos_sum + neg_sum) < 1e-4
        # Gross exposure should not exceed gear cap + tolerance
        assert abs(pos_sum) <= 0.2001
        assert abs(neg_sum) <= 0.2001


def test_emerald_bull_regime_cash_idle():
    dates = pd.date_range("2025-01-01", periods=100, freq="1D")
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT"]
    # Strong upward trend: BTC strictly above 30 SMA
    closes_dict = {
        sym: pd.Series(100.0 * np.exp(np.linspace(0.0, 0.5, 100)), index=dates)
        for sym in symbols
    }
    closes = pd.DataFrame(closes_dict)
    
    weights = compute_emerald_reversion_weights(
        closes=closes,
        lookback_days=3,
        pairs_count=1,
        gross_gear=0.40,
        macro_sma_window=20,
        enable_challenge_lockin=False,
    )
    
    # After warmup, all weights should be 0.0 (100% Cash in Bull)
    post_warmup = weights.iloc[30:]
    assert np.all(post_warmup.values == 0.0)


def test_emerald_deadband_reduces_turnover(sample_market_data):
    closes = sample_market_data
    w_no_deadband = compute_emerald_reversion_weights(
        closes=closes, deadband=0.0, macro_sma_window=30, enable_challenge_lockin=False
    )
    w_with_deadband = compute_emerald_reversion_weights(
        closes=closes, deadband=0.06, macro_sma_window=30, enable_challenge_lockin=False
    )
    
    turnover_no = np.sum(np.abs(w_no_deadband.diff().fillna(0.0).values))
    turnover_with = np.sum(np.abs(w_with_deadband.diff().fillna(0.0).values))
    
    assert turnover_with < turnover_no


def test_emerald_create_portfolio_vbt(sample_market_data):
    closes = sample_market_data
    pf = create_portfolio(
        data=closes,
        params={"macro_sma_window": 30, "enable_challenge_lockin": False},
    )
    
    assert isinstance(pf, vbt.Portfolio)
    assert pf.init_cash == DEFAULT_PARAMETERS["initial_cash"]
    assert np.isfinite(pf.final_value())


def test_hyperbot_nautilus_strategy_config():
    config = EmeraldReversionConfig(
        instrument_ids=("BTCUSDT-PERP.BYBIT", "ETHUSDT-PERP.BYBIT"),
        venue="BYBIT",
        initial_capital=25000.0,
        static_floor=23500.0,
        target_profit_halt=27500.0,
        gross_gear=0.40,
    )
    strategy = EmeraldReversionStrategy(config)
    assert strategy.cfg.initial_capital == 25000.0
    assert strategy.cfg.gross_gear == 0.40
    assert len(strategy._target_instruments) == 2
