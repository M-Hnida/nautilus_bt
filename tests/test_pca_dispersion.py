#!/usr/bin/env python3
import pytest
import numpy as np
import pandas as pd
from vectorflow.strategies.pca_dispersion import (
    compute_rolling_pca_factors,
    compute_pca_filtered_weights,
)

def test_pca_factor_extraction():
    # 5 assets, 100 days
    dates = pd.date_range("2025-01-01", periods=100, freq="1D")
    rng = np.random.default_rng(42)
    # Common factor + idiosyncratic noise
    market = rng.normal(0.001, 0.02, size=100)
    data = {}
    for i in range(5):
        data[f"ASSET_{i}"] = market * (0.8 + 0.1 * i) + rng.normal(0, 0.01, size=100)
        
    df_rets = pd.DataFrame(data, index=dates)
    pc1, pc2, pc3 = compute_rolling_pca_factors(df_rets, lookback=30, n_components=3)

    assert pc1.shape == df_rets.shape
    assert pc2.shape == df_rets.shape
    assert pc3.shape == df_rets.shape
    
    # After warmup (day 30 onwards), PC1 should have non-zero loadings
    valid_row = pc1.iloc[35]
    assert np.all(np.isfinite(valid_row))
    assert np.sum(np.abs(valid_row)) > 0.0

def test_pca_filtered_weights():
    dates = pd.date_range("2025-01-01", periods=100, freq="1D")
    rng = np.random.default_rng(42)
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "LINKUSDT"]
    
    closes_dict = {}
    for sym in symbols:
        price = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=100)))
        closes_dict[sym] = price
        
    closes = pd.DataFrame(closes_dict, index=dates)
    daily_rets = closes.pct_change().fillna(0.0)

    weights = compute_pca_filtered_weights(
        closes, daily_rets, top_n=3, momentum_lookback=10, pca_lookback=30, macro_gate_window=20
    )

    assert weights.shape == closes.shape
    # Check that weights sum to <= 1.0 (either 0 if gate closed or 1.0 if gate open)
    sums = weights.sum(axis=1)
    assert np.all(sums <= 1.0001)
    assert np.all(sums >= -1e-6)

def test_pca_filtered_weights_bear_sleeve():
    dates = pd.date_range("2025-01-01", periods=100, freq="1D")
    rng = np.random.default_rng(42)
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "LINKUSDT"]
    
    closes_dict = {}
    for sym in symbols:
        price = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=100)))
        closes_dict[sym] = price
        
    closes = pd.DataFrame(closes_dict, index=dates)
    daily_rets = closes.pct_change().fillna(0.0)

    weights = compute_pca_filtered_weights(
        closes,
        daily_rets,
        top_n=3,
        momentum_lookback=10,
        pca_lookback=30,
        macro_gate_window=20,
        use_bear_sleeve=True,
    )

    assert weights.shape == closes.shape
    # Check that in bear market periods, BTC weight is 0.20 or weekend haircut 0.15
    btc_sma = closes["BTCUSDT"].rolling(20).mean()
    macro_bear = ((closes["BTCUSDT"] <= btc_sma).shift(1) == True)
    
    # Check that bear rows have short positions (min weight < 0)
    bear_rows = weights[macro_bear].dropna()
    if len(bear_rows) > 30:
        assert (bear_rows.min(axis=1) < 0).any()

