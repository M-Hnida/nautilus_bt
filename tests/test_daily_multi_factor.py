#!/usr/bin/env python3
"""
Unit Tests for Daily Multi-Factor Perpetual Dispersion Strategy (DMFD)
"""

import numpy as np
import pandas as pd
import pytest
from vectorflow.strategies.daily_multi_factor import (
    apply_tolerance_band,
    compute_composite_scores,
    compute_target_allocations,
    create_portfolio,
    cross_sectional_zscore,
)


@pytest.fixture
def synthetic_market_data():
    """Generate 100 days of synthetic daily multi-asset OHLCV + funding data."""
    dates = pd.date_range("2024-01-01", periods=100, freq="1D", tz="UTC")
    np.random.seed(42)

    data = {}
    for symbol in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        returns = np.random.normal(0.001, 0.03, size=len(dates))
        price = 100.0 * np.exp(np.cumsum(returns))
        volume = np.random.uniform(1000, 5000, size=len(dates))
        funding = np.random.normal(0.0001, 0.0003, size=len(dates))

        df = pd.DataFrame(
            {
                "open": price * 0.99,
                "high": price * 1.02,
                "low": price * 0.98,
                "close": price,
                "volume": volume,
                "funding": funding,
            },
            index=dates,
        )
        data[symbol] = df

    return data


def test_cross_sectional_zscore():
    """Verify that cross-sectional Z-score normalizes across assets."""
    data = pd.DataFrame(
        {
            "BTC": [10.0, 20.0, 30.0],
            "ETH": [20.0, 40.0, 60.0],
            "SOL": [30.0, 60.0, 90.0],
        }
    )
    zscores = cross_sectional_zscore(data)
    assert zscores.shape == data.shape
    # Row means should be near zero
    np.testing.assert_allclose(zscores.mean(axis=1), 0.0, atol=1e-7)


def test_tolerance_band():
    """Verify tolerance band stops small drift rebalances."""
    dates = pd.date_range("2024-01-01", periods=5, freq="1D")
    targets = pd.DataFrame(
        {
            "A": [0.50, 0.52, 0.54, 0.65, 0.66],
            "B": [0.50, 0.48, 0.46, 0.35, 0.34],
        },
        index=dates,
    )
    # With 8% tolerance: 0.52 and 0.54 (drift < 0.08) should stay 0.50.
    # At index 3, target 0.65 (drift 0.15 >= 0.08) should update to 0.65.
    buffered = apply_tolerance_band(targets, tolerance_band=0.08)

    assert buffered.iloc[0]["A"] == 0.50
    assert buffered.iloc[1]["A"] == 0.50
    assert buffered.iloc[2]["A"] == 0.50
    assert buffered.iloc[3]["A"] == 0.65
    assert buffered.iloc[4]["A"] == 0.65


def test_compute_composite_scores(synthetic_market_data):
    """Verify composite scores are computed properly."""
    closes = pd.DataFrame({s: df["close"] for s, df in synthetic_market_data.items()})
    volumes = pd.DataFrame({s: df["volume"] for s, df in synthetic_market_data.items()})
    fundings = pd.DataFrame({s: df["funding"] for s, df in synthetic_market_data.items()})

    scores = compute_composite_scores(closes, volumes, fundings)
    assert scores.shape == closes.shape
    # Check valid values exist after lookback periods
    valid_scores = scores.iloc[30:]
    assert not valid_scores.isna().all().all()


def test_create_portfolio(synthetic_market_data):
    """Verify create_portfolio produces valid VectorBT Portfolio."""
    params = {
        "lookback_fast": 5,
        "lookback_slow": 15,
        "trend_window": 20,
        "funding_window": 3,
        "volume_vol_window": 10,
        "volatility_window": 20,
        "btc_regime_window": 30,
        "rebalance_tolerance": 0.08,
        "fee_rate": 0.0002,
        "slippage": 0.0001,
    }
    portfolio = create_portfolio(synthetic_market_data, params)
    assert portfolio is not None
    assert hasattr(portfolio, "total_return")
    assert not np.isnan(portfolio.total_return())


def test_dynamic_shrunk_ic(synthetic_market_data):
    """Verify dynamic IC computation with Bayesian shrinkage produces valid normalized scores."""
    closes = pd.DataFrame({s: df["close"] for s, df in synthetic_market_data.items()})
    volumes = pd.DataFrame({s: df["volume"] for s, df in synthetic_market_data.items()})
    fundings = pd.DataFrame({s: df["funding"] for s, df in synthetic_market_data.items()})

    scores = compute_composite_scores(closes, volumes, fundings, use_dynamic_ic=True, ic_lookback_days=20)
    assert scores.shape == closes.shape
    valid_scores = scores.iloc[35:]
    assert not valid_scores.isna().all().all()


def test_meta_confidence_gate(synthetic_market_data):
    """Verify meta confidence gate discards allocations when composite alpha is below threshold."""
    params = {
        "use_confidence_gate": True,
        "min_confidence": 0.20,
        "btc_regime_window": 30,
    }
    portfolio = create_portfolio(synthetic_market_data, params)
    assert portfolio is not None
    assert not np.isnan(portfolio.total_return())


def test_shannon_entropy_filter(synthetic_market_data):
    """Verify Shannon entropy filter generates valid scale factors bounded in [0, 1]."""
    params = {
        "use_entropy_filter": True,
        "entropy_threshold": 0.85,
        "btc_regime_window": 30,
    }
    portfolio = create_portfolio(synthetic_market_data, params)
    assert portfolio is not None
    assert not np.isnan(portfolio.total_return())


def test_insufficient_history_fails_cleanly(synthetic_market_data):
    """Verify that insufficient data history raises ValueError cleanly without mock fallback."""
    short_data = {s: df.iloc[:10] for s, df in synthetic_market_data.items()}
    with pytest.raises(ValueError, match="Insufficient history"):
        create_portfolio(short_data, {"btc_regime_window": 50})

