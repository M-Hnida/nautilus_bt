#!/usr/bin/env python3
"""
Unit Tests for Enhanced Strategies & Upgraded Plotter
=====================================================
Tests:
1. Supertrend Kalman Strategy & Components
2. Prop Firm Multi-Factor Strategy & Compliance Engine
3. Upgraded Plotter with TP/SL Lines and Trade Connector Threads
"""

import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go
import vectorbt as vbt

from vectorflow.strategies.supertrend_kalman import (
    compute_kalman_smoother,
    compute_average_true_range,
    compute_supertrend,
    create_portfolio as create_supertrend_portfolio,
)
from vectorflow.strategies.prop_firm_multi_factor import (
    create_portfolio as create_prop_firm_portfolio,
    evaluate_prop_firm_compliance,
)
from vectorflow.visualization.indicators import (
    PlotSettings,
    add_trade_signals,
    add_indicator,
)
from vectorflow.visualization.plotters import plot_portfolio_with_trades
from vectorflow.core.portfolio_builder import get_available_strategies, create_portfolio


@pytest.fixture
def sample_ohlcv_dataframe() -> pd.DataFrame:
    """Generate 100 bars of synthetic OHLCV data."""
    dates = pd.date_range("2024-01-01", periods=100, freq="1h", tz="UTC")
    np.random.seed(42)
    returns = np.random.normal(0.0005, 0.01, size=100)
    prices = 100.0 * np.exp(np.cumsum(returns))
    highs = prices * (1.0 + np.abs(np.random.normal(0, 0.005, size=100)))
    lows = prices * (1.0 - np.abs(np.random.normal(0, 0.005, size=100)))
    opens = (highs + lows) / 2.0
    volumes = np.random.uniform(100, 1000, size=100)
    fundings = np.random.normal(0.0001, 0.00005, size=100)

    return pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": prices,
        "volume": volumes,
        "funding": fundings,
    }, index=dates)


def test_kalman_smoother():
    prices = np.array([100.0, 105.0, 95.0, 110.0, 90.0, 100.0])
    smoothed = compute_kalman_smoother(prices, process_variance=1e-4, measure_variance=1.0)
    assert len(smoothed) == len(prices)
    # Smoothed series should have lower variance than raw noisy series
    assert np.var(smoothed) < np.var(prices)


def test_average_true_range(sample_ohlcv_dataframe):
    df = sample_ohlcv_dataframe
    atr = compute_average_true_range(df["high"], df["low"], df["close"], length=14)
    assert len(atr) == len(df)
    assert (atr >= 0.0).all()


def test_supertrend(sample_ohlcv_dataframe):
    df = sample_ohlcv_dataframe
    band, direction = compute_supertrend(df["high"], df["low"], df["close"], length=10, multiplier=3.0)
    assert len(band) == len(df)
    assert len(direction) == len(df)
    assert set(direction.unique()).issubset({-1, 1})


def test_supertrend_kalman_strategy_execution(sample_ohlcv_dataframe):
    portfolio = create_supertrend_portfolio(sample_ohlcv_dataframe, {"supertrend_length": 7, "max_consecutive_buys": 4})
    assert isinstance(portfolio, vbt.Portfolio)
    assert portfolio.trades.count() >= 0


def test_portfolio_builder_registry_contains_new_strategies():
    strategies = get_available_strategies()
    assert "supertrend_kalman" in strategies
    assert "prop_firm_multi_factor" in strategies


def test_prop_firm_multi_factor_compliance(sample_ohlcv_dataframe):
    """Verify that evaluate_prop_firm_compliance returns all required metrics including Sortino & PF."""
    df = sample_ohlcv_dataframe
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.iloc[10] = True
    exits.iloc[20] = True
    pf = vbt.Portfolio.from_signals(
        close=df["close"],
        entries=entries,
        exits=exits,
        init_cash=50000.0,
        freq="1h",
    )
    compliance = evaluate_prop_firm_compliance(pf, capital=50000.0)
    assert "is_compliant" in compliance
    assert "max_drawdown" in compliance
    assert "worst_single_day" in compliance
    assert "consistency_share_pct" in compliance
    assert "sortino_ratio" in compliance
    assert "trade_profit_factor" in compliance
    assert "daily_profit_factor" in compliance
    assert "win_rate" in compliance


def test_plot_settings_and_trade_signals(sample_ohlcv_dataframe):
    df = sample_ohlcv_dataframe
    # Generate simple buy/sell signals
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.iloc[10] = True
    exits.iloc[20] = True
    entries.iloc[40] = True
    exits.iloc[55] = True

    pf = vbt.Portfolio.from_signals(
        close=df["close"],
        entries=entries,
        exits=exits,
        init_cash=10000.0,
        freq="1h",
    )

    settings = PlotSettings(
        show_trade_threads=True,
        differentiate_trades=True,
        show_tp_sl=True,
        default_tp_stop=0.04,
        default_sl_stop=0.02,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["close"], name="Price"))
    fig = add_trade_signals(pf, fig, settings=settings)

    assert isinstance(fig, go.Figure)
    # Check that traces were added for trade threads and TP/SL
    trace_names = [trace.name for trace in fig.data if trace.name is not None]
    assert any("Trade #" in name for name in trace_names)
    assert any("TP" in name for name in trace_names)
    assert any("SL" in name for name in trace_names)


def test_plot_portfolio_with_trades_high_level(sample_ohlcv_dataframe):
    df = sample_ohlcv_dataframe
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.iloc[15] = True
    exits.iloc[30] = True

    pf = vbt.Portfolio.from_signals(
        close=df["close"],
        entries=entries,
        exits=exits,
        init_cash=10000.0,
        freq="1h",
    )

    indicators = {"SMA_20": df["close"].rolling(20).mean()}
    fig = plot_portfolio_with_trades(
        portfolio=pf,
        strategy_name="Test Strategy",
        indicators=indicators,
        default_tp_stop=0.05,
        default_sl_stop=0.02,
    )

    import plotly.basedatatypes
    assert isinstance(fig, (go.Figure, go.FigureWidget, plotly.basedatatypes.BaseFigure))
    trace_names = [trace.name for trace in fig.data if trace.name is not None]
    assert "SMA_20" in trace_names
