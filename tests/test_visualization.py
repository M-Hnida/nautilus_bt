#!/usr/bin/env python3
"""
Unit tests for connected trade line visualisations and Plotly/Matplotlib plotters.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from vectorflow.backtest.runner import BacktestRunner
from vectorflow.strategies.daily_multi_factor import create_portfolio
from vectorflow.visualization.indicators import PlotSettings, add_trade_signals
from vectorflow.visualization.plotters import _plot_single_portfolio


def test_plot_settings_defaults():
    settings = PlotSettings()
    assert settings.show_trade_threads is True
    assert settings.show_markers is True
    assert settings.tp_color == "#00E396"
    assert settings.sl_color == "#FF4560"


@pytest.fixture
def portfolio_with_trades():
    """Synthetic 3-asset panel run through daily_multi_factor.

    The demo dataset produces zero orders, so trade-marker tests need a book that
    actually trades instead of the demo run used by the layout tests.
    """
    dates = pd.date_range("2024-01-01", periods=100, freq="1D", tz="UTC")
    np.random.seed(42)
    data = {}
    for symbol in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        rets = np.random.normal(0.001, 0.03, size=len(dates))
        price = 100.0 * np.exp(np.cumsum(rets))
        data[symbol] = pd.DataFrame(
            {
                "open": price * 0.99,
                "high": price * 1.02,
                "low": price * 0.98,
                "close": price,
                "volume": np.random.uniform(1000, 5000, size=len(dates)),
                "funding": np.random.normal(0.0001, 0.0003, size=len(dates)),
            },
            index=dates,
        )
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
    return create_portfolio(data, params)


def test_add_trade_signals_traces(portfolio_with_trades):
    pf = portfolio_with_trades
    assert pf.trades.count() > 0

    fig = go.Figure()
    fig = add_trade_signals(pf, fig)
    trace_names = [t.name for t in fig.data if t.name is not None]

    assert any("Winning" in n for n in trace_names) or any("Losing" in n for n in trace_names)
    assert any("Entries" in n for n in trace_names)
    assert any("Exits" in n for n in trace_names)


def test_plot_single_portfolio_layout():
    runner = BacktestRunner("prop_firm_multi_factor", use_demo_data=True)
    res = runner.run()
    pf = res.portfolio

    fig = _plot_single_portfolio(pf, name="TestRun", strategy_name="TS_MOM")
    assert len(fig.data) >= 5

    trace_names = [t.name for t in fig.data if t.name is not None]
    assert any("Close" in n for n in trace_names)
    assert any("Equity" in n for n in trace_names)
    assert any("Drawdown" in n for n in trace_names)


def test_backtest_result_plot_save():
    runner = BacktestRunner("prop_firm_multi_factor", use_demo_data=True)
    res = runner.run()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = Path(tmpdir) / "test_trades.html"
        fig = res.plot(output_path=out_file)
        assert out_file.exists()
        assert out_file.stat().st_size > 1000
        assert isinstance(fig, go.Figure)
