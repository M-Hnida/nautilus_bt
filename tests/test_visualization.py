#!/usr/bin/env python3
"""
Unit tests for connected trade line visualisations and Plotly/Matplotlib plotters.
"""

import tempfile
from pathlib import Path
import pytest
import plotly.graph_objects as go
import vectorbt as vbt

from backtest.runner import BacktestRunner, BacktestResult
from vectorflow.visualization.indicators import PlotSettings, add_trade_signals
from vectorflow.visualization.plotters import _plot_single_portfolio, plot_portfolio_with_trades


def test_plot_settings_defaults():
    settings = PlotSettings()
    assert settings.show_trade_threads is True
    assert settings.show_markers is True
    assert settings.tp_color == "#00E396"
    assert settings.sl_color == "#FF4560"


def test_add_trade_signals_traces():
    runner = BacktestRunner("ts_momentum", use_demo_data=True)
    res = runner.run()
    pf = res.portfolio

    fig = go.Figure()
    fig = add_trade_signals(pf, fig)
    trace_names = [t.name for t in fig.data if t.name is not None]

    assert any("Winning Trades" in n for n in trace_names) or any("Losing Trades" in n for n in trace_names)
    assert any("Entries" in n for n in trace_names)
    assert any("Exits" in n for n in trace_names)


def test_plot_single_portfolio_layout():
    runner = BacktestRunner("ts_momentum", use_demo_data=True)
    res = runner.run()
    pf = res.portfolio

    fig = _plot_single_portfolio(pf, name="TestRun", strategy_name="TS_MOM")
    assert len(fig.data) >= 5

    trace_names = [t.name for t in fig.data if t.name is not None]
    assert any("Close" in n for n in trace_names)
    assert any("Equity" in n for n in trace_names)
    assert any("Drawdown" in n for n in trace_names)


def test_backtest_result_plot_save():
    runner = BacktestRunner("ts_momentum", use_demo_data=True)
    res = runner.run()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = Path(tmpdir) / "test_trades.html"
        fig = res.plot(output_path=out_file)
        assert out_file.exists()
        assert out_file.stat().st_size > 1000
        assert isinstance(fig, go.Figure)
