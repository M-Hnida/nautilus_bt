#!/usr/bin/env python3
"""
Unit tests for the unified backtest package and Strategy Registry.
"""

import pytest
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.backtest import (
    BacktestRunner,
    calculate_performance_metrics,
    evaluate_prop_firm_barriers,
    get_strategy,
    list_strategies,
    register_strategy,
    STRATEGIES,
)


def test_strategy_registry_listing():
    """Verify registry enumerates all core strategies."""
    strategies = list_strategies()
    assert "residual_fip_multi_factor" in strategies
    assert "daily_multi_factor" in strategies
    assert "adaptive_trend_reversion" in strategies
    assert len(strategies) >= 4


def test_strategy_registry_get_strategy():
    """Verify get_strategy retrieves valid callables and errors on invalid names."""
    func = get_strategy("residual_fip_multi_factor")
    assert callable(func)

    with pytest.raises(KeyError):
        get_strategy("non_existent_strategy_xyz")


def test_strategy_registry_custom_register():
    """Verify custom strategies can be dynamically added to registry."""
    def dummy_strategy(data, params=None):
        close = data["close"] if isinstance(data, pd.DataFrame) else next(iter(data.values()))["close"]
        return vbt.Portfolio.from_holding(close, init_cash=10000.0)

    register_strategy("test_dummy", dummy_strategy)
    assert "test_dummy" in list_strategies()
    retrieved = get_strategy("test_dummy")
    assert retrieved is dummy_strategy
    # Clean up
    del STRATEGIES["test_dummy"]


def test_backtest_metrics_calculation():
    """Verify performance metrics calculation on a simple VectorBT portfolio."""
    dates = pd.date_range("2024-01-01", periods=100, freq="1D", tz="UTC")
    price = pd.Series(100.0 * np.exp(np.linspace(0, 0.10, 100)), index=dates)
    portfolio = vbt.Portfolio.from_holding(price, init_cash=25000.0)

    metrics = calculate_performance_metrics(portfolio)
    assert "total_return_pct" in metrics
    assert "sharpe_ratio" in metrics
    assert "max_drawdown_pct" in metrics
    assert metrics["total_return_pct"] > 0.0


def test_prop_firm_barrier_evaluation_pass():
    """Verify prop firm evaluation passes on an upward trending equity curve."""
    dates = pd.date_range("2024-01-01", periods=50, freq="1D", tz="UTC")
    # Equity rises smoothly from $25,000 to $28,000 (+12%) without any drawdowns
    equity = pd.Series(np.linspace(25000.0, 28000.0, 50), index=dates)

    # Mock portfolio with custom value()
    class MockPortfolio:
        def value(self):
            return equity

    result = evaluate_prop_firm_barriers(
        portfolio=MockPortfolio(),  # type: ignore
        initial_capital=25000.0,
        static_floor=23500.0,
        daily_loss_limit_pct=0.03,
        target_profit_pct=0.10,
    )

    assert result["status"] == "PASSED"
    assert result["target_hit"] is True
    assert result["floor_breached"] is False
    assert result["daily_loss_breached"] is False
    assert result["days_to_target"] is not None


def test_prop_firm_barrier_evaluation_disqualified_floor():
    """Verify prop firm evaluation disqualifies on static floor breach."""
    dates = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
    # Equity drops below $23,500
    equity = pd.Series([25000.0, 24500.0, 24000.0, 23400.0, 23000.0, 23500.0, 24000.0, 25000.0, 26000.0, 28000.0], index=dates)

    class MockPortfolio:
        def value(self):
            return equity

    result = evaluate_prop_firm_barriers(
        portfolio=MockPortfolio(),  # type: ignore
        initial_capital=25000.0,
        static_floor=23500.0,
        daily_loss_limit_pct=0.03,
        target_profit_pct=0.10,
    )

    assert result["status"] == "DISQUALIFIED"
    assert result["floor_breached"] is True
    assert result["floor_breach_count"] > 0


def test_prop_firm_barrier_evaluation_disqualified_daily_loss():
    """Verify prop firm evaluation disqualifies on single day > 3% drop."""
    dates = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
    # Single day drops from 25000 to 24000 (-4.0%)
    equity = pd.Series([25000.0, 24000.0, 24200.0, 24500.0, 25000.0, 25500.0, 26000.0, 26500.0, 27000.0, 27600.0], index=dates)

    class MockPortfolio:
        def value(self):
            return equity

    result = evaluate_prop_firm_barriers(
        portfolio=MockPortfolio(),  # type: ignore
        initial_capital=25000.0,
        static_floor=23500.0,
        daily_loss_limit_pct=0.03,
        target_profit_pct=0.10,
    )

    assert result["status"] == "DISQUALIFIED"
    assert result["daily_loss_breached"] is True
    assert result["worst_daily_drawdown_pct"] <= -3.0


def test_backtest_runner_demo_execution():
    """Verify BacktestRunner executes end-to-end with demo data."""
    runner = BacktestRunner(strategy_name="prop_firm_multi_factor", use_demo_data=True)
    res = runner.run()
    assert res.strategy_name == "prop_firm_multi_factor"
    assert res.portfolio is not None
    assert "sharpe_ratio" in res.metrics


def test_registered_configs_execute_their_declared_strategy():
    """Each registered config declares itself and must resolve to its own strategy."""
    for name in (
        "adaptive_trend_reversion",
        "daily_multi_factor",
        "prop_firm_multi_factor",
        "residual_fip_multi_factor",
    ):
        runner = BacktestRunner(strategy_name=name, use_demo_data=True)
        assert runner.strategy_function is get_strategy(name), name


def test_config_declared_strategy_is_honoured():
    """A config file name is a *configuration* identity; `strategy:` decides execution.

    `config/propr_classic_1step.yaml` declares `strategy: prop_firm_multi_factor`, so it must
    execute that strategy even though no `propr_classic_1step` strategy is registered. Without
    this rule the config is unrunnable through the canonical CLI and needs a bespoke script.
    """
    runner = BacktestRunner(strategy_name="propr_classic_1step", use_demo_data=True)
    assert runner.strategy_function is get_strategy("prop_firm_multi_factor")


def test_unregistered_declared_strategy_fails_closed():
    """A declared-but-unregistered strategy must error, never silently fall back to the file name.

    A silent fallback could execute a different strategy than the config declares.
    """
    from vectorflow.core.paths import CONFIG_DIRECTORY

    config_path = CONFIG_DIRECTORY / "__test_bogus_binding.yaml"
    config_path.write_text("strategy: no_such_registered_strategy\nparameters: {}\n", encoding="utf-8")
    try:
        with pytest.raises(KeyError, match="no_such_registered_strategy"):
            BacktestRunner(strategy_name="__test_bogus_binding")
    finally:
        config_path.unlink()
