#!/usr/bin/env python3
"""
Unit Tests for Strategy Layer & Runner Wiring
=============================================
Verifies strategy signatures, runner execution kwargs forwarding,
and schema validation fail-closed behavior for enhancement parameters.
"""

from __future__ import annotations
import inspect
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from vectorflow.backtest.runner import BacktestRunner
from vectorflow.strategies import residual_fip_multi_factor, prop_firm_multi_factor
from vectorflow.strategies.prop_firm_multi_factor import evaluate_prop_firm_compliance
from vectorflow.utils.config_validator import StrategyConfigSchema, validate_strategy_config


def test_residual_fip_accepts_hourly_data_signature():
    sig = inspect.signature(residual_fip_multi_factor.create_portfolio)
    assert "hourly_data" in sig.parameters
    assert "use_intraday_barriers" in sig.parameters


def test_prop_firm_accepts_hourly_data_signature():
    sig = inspect.signature(prop_firm_multi_factor.create_portfolio)
    assert "hourly_data" in sig.parameters
    assert "use_intraday_barriers" in sig.parameters


def test_prop_compliance_uses_static_floor_not_peak_to_trough_drawdown():
    """A gradual pullback can exceed 6% peak-to-trough while staying above Propr's floor."""
    equity = pd.Series(
        [25000.0, 27000.0, 26400.0, 25800.0, 25200.0, 26000.0],
        index=pd.date_range("2026-01-01", periods=6, freq="D"),
    )

    class Trades:
        def profit_factor(self):
            return 1.2

        def win_rate(self):
            return 0.5

    portfolio = SimpleNamespace(
        value=lambda: equity,
        max_drawdown=lambda: -0.0666666667,
        sharpe_ratio=lambda: 1.0,
        sortino_ratio=lambda: 1.0,
        calmar_ratio=lambda: 1.0,
        annualized_return=lambda: 0.05,
        total_return=lambda: 0.04,
        trades=Trades(),
    )

    result = evaluate_prop_firm_compliance(
        portfolio,
        capital=25000.0,
        max_drawdown_limit=0.06,
        daily_loss_limit=0.03,
        consistency_limit=None,
    )

    assert result["drawdown_measure"] == "static_floor"
    assert result["static_floor"] == pytest.approx(23500.0)
    assert result["peak_to_trough_drawdown"] == pytest.approx(-0.0666666667)
    assert result["max_drawdown"] == pytest.approx(0.0)
    assert result["max_drawdown_pass"] is True
    assert result["worst_single_day_pass"] is True
    assert result["is_compliant"] is True


def test_runner_forwards_hourly_data_when_djr_requested():
    runner = BacktestRunner("residual_fip_multi_factor", use_demo_data=True)
    runner.data = {"BTCUSDT": None}  # mock data handle

    # With use_downside_jump_filter = True
    kwargs = runner._execution_kwargs({"use_downside_jump_filter": True})
    assert "hourly_data" in kwargs
    assert kwargs["hourly_data"] == runner.data


def test_config_validator_fails_closed_on_invalid_enhancement_params():
    # Invalid terminal_taper_threshold_pct (> 0.10)
    with pytest.raises(ValueError, match="terminal_taper_threshold_pct"):
        StrategyConfigSchema(parameters={"terminal_taper_threshold_pct": 0.25})

    # Invalid expected_win_return_pct (<= 0)
    with pytest.raises(ValueError, match="expected_win_return_pct"):
        StrategyConfigSchema(parameters={"expected_win_return_pct": -0.05})

    # Invalid terminal_gear_floor (< 0)
    with pytest.raises(ValueError, match="terminal_gear_floor"):
        StrategyConfigSchema(parameters={"terminal_gear_floor": -0.01})

    # Invalid djr_threshold (< 0.50)
    with pytest.raises(ValueError, match="djr_threshold"):
        StrategyConfigSchema(parameters={"djr_threshold": 0.40})

    # Invalid djr_min_scale (< 0.10)
    with pytest.raises(ValueError, match="djr_min_scale"):
        StrategyConfigSchema(parameters={"djr_min_scale": 0.05})

    # Valid parameters pass cleanly
    valid = StrategyConfigSchema(
        parameters={
            "terminal_taper_threshold_pct": 0.015,
            "expected_win_return_pct": 0.015,
            "terminal_gear_floor": 0.0,
            "djr_threshold": 0.65,
            "djr_min_scale": 0.50,
        }
    )
    assert valid.parameters["terminal_gear_floor"] == 0.0
