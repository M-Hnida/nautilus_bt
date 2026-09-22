#!/usr/bin/env python3
"""
Unit Tests for Strategy Layer & Runner Wiring
=============================================
Verifies strategy signatures, runner execution kwargs forwarding,
and schema validation fail-closed behavior for enhancement parameters.
"""

from __future__ import annotations
import inspect
import pytest
from pydantic import ValidationError

from vectorflow.backtest.runner import BacktestRunner
from vectorflow.strategies import residual_fip_multi_factor, prop_firm_multi_factor
from vectorflow.utils.config_validator import StrategyConfigSchema, validate_strategy_config


def test_residual_fip_accepts_hourly_data_signature():
    sig = inspect.signature(residual_fip_multi_factor.create_portfolio)
    assert "hourly_data" in sig.parameters
    assert "use_intraday_barriers" in sig.parameters


def test_prop_firm_accepts_hourly_data_signature():
    sig = inspect.signature(prop_firm_multi_factor.create_portfolio)
    assert "hourly_data" in sig.parameters
    assert "use_intraday_barriers" in sig.parameters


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
