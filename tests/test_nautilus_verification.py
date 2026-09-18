#!/usr/bin/env python3
"""
Unit tests for NautilusTrader Native Verification Suite.
Tests performance metric calculation, block permutation testing,
chronological OOS evaluation, and institutional dashboard generation.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from hyperbot.strategies.pca_sprinter import DEFAULT_INITIAL_CAPITAL
from hyperbot.validation.verification import (
    calculate_performance_metrics,
    run_block_permutation_test,
    run_chronological_oos_evaluation,
    generate_verification_dashboard,
)


@pytest.fixture
def synthetic_equity_series() -> pd.Series:
    """Generate 100 days of synthetic daily equity with positive drift."""
    rng = np.random.default_rng(42)
    daily_rets = rng.normal(loc=0.001, scale=0.01, size=100)
    equity_values = DEFAULT_INITIAL_CAPITAL * np.cumprod(1.0 + daily_rets)
    dates = pd.date_range(start="2023-01-01", periods=100, freq="1D", tz="UTC")
    return pd.Series(equity_values, index=dates, name="equity")


def test_calculate_performance_metrics(synthetic_equity_series: pd.Series):
    """Verify standard risk and return metric calculations."""
    metrics = calculate_performance_metrics(synthetic_equity_series, initial_capital=DEFAULT_INITIAL_CAPITAL)
    assert metrics["initial_capital"] == DEFAULT_INITIAL_CAPITAL
    assert metrics["ending_equity"] == pytest.approx(synthetic_equity_series.iloc[-1])
    assert metrics["sharpe_ratio"] > 0.0
    assert 0.0 <= metrics["max_drawdown"] <= 1.0
    assert metrics["min_balance"] <= metrics["max_balance"]
    assert metrics["n_days"] == 100


def test_calculate_performance_metrics_empty_fails():
    """Verify fail-fast on empty equity series."""
    with pytest.raises(ValueError, match="Equity series is empty"):
        calculate_performance_metrics(pd.Series(dtype=float))


def test_run_block_permutation_test(synthetic_equity_series: pd.Series):
    """Verify block sign-flip null test produces valid null distribution and empirical p-value."""
    daily_returns = synthetic_equity_series.pct_change().dropna()
    perm = run_block_permutation_test(daily_returns, n_permutations=50, seed=42)

    assert perm["test_type"] == "block_sign_flip_null_test"
    assert perm["n_simulations"] == 50
    assert len(perm["null_sharpes"]) == 50
    assert 0.0 <= perm["empirical_p_value"] <= 1.0
    assert isinstance(perm["is_statistically_significant"], bool)
    assert perm["mean_block_length_days"] >= 1.0


def test_run_chronological_oos_evaluation(synthetic_equity_series: pd.Series):
    """Verify 70/30 chronological train/test split and stability ratio."""
    oos = run_chronological_oos_evaluation(synthetic_equity_series, oos_ratio=0.30, initial_capital=DEFAULT_INITIAL_CAPITAL)

    assert oos["split_ratio"] == 0.30
    assert "in_sample" in oos
    assert "out_of_sample" in oos
    assert len(oos["is_equity"]) == 70
    assert len(oos["oos_equity_raw"]) == 30
    assert isinstance(oos["stability_ratio"], float)
    assert isinstance(oos["sharpe_degradation_pct"], float)


def test_generate_verification_dashboard(tmp_path: Path, synthetic_equity_series: pd.Series):
    """Verify Plotly dashboard builds and renders to an HTML file."""
    daily_returns = synthetic_equity_series.pct_change().dropna()
    mc_results = {
        "resampling_method": "stationary_block_bootstrap",
        "mean_block_length_days": 5.0,
        "cagr_distribution": {"percentile_5": 0.05, "median": 0.15, "percentile_95": 0.25},
        "sharpe_distribution": {"percentile_5": 1.0, "median": 2.0, "percentile_95": 3.0},
        "drawdown_distribution": {"median_max_dd": 0.03, "var_95_max_dd": 0.05, "var_99_max_dd": 0.07},
    }
    barrier_results = {
        "pass_probability": 0.95,
        "ruin_probability": 0.01,
        "pass_timeline_days": {"median": 45.0},
    }
    perm_results = run_block_permutation_test(daily_returns, n_permutations=20, seed=42)
    oos_results = run_chronological_oos_evaluation(synthetic_equity_series, oos_ratio=0.30)
    sprint_res = {
        "initial_capital": DEFAULT_INITIAL_CAPITAL,
        "ending_equity": 27500.0,
        "target_reached": True,
        "target_passed_date": "2023-03-01",
        "min_balance": 24900.0,
        "max_dd_pct": 0.01,
        "total_orders": 10,
        "total_fills": 10,
    }

    out_file = tmp_path / "test_dashboard.html"
    fig = generate_verification_dashboard(
        continuous_equity=synthetic_equity_series,
        sprint_res=sprint_res,
        mc_results=mc_results,
        barrier_results=barrier_results,
        perm_results=perm_results,
        oos_results=oos_results,
        output_html_path=out_file,
    )

    assert fig is not None
    assert out_file.exists()
    assert out_file.stat().st_size > 1000
