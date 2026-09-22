#!/usr/bin/env python3
"""
Unit Tests for Comprehensive Quantitative Validation Framework
=============================================================
Tests:
1. Strategy Registry Unification & Parity.
2. Canonical BacktestRunner Orchestration.
3. Strategy Execution Contracts & Manifests.
4. Fail-Closed Pydantic Config Validation.
5. Runnable Strategy Template Verification.
6. Parameterized Stress Testing.
7. Purged K-Fold & CPCV Deterministic No-Leakage Asserts.
8. Signal Diagnostics & Decile Monotonicity E[r|s].
9. Placebo Falsification Tests.
10. Deflated Sharpe Ratio (DSR) & PBO Calculations.
11. Regime Robustness & Friction Breakeven Curves.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

# 1. Strategy Registry Unification
from vectorflow.strategies import STRATEGIES, register_strategy
from vectorflow.core.portfolio_builder import get_available_strategies

# 2. Canonical Contracts
from vectorflow.core.contracts import (
    RiskLimitsContract,
    TargetAllocation,
    StrategyExecutionManifest,
)

# 3. Config Validation
from vectorflow.utils.config_validator import validate_strategy_config

# 4. Strategy Template
from vectorflow.strategies.strategy_template import create_portfolio as create_template_portfolio

# 5. Parameterized Stress Testing
from vectorflow.validation.quant_validator import run_stress_test_analysis

# 6. Purged CV
from vectorflow.validation.purged_cv import (
    PurgedKFold,
    generate_cpcv_folds,
)

# 7. Multiple Testing
from vectorflow.validation.multiple_testing import (
    compute_deflated_sharpe_ratio,
    compute_probability_of_backtest_overfitting,
)

# 8. Signal Diagnostics
from vectorflow.validation.signal_diagnostics import (
    evaluate_signal_monotonicity,
    run_placebo_test,
)

# 9. Regime & Sensitivity
from vectorflow.validation.regime_robustness import evaluate_regime_robustness
from vectorflow.validation.execution_sensitivity import (
    evaluate_execution_delay,
    evaluate_friction_sensitivity,
    sharpe_standard_error,
)


def test_strategy_registry_parity():
    """Verify a single canonical strategy registry with no alias duplication."""
    from vectorflow.core import portfolio_builder
    from vectorflow import strategies as strategies_module

    assert not hasattr(strategies_module, "STRATEGY_REGISTRY")
    assert not hasattr(portfolio_builder, "STRATEGY_REGISTRY")
    assert set(get_available_strategies()) == set(STRATEGIES.keys())

    # Verify registration updates the canonical STRATEGIES dictionary
    def dummy_func(data, params=None):
        return None

    register_strategy("test_dummy_strategy", dummy_func)
    assert "test_dummy_strategy" in STRATEGIES
    assert "test_dummy_strategy" in get_available_strategies()
    del STRATEGIES["test_dummy_strategy"]


def test_strategy_execution_contracts():
    """Verify Pydantic execution manifest and target allocation validation."""
    limits = RiskLimitsContract(
        initial_capital=25000.0,
        static_floor=23500.0,
        gear_cap=0.40,
    )
    assert limits.initial_capital == 25000.0
    assert limits.gear_cap == 0.40

    manifest = StrategyExecutionManifest(
        strategy_name="residual_fip_multi_factor",
        instruments=["BTCUSDT", "ETHUSDT"],
        risk_limits=limits,
    )
    assert manifest.strategy_name == "residual_fip_multi_factor"
    assert manifest.execution_lag_bars == 1

    # Valid allocation
    alloc = TargetAllocation(
        timestamp="2026-09-18T00:00:00Z",
        target_weights={"BTCUSDT": 0.20, "ETHUSDT": -0.10},
        gross_exposure=0.30,
        dynamic_gear=0.40,
        cushion_dollars=1500.0,
    )
    assert alloc.gross_exposure == 0.30

    # Invalid allocation (gross exposure does not match sum of weights)
    with pytest.raises(Exception):
        TargetAllocation(
            timestamp="2026-09-18T00:00:00Z",
            target_weights={"BTCUSDT": 0.20, "ETHUSDT": -0.10},
            gross_exposure=0.50,  # mismatch!
            dynamic_gear=0.40,
            cushion_dollars=1500.0,
        )


def test_config_validator_fail_closed():
    """Verify fail-closed behavior on invalid config parameters."""
    valid_config = {
        "strategy": "demo_strat",
        "csv_path": "data/BTCUSDT_1h.csv",
        "parameters": {
            "fee_rate": 0.00055,
            "slippage": 0.00010,
            "initial_cash": 25000.0,
            "gear_cap": 0.40,
        },
    }
    res = validate_strategy_config("demo_strat", valid_config, fail_closed=True)
    assert len(res["errors"]) == 0

    # Invalid fee rate (> 0.05)
    invalid_config = {
        "strategy": "demo_strat",
        "parameters": {"fee_rate": 0.50},  # 50% fee rate!
    }
    with pytest.raises(ValueError, match="Config validation failed"):
        validate_strategy_config("demo_strat", invalid_config, fail_closed=True)


def test_runnable_strategy_template():
    """Verify that strategy_template can be executed with OHLCV data."""
    dates = pd.date_range("2026-01-01", periods=100, freq="1h")
    df = pd.DataFrame({
        "open": np.linspace(100, 150, 100),
        "high": np.linspace(101, 152, 100),
        "low": np.linspace(99, 149, 100),
        "close": np.linspace(100, 150, 100),
        "volume": np.ones(100) * 1000.0,
    }, index=dates)

    # Declare the timeframe: the template resamples its input to `timeframe` (default "1D"), so
    # without this 100 hourly bars collapse into 5 daily bars and the bar-count assertion below
    # would be testing the resampler rather than the template's execution.
    portfolio = create_template_portfolio(
        df, {"fast_period": 5, "slow_period": 15, "timeframe": "1h"}
    )
    assert portfolio is not None
    assert len(portfolio.value()) == 100


def test_parameterized_stress_test():
    """Verify parameterized exposure scale and fee drag in stress test."""
    dates = pd.date_range("2026-01-01", periods=100, freq="1D")
    daily_returns = pd.Series(0.001, index=dates)

    res_default = run_stress_test_analysis(daily_returns, exposure_scale=0.25)
    res_scaled = run_stress_test_analysis(daily_returns, exposure_scale=0.50)

    # 50% exposure should suffer larger drawdown under flash dump than 25% exposure
    dd_25 = res_default["flash_crash_stress"]["max_drawdown_after_shock"]
    dd_50 = res_scaled["flash_crash_stress"]["max_drawdown_after_shock"]
    assert dd_50 > dd_25


def test_flash_crash_barrier_uses_floor_from_initial_balance():
    """Verify the static floor verdict is NOT read off peak-to-trough Max Drawdown."""
    dates = pd.date_range("2026-01-01", periods=100, freq="1D")
    # Rises for 60 days, then gives back a chunk: peak-to-trough exceeds 6% while equity
    # never trades below the starting balance, so a static 6% floor is NOT breached.
    path = np.concatenate([np.full(60, 0.003), np.full(40, -0.0025)])
    returns = pd.Series(path, index=dates)

    fc = run_stress_test_analysis(
        returns, market_dump_shock=0.0, static_drawdown_barrier=0.06
    )["flash_crash_stress"]

    assert fc["barrier_measure"] == "distance_from_initial_balance"
    assert fc["max_drawdown_after_shock"] > 0.06  # peak-to-trough looks like a breach
    assert fc["barrier_distance"] == 0.0  # but the static floor was never touched
    assert fc["survived_prop_barrier"] is True


def test_flash_crash_barrier_breach_and_trailing_measure():
    """Verify a real -15% static breach is caught and that trailing uses the HWM."""
    dates = pd.date_range("2026-01-01", periods=100, freq="1D")
    flat = pd.Series(0.0, index=dates)

    static = run_stress_test_analysis(
        flat, market_dump_shock=-0.15, exposure_scale=1.0, static_drawdown_barrier=0.06
    )["flash_crash_stress"]
    assert abs(static["barrier_distance"] - 0.15) < 1e-9
    assert static["survived_prop_barrier"] is False
    assert static["baseline_barrier_distance"] == 0.0

    trailing = run_stress_test_analysis(
        flat,
        market_dump_shock=-0.15,
        exposure_scale=1.0,
        static_drawdown_barrier=0.06,
        is_static_drawdown=False,
    )["flash_crash_stress"]
    assert trailing["barrier_measure"] == "distance_from_high_water_mark"
    assert abs(trailing["barrier_distance"] - 0.15) < 1e-9
    assert trailing["survived_prop_barrier"] is False


def test_purged_kfold_no_leakage():
    """Deterministic test asserting NO label/window leakage in Purged K-Fold."""
    n_samples = 200
    n_splits = 5
    purge_bars = 4
    embargo_pct = 0.02  # 4 bars

    cv = PurgedKFold(n_splits=n_splits, purge_bars=purge_bars, embargo_pct=embargo_pct)
    
    for train_idx, test_idx in cv.split(n_samples):
        # 1. Zero intersection between train and test
        assert len(set(train_idx).intersection(set(test_idx))) == 0

        test_start = test_idx[0]
        test_end = test_idx[-1] + 1

        # 2. Assert purge: no train index immediately preceding test_start
        purged_range = range(max(0, test_start - purge_bars), test_start)
        assert len(set(train_idx).intersection(set(purged_range))) == 0

        # 3. Assert embargo: no train index immediately following test_end
        embargo_bars = int(n_samples * embargo_pct)
        embargo_range = range(test_end, min(n_samples, test_end + embargo_bars))
        assert len(set(train_idx).intersection(set(embargo_range))) == 0


def test_cpcv_fold_generation():
    """Verify CPCV generates exact binomial combinations with non-overlapping test groups."""
    n_samples = 300
    n_groups = 6
    k_test = 2
    expected_combos = math.comb(n_groups, k_test)  # C(6, 2) = 15

    folds = generate_cpcv_folds(
        n_samples=n_samples,
        n_groups=n_groups,
        k_test_groups=k_test,
        purge_bars=2,
        embargo_pct=0.01,
    )
    assert len(folds) == expected_combos

    for fold in folds:
        train_idx = fold["train_indices"]
        test_idx = fold["test_indices"]
        assert len(set(train_idx).intersection(set(test_idx))) == 0
        assert fold["test_size"] > 0
        assert fold["train_size"] > 0


def test_signal_monotonicity_evaluation():
    """Verify decile monotonicity curve E[r|s] on synthetic monotonic signal."""
    np.random.seed(42)
    n = 500
    dates = pd.date_range("2026-01-01", periods=n, freq="1h")
    
    # Synthetic predictive signal at t
    raw_signal = np.linspace(-2.0, 2.0, n) + np.random.normal(0, 0.2, n)
    # Forward return realized at t+1
    returns_realized = np.zeros(n)
    returns_realized[1:] = 0.05 * raw_signal[:-1] + np.random.normal(0, 0.02, n - 1)

    sig_df = pd.DataFrame({"BTC": raw_signal}, index=dates)
    ret_df = pd.DataFrame({"BTC": returns_realized}, index=dates)

    diag = evaluate_signal_monotonicity(sig_df, ret_df, n_bins=5, forward_bars=1)
    assert diag["spearman_ic"] > 0.50
    assert diag["monotonicity_score"] >= 0.75
    assert diag["is_monotonic"] is True
    assert len(diag["bin_curve"]) == 5


def test_placebo_falsification():
    """Verify placebo test distinguishes genuine signal from noise."""
    np.random.seed(42)
    n = 300
    dates = pd.date_range("2026-01-01", periods=n, freq="1h")
    
    sig = np.random.normal(0, 1, n)
    returns_realized = np.zeros(n)
    returns_realized[1:] = 0.5 * sig[:-1] + np.random.normal(0, 0.2, n - 1)

    sig_df = pd.DataFrame({"BTC": sig}, index=dates)
    ret_df = pd.DataFrame({"BTC": returns_realized}, index=dates)

    # Genuine signal should pass placebo falsification (empirical p-value < 0.05)
    placebo_res = run_placebo_test(sig_df, ret_df, method="white_noise", n_simulations=50, seed=42)
    assert placebo_res["passed_placebo_falsification"] is True
    assert placebo_res["actual_ic"] > placebo_res["placebo_ic_median"]



def test_deflated_sharpe_ratio():
    """Verify DSR calculation penalizes large number of trials N."""
    np.random.seed(42)
    # 200 days with positive mean return
    r = np.random.normal(0.001, 0.01, 200)
    
    dsr_single_trial = compute_deflated_sharpe_ratio(r, n_trials=1)
    dsr_thousand_trials = compute_deflated_sharpe_ratio(r, n_trials=1000)

    # Deflated Sharpe probability must be strictly lower when accounting for 1,000 trials
    assert dsr_single_trial["deflated_sharpe_ratio"] > dsr_thousand_trials["deflated_sharpe_ratio"]
    assert dsr_thousand_trials["expected_max_null_sharpe"] > dsr_single_trial["expected_max_null_sharpe"]


def test_pbo_calculation():
    """Verify PBO detects overfit vs consistent strategy sets."""
    # Case 1: Consistent winner (strategy 0 always beats strategy 1 in both IS and OOS)
    is_matrix = np.array([[1.5, 0.5], [1.8, 0.4], [2.0, 0.6]])
    oos_matrix = np.array([[1.4, 0.4], [1.7, 0.3], [1.9, 0.5]])
    pbo_good = compute_probability_of_backtest_overfitting(is_matrix, oos_matrix)
    assert pbo_good["probability_of_backtest_overfitting"] == 0.0
    assert pbo_good["is_overfitted"] is False

    # Case 2: Overfit (strategy with best IS has worst OOS)
    oos_inverted = np.array([[0.2, 1.4], [0.1, 1.7], [0.3, 1.9]])
    pbo_bad = compute_probability_of_backtest_overfitting(is_matrix, oos_inverted)
    assert pbo_bad["probability_of_backtest_overfitting"] == 1.0
    assert pbo_bad["is_overfitted"] is True

    # Case 3: PBO inside the 0.30-0.50 band must NOT be flagged -- the threshold is
    # 0.50 (Bailey et al. 2016) and must be reported alongside the raw statistic so a
    # caller can never be misled by a bare boolean.
    is_five = np.array([[1.5, 0.5]] * 5)
    oos_band = np.array([
        [0.4, 1.4],
        [1.4, 0.4],
        [1.5, 0.3],
        [0.2, 1.6],
        [1.6, 0.2],
    ])
    pbo_band = compute_probability_of_backtest_overfitting(is_five, oos_band)
    assert pbo_band["probability_of_backtest_overfitting"] == 0.4
    assert pbo_band["pbo_threshold"] == 0.50
    assert pbo_band["is_overfitted"] is False


def test_regime_and_friction_sensitivity():
    """Verify regime decomposition and friction sensitivity curves."""
    dates = pd.date_range("2026-01-01", periods=100, freq="1D")
    strat_returns = pd.Series(0.002, index=dates)
    bench_returns = pd.Series(0.001, index=dates)

    regimes = evaluate_regime_robustness(strat_returns, bench_returns)
    assert "trend_regimes" in regimes
    assert "volatility_regimes" in regimes
    # Compounding is non-additive, so attribution must be reported as additive
    # log-return contributions that sum to ~1.0, never as raw compounded fractions.
    trend = regimes["trend_regimes"]
    assert "bull_return_fraction" not in trend
    assert abs(trend["bull_log_return_contribution"] + trend["bear_log_return_contribution"] - 1.0) < 1e-9

    # A constant +0.2%/day strategy survives the whole 0.5x-3.0x cost grid, so the
    # breakeven is UNMEASURED. The engine must report that honestly instead of
    # fabricating a multiplier beyond the grid.
    friction = evaluate_friction_sensitivity(strat_returns, annual_turnover=10.0)
    assert friction["breakeven_reached"] is False
    assert friction["breakeven_multiplier"] is None
    assert friction["breakeven_cost_bps"] is None
    assert friction["survives_2x_costs"] is True
    assert len(friction["friction_curve"]) > 0


def test_friction_breakeven_interpolated_inside_grid():
    """Verify breakeven is interpolated (not extrapolated) when the grid brackets zero."""
    dates = pd.date_range("2026-01-01", periods=200, freq="1D")
    # Thin edge: 2 bps/day gross against ~1.78 bps/day of cost at 1.0x with 100x turnover.
    strat_returns = pd.Series(0.0002, index=dates)

    friction = evaluate_friction_sensitivity(strat_returns, annual_turnover=100.0)

    assert friction["breakeven_reached"] is True
    multiplier = friction["breakeven_multiplier"]
    assert multiplier is not None
    assert 1.0 < multiplier < 1.5
    assert friction["breakeven_cost_bps"] is not None
    assert friction["survives_2x_costs"] is False


def test_friction_sensitivity_does_not_double_charge_net_returns():
    """A VectorBT equity curve is already net at 1x when fees/slippage are configured."""
    dates = pd.date_range("2026-01-01", periods=100, freq="1D")
    gross = pd.Series(0.001, index=dates)
    base_daily_drag = (10.0 / 365.25) * (0.00055 + 0.00010)
    observed_net = gross - base_daily_drag

    friction = evaluate_friction_sensitivity(
        observed_net,
        annual_turnover=10.0,
        returns_include_base_costs=True,
        multipliers=(1.0, 2.0),
    )
    curve = friction["friction_curve"]

    assert friction["returns_include_base_costs"] is True
    assert curve[0]["net_total_return"] == pytest.approx(
        (1.0 + observed_net.iloc[0]) ** len(observed_net) - 1.0
    )
    assert curve[1]["net_cagr"] < curve[0]["net_cagr"]


def test_stress_test_turnover_scaled_friction():
    """Verify the friction shock scales with real turnover instead of a flat daily fee."""
    dates = pd.date_range("2026-01-01", periods=100, freq="1D")
    daily_returns = pd.Series(0.001, index=dates)

    flat = run_stress_test_analysis(daily_returns, fee_shock_multiplier=2.0)
    assumed_12x = run_stress_test_analysis(daily_returns, fee_shock_multiplier=2.0, annual_turnover=12.0)
    measured_37x = run_stress_test_analysis(daily_returns, fee_shock_multiplier=2.0, annual_turnover=37.26)

    assert flat["friction_shock"]["drag_basis"] == "flat_daily_fee"
    assert measured_37x["friction_shock"]["drag_basis"] == "turnover"

    # Same fee schedule, different turnover assumption: the drag must scale linearly and
    # monotonically with real turnover (37.26x vs the 12.0x default).
    assert measured_37x["friction_shock"]["daily_drag"] > assumed_12x["friction_shock"]["daily_drag"]
    ratio = (
        measured_37x["friction_shock"]["daily_drag"]
        / assumed_12x["friction_shock"]["daily_drag"]
    )
    assert abs(ratio - 37.26 / 12.0) < 1e-9
    assert measured_37x["friction_shock"]["shocked_cagr"] < assumed_12x["friction_shock"]["shocked_cagr"]
    assert measured_37x["friction_shock"]["annual_turnover"] == 37.26


def test_flash_crash_uses_measured_exposure_and_worst_case_placement():
    """
    The shock must be scaled by the exposure actually carried on the shocked bar and
    scanned over every bar: the headline verdict is the worst-case placement, not the
    arbitrary midpoint.
    """
    dates = pd.date_range("2026-01-01", periods=100, freq="1D")
    flat = pd.Series(0.0, index=dates)
    # Book is flat except for one fully-levered day far from the midpoint.
    exposure = pd.Series(0.0, index=dates)
    exposure.iloc[10] = 1.0

    fc = run_stress_test_analysis(
        flat, market_dump_shock=-0.15, exposure_series=exposure, static_drawdown_barrier=0.06
    )["flash_crash_stress"]

    assert fc["exposure_basis"] == "measured_series"
    assert isinstance(fc["exposure_scale"], float)  # type-stable, superseded by the series
    # Midpoint placement sees zero exposure -> no loss -> would wrongly pass.
    assert fc["midpoint_barrier_distance"] == 0.0
    assert fc["midpoint_survived_prop_barrier"] is True
    # Worst-case placement lands on the levered bar and breaches the floor.
    assert fc["worst_case_shock"]["bar_index"] == 10
    assert abs(fc["worst_case_shock"]["exposure_at_shock"] - 1.0) < 1e-12
    assert abs(fc["barrier_distance"] - 0.15) < 1e-9
    assert fc["survived_prop_barrier"] is False
    assert abs(fc["shock_day_breach_fraction"] - 0.01) < 1e-12

    # Misaligned exposure must fail closed rather than silently fill.
    with pytest.raises(ValueError):
        run_stress_test_analysis(flat, exposure_series=exposure.iloc[5:])


def test_flash_crash_shock_is_additive_not_substituted():
    """A -15% dump on a day the book lost 1% must cost ~16%, not overwrite the -1%."""
    dates = pd.date_range("2026-01-01", periods=100, freq="1D")
    returns = pd.Series(0.0, index=dates)
    returns.iloc[50] = -0.01  # midpoint bar

    fc = run_stress_test_analysis(
        returns, market_dump_shock=-0.15, exposure_scale=1.0, static_drawdown_barrier=0.06
    )["flash_crash_stress"]
    assert fc["shock_placement"] == "additive"
    assert fc["exposure_basis"] == "assumed_scalar"
    assert abs(fc["midpoint_barrier_distance"] - 0.16) < 1e-9


def test_sharpe_standard_error_matches_lo_for_gaussian_returns():
    """For normal returns Mertens collapses to Lo (2002): SE = sqrt((1 + SR_p^2/2)/T)."""
    rng = np.random.default_rng(7)
    r = rng.normal(0.0005, 0.01, size=20_000)
    se = sharpe_standard_error(r, periods_per_year=365.25)
    sr_p = r.mean() / r.std(ddof=1)
    lo = math.sqrt((1.0 + 0.5 * sr_p**2) / len(r)) * math.sqrt(365.25)
    assert abs(se - lo) / lo < 0.05
    assert math.isnan(sharpe_standard_error(np.array([0.01, 0.02])))


class _FakePortfolio:
    def __init__(self, returns: pd.Series):
        self._equity = (1.0 + returns).cumprod()

    def value(self) -> pd.Series:
        return self._equity


def test_execution_delay_verdict_uses_worst_case_not_one_bar_point():
    """
    A sweep where +1 bar looks fine but +2 bars collapses must FAIL the robustness
    verdict, and a non-monotonic surface must be flagged as such.
    """
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=800, freq="1D")
    noise = rng.normal(0.0, 0.01, size=800)
    # Mean edge by total lag: lag1 strong, lag2 strong, lag3 gone, lag5 back, lag9 gone.
    edge_by_lag = {1: 0.0015, 2: 0.0014, 3: 0.0000, 5: 0.0012, 9: 0.0000}

    def factory(_data, params):
        lag = int(params["execution_lag_bars"])
        return _FakePortfolio(pd.Series(noise + edge_by_lag[lag], index=dates))

    res = evaluate_execution_delay(factory, None, {"execution_lag_bars": 1})

    # The legacy +1-bar ratio alone would have certified this strategy.
    assert res["latency_decay_ratio"] >= 0.70
    # Worst case within the +2-bar horizon is the collapsed lag-3 point.
    assert res["worst_case_additional_delay_bars"] == 2
    assert res["worst_case_decay_ratio"] < 0.70
    assert res["is_latency_robust"] is False
    assert res["is_monotonic_decay"] is False
    assert math.isfinite(res["baseline_sharpe_standard_error"])
    assert res["evidence_quality"] in {"DISCRIMINATING", "INCONCLUSIVE_NOISE_DOMINATED"}
    assert len(res["delay_sweep"]) == 5

    # Same sweep judged only on the +1-bar horizon flips to robust: the horizon is
    # an explicit, reported parameter, not a hidden assumption.
    one_bar = evaluate_execution_delay(
        factory, None, {"execution_lag_bars": 1}, robustness_horizon_bars=1
    )
    assert one_bar["is_latency_robust"] is True
    assert one_bar["robustness_horizon_bars"] == 1


def test_execution_delay_fails_closed_when_strategy_ignores_lag_parameter():
    """A strategy with a hard-coded shift(1) returns identical paths at every lag: the
    sweep must NOT certify it as robust (ratio 1.0 would be a test that never ran)."""
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=400, freq="1D")
    fixed = pd.Series(rng.normal(0.001, 0.01, size=400), index=dates)

    res = evaluate_execution_delay(lambda _d, _p: _FakePortfolio(fixed), None, {})
    assert res["latency_decay_ratio"] == pytest.approx(1.0)
    assert res["lag_parameter_honored"] is False
    assert res["evidence_quality"] == "LAG_PARAMETER_NOT_HONORED"
    assert res["is_latency_robust"] is False
