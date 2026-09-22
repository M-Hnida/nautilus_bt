"""
VectorFlow Validation Framework
================================
Institutional quantitative validation tools:
- Out-of-Sample (OOS) degradation testing
- Stationary block-bootstrap (Politis & Romano) Monte Carlo
- Prop firm knock-out barrier ruin probability modeling
- Intraday bracket (stop-loss + trailing take-profit) execution simulation
- Walk-forward rolling optimization
- Market crash & friction stress testing
"""

from vectorflow.validation.path_randomization import run_path_randomization_mc
from vectorflow.validation.oos_suite import (
    WalkForwardConfig,
    daily_returns_from_equity,
    daily_returns_from_weights,
    monte_carlo_analysis,
    performance_metrics,
    run_oos_split,
    run_validation_suite,
    walk_forward_select,
)
from vectorflow.validation.q_score import compute_q_score, select_is_evaluate_oos
from vectorflow.validation.prop_score import compute_prop_score, evaluate_daily_returns_for_prop
from vectorflow.validation.walk_forward import run_walkforward_analysis
from vectorflow.validation.quant_validator import (
    estimate_optimal_block_length,
    run_out_of_sample_validation,
    run_bootstrap_monte_carlo,
    run_prop_barrier_monte_carlo,
    run_stress_test_analysis,
    stationary_block_resample,
)
from vectorflow.validation.intraday_brackets import (
    BracketSimulation,
    analytic_days_to_target,
    bootstrap_barrier_outcomes,
    bootstrap_day_paths,
    bootstrap_drawdown_var,
    build_hourly_ohlc,
    build_signal_weights,
    daily_equity_series,
    daily_return_series,
    daily_returns_at,
    equity_path_at,
    exposure_var_frontier,
    hourly_equity_series,
    max_drawdown_of,
    maxdd_distribution,
    performance_at,
    simulate_bracket_execution,
    solve_survival_exposure,
    worst_intraday_day_series,
)

from vectorflow.validation.signal_diagnostics import (
    evaluate_signal_monotonicity,
    run_placebo_test,
)
from vectorflow.validation.purged_cv import (
    PurgedKFold,
    generate_cpcv_folds,
    run_cpcv_evaluation,
)
from vectorflow.validation.multiple_testing import (
    compute_deflated_sharpe_ratio,
    compute_probability_of_backtest_overfitting,
)
from vectorflow.validation.regime_robustness import (
    evaluate_regime_robustness,
    evaluate_parameter_plateau,
)
from vectorflow.validation.execution_sensitivity import (
    evaluate_execution_delay,
    evaluate_friction_sensitivity,
)

__all__ = [
    "compute_q_score",
    "compute_prop_score",
    "evaluate_daily_returns_for_prop",
    "select_is_evaluate_oos",
    "run_path_randomization_mc",
    "run_walkforward_analysis",
    "WalkForwardConfig",
    "daily_returns_from_equity",
    "daily_returns_from_weights",
    "monte_carlo_analysis",
    "performance_metrics",
    "run_oos_split",
    "run_validation_suite",
    "walk_forward_select",
    "estimate_optimal_block_length",
    "stationary_block_resample",
    "run_out_of_sample_validation",
    "run_bootstrap_monte_carlo",
    "run_prop_barrier_monte_carlo",
    "run_stress_test_analysis",
    "BracketSimulation",
    "analytic_days_to_target",
    "bootstrap_barrier_outcomes",
    "bootstrap_day_paths",
    "bootstrap_drawdown_var",
    "build_hourly_ohlc",
    "build_signal_weights",
    "daily_equity_series",
    "daily_return_series",
    "daily_returns_at",
    "equity_path_at",
    "exposure_var_frontier",
    "hourly_equity_series",
    "max_drawdown_of",
    "maxdd_distribution",
    "performance_at",
    "simulate_bracket_execution",
    "solve_survival_exposure",
    "worst_intraday_day_series",
    "evaluate_signal_monotonicity",
    "run_placebo_test",
    "PurgedKFold",
    "generate_cpcv_folds",
    "run_cpcv_evaluation",
    "compute_deflated_sharpe_ratio",
    "compute_probability_of_backtest_overfitting",
    "evaluate_regime_robustness",
    "evaluate_parameter_plateau",
    "evaluate_execution_delay",
    "evaluate_friction_sensitivity",
]

