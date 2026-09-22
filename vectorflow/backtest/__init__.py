#!/usr/bin/env python3
"""
Backtest Package
================
Unified, modular backtesting framework for VectorFlow strategies.
Directly imports from the Strategy Registry and provides reusable execution,
metric computation, and prop firm barrier evaluation.
"""

from vectorflow.backtest.data import load_universe_data
from vectorflow.backtest.metrics import (
    PROPR_CAPITAL,
    PROPR_DAILY_LOSS,
    PROPR_STATIC_BARRIER,
    PROPR_STATIC_FLOOR,
    PROPR_TARGET_PROFIT,
    calculate_performance_metrics,
    evaluate_prop_firm_barriers,
)
from vectorflow.backtest.ablation import (
    AblationEngine,
    AblationReport,
    AblationResult,
    SensitivityReport,
)
from vectorflow.backtest.runner import BacktestResult, BacktestRunner, run_backtest
from vectorflow.strategies import (
    STRATEGIES,
    get_strategy,
    list_strategies,
    register_strategy,
)

__all__ = [
    "BacktestRunner",
    "BacktestResult",
    "run_backtest",
    "AblationEngine",
    "AblationReport",
    "AblationResult",
    "SensitivityReport",
    "load_universe_data",
    "calculate_performance_metrics",
    "evaluate_prop_firm_barriers",
    "STRATEGIES",
    "get_strategy",
    "list_strategies",
    "register_strategy",
    "PROPR_CAPITAL",
    "PROPR_STATIC_FLOOR",
    "PROPR_STATIC_BARRIER",
    "PROPR_DAILY_LOSS",
    "PROPR_TARGET_PROFIT",
]
