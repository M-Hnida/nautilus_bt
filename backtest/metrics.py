#!/usr/bin/env python3
"""
Backtest Metrics & Barrier Evaluation Module
============================================
Reusable, institutional-grade calculation of portfolio performance metrics
and prop firm barrier compliance (static drawdown floor, daily loss limit,
and target equity).
"""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

PROPR_CAPITAL: float = 25000.0
PROPR_STATIC_FLOOR: float = 23500.0
PROPR_STATIC_BARRIER: float = 0.06
PROPR_DAILY_LOSS: float = 0.03
PROPR_TARGET_PROFIT: float = 0.10
ANNUAL_TRADING_DAYS: int = 365


def to_scalar(val: Any) -> float:
    """Convert pandas / numpy series or scalar safely to float."""
    if hasattr(val, "values"):
        arr = val.values
        return float(arr[0]) if len(arr) == 1 else float(np.nanmean(arr))
    return float(val)


def calculate_performance_metrics(portfolio: vbt.Portfolio) -> Dict[str, float]:
    """
    Calculate standardized performance metrics from a VectorBT Portfolio.

    Parameters:
        portfolio: Executed VectorBT Portfolio instance.

    Returns:
        Dict[str, float]: Standardized metrics dictionary.
    """
    total_return = to_scalar(portfolio.total_return())
    annualized_return = to_scalar(portfolio.annualized_return())
    sharpe_ratio = to_scalar(portfolio.sharpe_ratio())
    sortino_ratio = to_scalar(portfolio.sortino_ratio())
    max_drawdown = to_scalar(portfolio.max_drawdown())
    calmar_ratio = to_scalar(portfolio.calmar_ratio())

    trade_records = portfolio.trades.records
    trade_count = len(trade_records)
    win_rate = to_scalar(portfolio.trades.win_rate()) if trade_count > 0 else 0.0
    profit_factor = to_scalar(portfolio.trades.profit_factor()) if trade_count > 0 else 0.0

    return {
        "total_return_pct": total_return * 100.0,
        "annualized_return_pct": annualized_return * 100.0,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "max_drawdown_pct": abs(max_drawdown) * 100.0,
        "calmar_ratio": calmar_ratio,
        "total_trades": float(trade_count),
        "win_rate_pct": win_rate * 100.0,
        "profit_factor": profit_factor,
    }


def evaluate_prop_firm_barriers(
    portfolio: vbt.Portfolio,
    initial_capital: float = PROPR_CAPITAL,
    static_floor: float = PROPR_STATIC_FLOOR,
    daily_loss_limit_pct: float = PROPR_DAILY_LOSS,
    target_profit_pct: float = PROPR_TARGET_PROFIT,
) -> Dict[str, Any]:
    """
    Audit portfolio equity trajectory against prop firm challenge barrier invariants:
    1. Static Drawdown Floor: Equity must never drop below static_floor ($23,500).
    2. Daily Loss Limit: Equity must not drop more than daily_loss_limit_pct (-3.0%)
       from the start-of-day (SOD, 00:00 UTC) balance on any individual day.
    3. Target Profit: Realized account equity reaching initial_capital * (1 + target_profit_pct).

    Parameters:
        portfolio: Executed VectorBT Portfolio.
        initial_capital: Challenge starting balance (default: $25,000).
        static_floor: Absolute static floor (default: $23,500).
        daily_loss_limit_pct: Maximum daily drawdown from SOD balance (default: 3.0%).
        target_profit_pct: Challenge target profit (default: 10.0%).

    Returns:
        Dict[str, Any]: Barrier evaluation summary.
    """
    equity_series = portfolio.value()
    if isinstance(equity_series, pd.DataFrame):
        equity_series = equity_series.sum(axis=1)

    target_equity = initial_capital * (1.0 + target_profit_pct)
    lowest_equity = float(equity_series.min())
    peak_equity = float(equity_series.max())
    ending_equity = float(equity_series.iloc[-1])

    # Static floor audit
    floor_breached = bool(lowest_equity < static_floor)
    floor_breach_count = int((equity_series < static_floor).sum())

    # Daily start-of-day loss limit audit
    if len(equity_series) > len(equity_series.resample("1D").first()):
        # Intraday data available: measure drawdown from start-of-day balance to intraday trough
        daily_sod = equity_series.resample("1D").first()
        daily_min = equity_series.resample("1D").min()
        daily_drawdowns = (daily_min - daily_sod) / daily_sod.replace(0, np.nan)
    else:
        # Daily data: measure close-to-close daily return
        daily_drawdowns = equity_series.pct_change().dropna()

    worst_daily_drawdown = float(daily_drawdowns.min()) if len(daily_drawdowns) > 0 else 0.0
    daily_loss_breached = bool(worst_daily_drawdown <= -daily_loss_limit_pct)
    daily_breach_count = int((daily_drawdowns <= -daily_loss_limit_pct).sum())

    # Target profit audit
    target_hit = bool((equity_series >= target_equity).any())
    days_to_target: Optional[int] = None
    if target_hit:
        target_idx = equity_series[equity_series >= target_equity].index[0]
        start_idx = equity_series.index[0]
        days_to_target = int((target_idx - start_idx).total_seconds() / 86400.0)

    is_passed = target_hit and not floor_breached and not daily_loss_breached
    is_disqualified = floor_breached or daily_loss_breached

    return {
        "status": "PASSED" if is_passed else ("DISQUALIFIED" if is_disqualified else "IN_PROGRESS"),
        "initial_capital": initial_capital,
        "ending_equity": ending_equity,
        "peak_equity": peak_equity,
        "lowest_equity": lowest_equity,
        "target_equity": target_equity,
        "target_hit": target_hit,
        "days_to_target": days_to_target,
        "months_to_target": (days_to_target / 30.417) if days_to_target is not None else None,
        "static_floor": static_floor,
        "floor_breached": floor_breached,
        "floor_breach_count": floor_breach_count,
        "worst_daily_drawdown_pct": worst_daily_drawdown * 100.0,
        "daily_loss_limit_pct": daily_loss_limit_pct * 100.0,
        "daily_loss_breached": daily_loss_breached,
        "daily_loss_breach_count": daily_breach_count,
    }
