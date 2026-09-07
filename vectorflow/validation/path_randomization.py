#!/usr/bin/env python3
"""
Path Randomization Monte Carlo Analysis.
Evaluates portfolio robustness against path dependency and tests statistical significance
against a zero-edge null hypothesis.
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from scipy import stats
import vectorbt as vbt

DEFAULT_SIMULATIONS = 1000
CONFIDENCE_LEVEL_LOWER = 5.0
CONFIDENCE_LEVEL_UPPER = 95.0
SIGNIFICANCE_LEVEL = 0.05


def run_path_randomization_mc(
    portfolio: vbt.Portfolio,
    n_simulations: int = DEFAULT_SIMULATIONS,
    method: str = "bootstrap_trades",
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run path randomization Monte Carlo analysis on closed portfolio trades.

    Computes:
    1. Bootstrap distribution of trade sequences (path risk, drawdown quantiles).
    2. Null-hypothesis test (random trade direction/sign permutation) for genuine statistical edge.
    """
    if seed is not None:
        np.random.seed(seed)

    original_total_return = float(portfolio.total_return() * 100.0)
    original_sharpe = float(portfolio.sharpe_ratio())
    original_max_drawdown = float(abs(portfolio.max_drawdown() * 100.0))

    if method == "bootstrap_trades":
        results = _bootstrap_trades(portfolio, n_simulations)
    elif method == "shuffle_returns":
        results = _shuffle_returns(portfolio, n_simulations)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'bootstrap_trades' or 'shuffle_returns'.")

    simulated_returns = results["simulated_returns"]
    simulated_sharpes = results["simulated_sharpes"]
    simulated_drawdowns = results["simulated_max_dds"]

    # Compute null hypothesis distribution: random trade return signs (H0: zero edge)
    trade_returns = results["trade_returns"]
    n_trades = len(trade_returns)
    null_returns = []
    null_sharpes = []

    for _ in range(n_simulations):
        random_signs = np.random.choice([-1.0, 1.0], size=n_trades)
        null_trade_returns = trade_returns * random_signs
        null_equity = np.cumprod(1.0 + null_trade_returns)
        null_returns.append((null_equity[-1] - 1.0) * 100.0)
        null_std = np.std(null_trade_returns)
        null_sharpes.append(
            (np.mean(null_trade_returns) / null_std * np.sqrt(n_trades))
            if null_std > 0
            else 0.0
        )

    null_returns_array = np.array(null_returns)
    null_sharpes_array = np.array(null_sharpes)

    # Empirical p-values: fraction of null simulations that equal or beat the
    # original metric. A negative original metric trivially fails the test
    # (H0 of zero edge cannot be rejected) so the p-value is set to 1.0.
    if original_total_return > 0:
        p_value_return = float(np.mean(null_returns_array >= original_total_return))
    else:
        p_value_return = 1.0

    if original_sharpe > 0:
        p_value_sharpe = float(np.mean(null_sharpes_array >= original_sharpe))
    else:
        p_value_sharpe = 1.0

    is_significant_return = p_value_return < SIGNIFICANCE_LEVEL
    is_significant_sharpe = p_value_sharpe < SIGNIFICANCE_LEVEL

    percentile_rank_return = float(stats.percentileofscore(simulated_returns, original_total_return))
    percentile_rank_sharpe = float(stats.percentileofscore(simulated_sharpes, original_sharpe))

    statistics = {
        "original_return": original_total_return,
        "original_sharpe": original_sharpe,
        "original_max_dd": original_max_drawdown,
        "mean_mc_return": float(np.mean(simulated_returns)),
        "std_mc_return": float(np.std(simulated_returns)),
        "mean_mc_sharpe": float(np.mean(simulated_sharpes)),
        "std_mc_sharpe": float(np.std(simulated_sharpes)),
        "mean_mc_max_dd": float(np.mean(simulated_drawdowns)),
        "percentile_return_5": float(np.percentile(simulated_returns, CONFIDENCE_LEVEL_LOWER)),
        "percentile_return_50": float(np.percentile(simulated_returns, 50.0)),
        "percentile_return_95": float(np.percentile(simulated_returns, CONFIDENCE_LEVEL_UPPER)),
        "percentile_max_dd_50": float(np.percentile(simulated_drawdowns, 50.0)),
        "percentile_max_dd_95": float(np.percentile(simulated_drawdowns, CONFIDENCE_LEVEL_UPPER)),
        "percentile_rank_return": percentile_rank_return,
        "percentile_rank_sharpe": percentile_rank_sharpe,
        "p_value_return": p_value_return,
        "p_value_sharpe": p_value_sharpe,
        "is_significant_return": is_significant_return,
        "is_significant_sharpe": is_significant_sharpe,
        "significance_level": SIGNIFICANCE_LEVEL,
    }

    return {
        "statistics": statistics,
        "simulated_returns": simulated_returns,
        "simulated_sharpes": simulated_sharpes,
        "simulated_max_dds": simulated_drawdowns,
        "equity_paths": results.get("equity_paths"),
        "method": method,
        "n_simulations": n_simulations,
    }


def _bootstrap_trades(portfolio: vbt.Portfolio, n_simulations: int) -> Dict[str, Any]:
    """Bootstrap trade returns with replacement to simulate path variation."""
    portfolio_value = portfolio.value()
    if isinstance(portfolio_value, pd.DataFrame):
        portfolio_value = portfolio_value.iloc[:, 0]

    equity_array = portfolio_value.values
    entry_indices = portfolio.trades.records["entry_idx"]

    if len(entry_indices) == 0:
        raise ValueError("Portfolio has no closed trades to analyze.")

    entry_equities = equity_array[entry_indices]
    entry_equities = np.where(entry_equities <= 0, np.nan, entry_equities)
    trade_pnls = portfolio.trades.pnl.values

    trade_returns = trade_pnls / entry_equities
    trade_returns = trade_returns[np.isfinite(trade_returns)]

    n_trades = len(trade_returns)
    if n_trades == 0:
        raise ValueError("No valid closed trade returns extracted from portfolio.")

    simulated_returns = []
    simulated_sharpes = []
    simulated_drawdowns = []
    equity_paths = []

    for _ in range(n_simulations):
        sampled_returns = np.random.choice(trade_returns, size=n_trades, replace=True)
        equity_curve = np.cumprod(1.0 + sampled_returns)
        equity_paths.append(equity_curve)

        total_return_pct = (equity_curve[-1] - 1.0) * 100.0
        return_std = np.std(sampled_returns)
        sharpe = (np.mean(sampled_returns) / return_std * np.sqrt(n_trades)) if return_std > 0 else 0.0

        peak = np.maximum.accumulate(equity_curve)
        drawdowns = (equity_curve - peak) / peak * 100.0
        max_dd = float(abs(np.min(drawdowns)))

        simulated_returns.append(total_return_pct)
        simulated_sharpes.append(sharpe)
        simulated_drawdowns.append(max_dd)

    return {
        "trade_returns": trade_returns,
        "simulated_returns": np.array(simulated_returns),
        "simulated_sharpes": np.array(simulated_sharpes),
        "simulated_max_dds": np.array(simulated_drawdowns),
        "equity_paths": np.array(equity_paths),
    }


def _shuffle_returns(portfolio: vbt.Portfolio, n_simulations: int) -> Dict[str, Any]:
    """Shuffle periodic portfolio returns."""
    returns = portfolio.returns()
    if returns is None or len(returns) == 0:
        raise ValueError("Portfolio returns series is empty.")

    returns_array = returns.to_numpy()
    simulated_returns = []
    simulated_sharpes = []
    simulated_drawdowns = []
    equity_paths = []

    for _ in range(n_simulations):
        shuffled = np.random.permutation(returns_array)
        equity_curve = np.cumprod(1.0 + shuffled)
        equity_paths.append(equity_curve)

        total_return_pct = (equity_curve[-1] - 1.0) * 100.0
        return_std = np.std(shuffled)
        sharpe = (np.mean(shuffled) / return_std * np.sqrt(252)) if return_std > 0 else 0.0

        peak = np.maximum.accumulate(equity_curve)
        drawdowns = (equity_curve - peak) / peak * 100.0
        max_dd = float(abs(np.min(drawdowns)))

        simulated_returns.append(total_return_pct)
        simulated_sharpes.append(sharpe)
        simulated_drawdowns.append(max_dd)

    return {
        "trade_returns": returns_array,
        "simulated_returns": np.array(simulated_returns),
        "simulated_sharpes": np.array(simulated_sharpes),
        "simulated_max_dds": np.array(simulated_drawdowns),
        "equity_paths": np.array(equity_paths),
    }
