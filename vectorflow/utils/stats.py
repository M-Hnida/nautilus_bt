"""
Canonical return statistics.

One implementation of annualised Sharpe / Sortino and peak-to-trough drawdown, shared
by `vectorflow.validation.*`, `backtest.*` and `hyperbot.validation.*`. The `ddof`
argument is explicit so callers keep their historical convention (numpy `std` is
ddof=0, pandas `.std()` is ddof=1) and reported numbers do not drift on refactors.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd

ArrayLike = Union[np.ndarray, pd.Series, list]

DEFAULT_PERIODS_PER_YEAR: float = 365.25
_EPS: float = 1e-9


def _as_array(returns: ArrayLike) -> np.ndarray:
    # No NaN filtering on purpose: a corrupted series must surface as NaN, never as a
    # clean-looking statistic. Callers are responsible for `dropna()`.
    return np.asarray(returns, dtype=np.float64).ravel()


def annualized_sharpe(
    returns: ArrayLike,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
    ddof: int = 0,
) -> float:
    """``mean / (std + 1e-9) * sqrt(periods_per_year)``; 0.0 on an empty input."""
    r = _as_array(returns)
    if len(r) == 0:
        return 0.0
    return float((np.mean(r) / (np.std(r, ddof=ddof) + _EPS)) * np.sqrt(periods_per_year))


def annualized_sortino(
    returns: ArrayLike,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
    ddof: int = 0,
) -> float:
    """Sharpe with downside deviation (negative returns only) in the denominator."""
    r = _as_array(returns)
    if len(r) == 0:
        return 0.0
    downside = r[r < 0.0]
    if len(downside) > 1:
        downside_std = float(np.std(downside, ddof=ddof))
    else:
        downside_std = float(np.std(r, ddof=ddof))
    return float((np.mean(r) / (downside_std + _EPS)) * np.sqrt(periods_per_year))


def max_drawdown(equity: ArrayLike) -> float:
    """Peak-to-trough drawdown of an equity path as a positive fraction."""
    eq = _as_array(equity)
    if len(eq) == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float(abs(np.min((eq - peak) / peak)))


__all__ = [
    "DEFAULT_PERIODS_PER_YEAR",
    "annualized_sharpe",
    "annualized_sortino",
    "max_drawdown",
]
