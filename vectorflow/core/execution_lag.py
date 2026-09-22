"""
Canonical causal execution lag.

`vbt.Portfolio.from_orders(..., size_type="targetpercent")` fills a target at the SAME
bar's close. A target computed from bar t's close can therefore only be filled at bar
t+1's close, so every executed allocation must be shifted by `execution_lag_bars`
(default 1). Strategies must call `apply_execution_lag` rather than writing
`.shift(1)` inline: a hard-coded shift silently ignores the `execution_lag_bars`
parameter, which makes the latency/plateau validation gates no-ops on that strategy
(the gate now fails closed as `LAG_PARAMETER_NOT_HONORED`, but the cause is the
inline shift).
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

DEFAULT_EXECUTION_LAG_BARS: int = 1


def resolve_execution_lag_bars(params: Dict[str, Any]) -> int:
    """Configured lag in bars, floored at 0 (0 = same-bar fill, explicitly unrealistic)."""
    return max(0, int(params.get("execution_lag_bars", DEFAULT_EXECUTION_LAG_BARS)))


def apply_execution_lag(
    allocations: pd.DataFrame,
    params: Dict[str, Any] = None,
    lag_bars: int = None,
) -> pd.DataFrame:
    """
    Shift target allocations by the causal execution lag and zero the warmup.

    Pass exactly one of `params` (reads `execution_lag_bars`) or `lag_bars`.
    A lag of 0 returns the allocations unchanged and is the caller's explicit
    declaration of an unrealistic same-bar fill.
    """
    if lag_bars is None:
        lag_bars = resolve_execution_lag_bars(params or {})
    lag_bars = max(0, int(lag_bars))
    if lag_bars == 0:
        return allocations.copy()
    return allocations.shift(lag_bars).fillna(0.0)


__all__ = [
    "DEFAULT_EXECUTION_LAG_BARS",
    "apply_execution_lag",
    "resolve_execution_lag_bars",
]
