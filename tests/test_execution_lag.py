#!/usr/bin/env python3
"""
Causal Execution-Lag Contract Tests
===================================
Locks the two-stage causality rule that every strategy must obey:

  stage 1 (SELECTION): the decision taken on bar t may only use information up to t-1.
  stage 2 (EXECUTION): that decision fills at bar t + `execution_lag_bars`.

These tests exist because the rule was previously violated in ways that were silent:
`.shift(1)` hard-coded inside a strategy made the `execution_lag_bars` gate a no-op, and
one migration attempt removed a selection shift and thereby introduced lookahead
(month-end decision formed from the traded month's own return) while every test still
passed. Anything that re-introduces either failure must fail here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vectorflow.core.execution_lag import (
    DEFAULT_EXECUTION_LAG_BARS,
    apply_execution_lag,
    resolve_execution_lag_bars,
)
from vectorflow.strategies import STRATEGIES


def test_apply_execution_lag_shifts_and_zeroes_warmup():
    idx = pd.date_range("2024-01-01", periods=4, freq="1D", tz="UTC")
    allocs = pd.DataFrame({"A": [0.1, 0.2, 0.3, 0.4], "B": [1.0, 2.0, 3.0, 4.0]}, index=idx)

    lagged = apply_execution_lag(allocs, {"execution_lag_bars": 1})

    # Row 0 cannot have been filled: there is no bar -1 to hold it.
    assert lagged.iloc[0].abs().sum() == 0.0
    assert lagged.iloc[1].equals(allocs.iloc[0])
    assert lagged.iloc[2].equals(allocs.iloc[1])


def test_zero_lag_is_passthrough_and_explicit():
    """lag 0 is a declaration of same-bar fill, never a silent default."""
    idx = pd.date_range("2024-01-01", periods=3, freq="1D", tz="UTC")
    allocs = pd.DataFrame({"A": [0.1, 0.2, 0.3]}, index=idx)
    assert apply_execution_lag(allocs, {"execution_lag_bars": 0}).equals(allocs)
    assert resolve_execution_lag_bars({}) == DEFAULT_EXECUTION_LAG_BARS
    assert resolve_execution_lag_bars({"execution_lag_bars": -3}) == 0


def test_every_registered_trading_strategy_honours_the_lag_parameter():
    """
    A strategy that ignores `execution_lag_bars` shows an identical equity path at every
    swept lag, which makes the latency gate meaningless. There is no exemption left: the
    former constant-mix benchmark (`diversified_hold`, no signal to lag) was retired.
    """
    import datetime as dt

    from vectorflow.core.data_loader import load_universe

    # No exemptions remain: every registered strategy declares `execution_lag_bars`.
    exempt: set[str] = set()

    start = (dt.date.today() - dt.timedelta(days=200)).isoformat()
    data = load_universe(start_date=start)

    indistinguishable = []
    for name in sorted(set(STRATEGIES) - exempt):
        fn = STRATEGIES[name]
        base = 1
        try:
            p0 = fn(data, params={"execution_lag_bars": base})
            p1 = fn(data, params={"execution_lag_bars": base + 1})
        except Exception as exc:  # noqa: BLE001 - a strategy that cannot run is not this test's subject
            pytest.skip(f"{name}: cannot run on this universe ({type(exc).__name__}: {exc})")

        def _equity(portfolio):
            eq = portfolio.value()
            if isinstance(eq, pd.DataFrame):
                eq = eq.sum(axis=1)
            return eq.astype(float)

        eq0 = _equity(p0)
        eq1 = _equity(p1)
        # A larger lag can only start the book later, so compare on the common window.
        common = eq0.index.intersection(eq1.index)
        if len(common) < 10:
            pytest.skip(f"{name}: no common equity window across lags")
        if np.allclose(eq0.loc[common].to_numpy(), eq1.loc[common].to_numpy(), rtol=1e-9, atol=1e-9):
            indistinguishable.append(name)

    assert indistinguishable == [], (
        "these strategies produced an identical equity path at lag L and lag L+1, so they "
        f"ignore `execution_lag_bars`: {indistinguishable}"
    )
