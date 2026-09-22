#!/usr/bin/env python3
"""
Funding-Cost Correctness Tests
==============================
Locks the two failures that made every funding number in this repo wrong:

1. AGGREGATION (factor 8). The source files quote ONE rate per 8h funding block and
   broadcast it to the 8 hours of that block, so `series.resample("1D").sum()` counts
   each of the 3 daily settlements 8 times. BTC funding read 58.8%/yr instead of ~7.3%/yr.
2. APPLICATION (silent no-op). `use_funding` was a keyword argument instead of a config
   key, and the resulting `portfolio._funding_pnl` was consumed by nothing -- so funding
   was never charged, and a config that set `use_funding: false` was controlling nothing.

Each test below fails if either failure is reintroduced.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from vectorflow.strategies import STRATEGIES
from vectorflow.validation.funding_ledger import (
    FUNDING_PERIODS_PER_DAY,
    aggregate_funding_rates,
    funding_adjusted_closes,
    resample_funding_to_daily,
)


def _broadcast_blocks(blocks: list[float], start: str = "2024-01-01") -> pd.Series:
    """One hourly series carrying one rate per 8h block, broadcast over its 8 hours."""
    index = pd.date_range(start, periods=8 * len(blocks), freq="1h", tz="UTC")
    values = np.repeat(np.asarray(blocks, dtype=float), 8)
    return pd.Series(values, index=index, name="funding")


def test_daily_aggregation_is_not_the_naive_row_sum():
    """A broadcast rate must be counted once per settlement, not once per hour."""
    rates = _broadcast_blocks([0.0001, 0.0002, 0.0003])
    daily = aggregate_funding_rates(rates, "1D")

    assert FUNDING_PERIODS_PER_DAY == 3
    assert float(daily.iloc[0]) == pytest.approx(0.0006, abs=1e-12)
    naive = float(rates.resample("1D").sum().iloc[0])
    assert naive == pytest.approx(8.0 * 0.0006, abs=1e-12)
    assert float(daily.iloc[0]) == pytest.approx(naive / 8.0, rel=1e-12)


def test_eight_hour_aggregation_returns_the_block_rate():
    rates = _broadcast_blocks([0.0001, -0.0004])
    per_block = aggregate_funding_rates(rates, "8h")
    assert float(per_block.iloc[0]) == pytest.approx(0.0001, abs=1e-12)
    assert float(per_block.iloc[1]) == pytest.approx(-0.0004, abs=1e-12)


def test_rate_convention_on_rows_that_vary_within_a_block():
    """The column is a RATE per hour charged at 3 settlements/day, not an hourly amount.

    A block whose rows are not all equal (the 1-hour labelling jitter seen on ~29% of
    real blocks) is collapsed to its mean rate rather than summed row by row.
    """
    index = pd.date_range("2024-01-01", periods=24, freq="1h", tz="UTC")
    rates = pd.Series(np.arange(1, 25, dtype=float) * 1e-6, index=index)
    daily = aggregate_funding_rates(rates, "1D")

    assert float(daily.iloc[0]) == pytest.approx(3.0 * float(rates.mean()), rel=1e-12)
    assert float(daily.iloc[0]) != pytest.approx(float(rates.sum()), rel=1e-6)


def test_resample_funding_to_daily_returns_tz_naive_daily_frame():
    rates = _broadcast_blocks([0.0001, 0.0002, 0.0003])
    daily = resample_funding_to_daily(rates.to_frame("BTCUSDT"))

    assert list(daily.columns) == ["BTCUSDT"]
    assert daily.index.tz is None
    assert float(daily.iloc[0, 0]) == pytest.approx(0.0006, abs=1e-12)


def test_adjusted_closes_charge_a_long_and_credit_a_short():
    index = pd.date_range("2024-01-01", periods=4, freq="1D", tz="UTC")
    closes = pd.DataFrame({"LONGA": 100.0, "SHORTA": 100.0}, index=index)
    funding = pd.DataFrame({"LONGA": 0.01, "SHORTA": 0.02}, index=index)

    adjusted = funding_adjusted_closes(closes, funding)

    assert float(adjusted["LONGA"].iloc[-1]) == pytest.approx(100.0 * 0.99**4, rel=1e-12)
    assert float(adjusted["SHORTA"].iloc[-1]) == pytest.approx(100.0 * 0.98**4, rel=1e-12)
    # A short position profits when the marked series decays, i.e. it receives funding.
    assert float(adjusted["SHORTA"].iloc[-1]) < float(adjusted["LONGA"].iloc[-1])


def test_adjusted_closes_are_a_no_op_without_funding():
    index = pd.date_range("2024-01-01", periods=3, freq="1D", tz="UTC")
    closes = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=index)
    zero = pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=index)
    assert funding_adjusted_closes(closes, zero).equals(closes)


def test_every_registered_strategy_is_wired_for_funding():
    """Guard against the silent no-op: each strategy must READ the config key and CHARGE it.

    Source-level on purpose -- a behavioural run of all four strategies would be far too
    heavy for the regression suite, and the failure mode being guarded against is exactly
    "the code path is never reached".
    """
    unwired = []
    for name in sorted(STRATEGIES):
        module = inspect.getmodule(STRATEGIES[name])
        source = inspect.getsource(module)
        if "use_funding" not in source or "funding_adjusted_closes" not in source:
            unwired.append(name)
    assert unwired == [], (
        "these strategies do not read `use_funding` and apply `funding_adjusted_closes`, "
        f"so their funding accounting is a silent no-op: {unwired}"
    )


def test_daily_multi_factor_equity_is_net_of_funding():
    """End-to-end: identical signals, but the funded run must end lower for a long book."""
    from vectorflow.strategies.daily_multi_factor import create_portfolio

    dates = pd.date_range("2024-01-01", periods=120, freq="1D", tz="UTC")
    np.random.seed(7)
    data = {}
    for symbol in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        rets = np.random.normal(0.002, 0.03, size=len(dates))
        price = 100.0 * np.exp(np.cumsum(rets))
        data[symbol] = pd.DataFrame(
            {
                "open": price * 0.99,
                "high": price * 1.02,
                "low": price * 0.98,
                "close": price,
                "volume": np.random.uniform(1000, 5000, size=len(dates)),
                # 8h broadcasts carrying 10 bp per settlement -> 30 bp/day on notional.
                "funding": 0.001,
            },
            index=dates,
        )

    params = {
        "timeframe": "1D",
        "lookback_fast": 5,
        "lookback_slow": 15,
        "trend_window": 20,
        "funding_window": 3,
        "volume_vol_window": 10,
        "volatility_window": 20,
        "btc_regime_window": 30,
        "rebalance_tolerance": 0.08,
        "fee_rate": 0.0002,
        "slippage": 0.0001,
        "initial_cash": 10000.0,
    }

    def ending_equity(use_funding: bool) -> float:
        pf = create_portfolio(data, dict(params, use_funding=use_funding))
        value = pf.value()
        series = value.sum(axis=1) if isinstance(value, pd.DataFrame) else value
        return float(series.iloc[-1])

    without = ending_equity(False)
    with_funding = ending_equity(True)

    assert without > 0.0
    assert with_funding < without, "the funded run must be lower for a net-long perp book"
    # 30 bp/day on a fully deployed book would be brutal; the book deploys a fraction of
    # equity, so the drag must stay a small fraction of the unfunded result rather than
    # wiping it out -- this is the sanity check against a reinstated factor-8 error.
    drag_share = (without - with_funding) / without
    assert 0.0 < drag_share < 0.25, f"implausible funding drag: {drag_share:.1%}"
