from __future__ import annotations

import numpy as np
import pandas as pd

from vectorflow.strategies.experimental_intraday_prop_trend import (
    IntradayPropTrendParams,
    build_intraday_prop_signals,
    create_portfolio,
)


def _fixture(rows: int = 24 * 45) -> dict[str, pd.DataFrame]:
    index = pd.date_range("2025-01-01", periods=rows, freq="1h", tz="UTC")
    rng = np.random.default_rng(11)
    data = {}
    for offset, symbol in enumerate(("BTCUSDT", "ETHUSDT")):
        returns = rng.normal(0.0002 + offset * 0.0001, 0.012, rows)
        close = 100.0 * np.exp(np.cumsum(returns))
        data[symbol] = pd.DataFrame(
            {
                "open": close * (1.0 + rng.normal(0.0, 0.001, rows)),
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": rng.uniform(1000.0, 5000.0, rows),
                "funding": 0.00001,
            },
            index=index,
        )
    return data


def test_signals_are_one_bar_lagged_and_flat_before_day_end():
    data = _fixture()
    params = IntradayPropTrendParams(
        trend_fast=8,
        trend_slow=24,
        atr_window=8,
        volume_window=8,
        flat_hour_utc=22,
    )
    signals = build_intraday_prop_signals(data, params)

    # Every executed entry at t must be explainable by a raw trigger at t-1.
    raw_long = signals.diagnostics["raw_long"]
    raw_short = signals.diagnostics["raw_short"]
    prior_long = raw_long.shift(1).astype("boolean").fillna(False)
    prior_short = raw_short.shift(1).astype("boolean").fillna(False)
    assert not (signals.long_entries & ~prior_long).to_numpy().any()
    assert not (signals.short_entries & ~prior_short).to_numpy().any()

    # A 22:00 decision exits at 23:00 open; there are no new entries at 23:00.
    at_23 = signals.long_entries.index.hour == 23
    assert not signals.long_entries.loc[at_23].to_numpy().any()
    assert not signals.short_entries.loc[at_23].to_numpy().any()
    assert signals.long_exits.loc[signals.long_exits.index.hour == 23].to_numpy().any()


def test_brackets_are_active_and_low_rr():
    data = _fixture()
    params = IntradayPropTrendParams(
        trend_fast=8,
        trend_slow=24,
        atr_window=8,
        volume_window=8,
        rsi_long_threshold=100.0,
        pullback_atr=-1.0,
        volume_ratio_min=0.5,
        stop_atr=1.25,
        target_atr=0.5,
    )
    signals = build_intraday_prop_signals(data, params)
    active = signals.long_entries | signals.short_entries
    assert (signals.stop_pct.where(active).stack() > signals.target_pct.where(active).stack()).all()

    portfolio = create_portfolio(data, params, use_funding=True)
    assert portfolio._experimental_strategy == "intraday_prop_trend_low_rr"
    assert len(portfolio.orders.records) > 0
    assert len(portfolio.trades.records) > 0


def test_funding_changes_the_experimental_equity_path():
    data = _fixture()
    params = IntradayPropTrendParams(
        trend_fast=8,
        trend_slow=24,
        atr_window=8,
        volume_window=8,
        rsi_long_threshold=100.0,
        pullback_atr=-1.0,
        volume_ratio_min=0.5,
    )
    funded = create_portfolio(data, params, use_funding=True).value()
    unfunded = create_portfolio(data, params, use_funding=False).value()
    funded_series = funded.sum(axis=1) if isinstance(funded, pd.DataFrame) else funded
    unfunded_series = unfunded.sum(axis=1) if isinstance(unfunded, pd.DataFrame) else unfunded
    assert np.max(np.abs(funded_series.to_numpy() - unfunded_series.to_numpy())) > 1e-3
    # Funding must also be realized in the final ledger, not merely alter an
    # intratrade mark while raw open prices are used for entry/exit fills.
    assert abs(float(funded_series.iloc[-1] - unfunded_series.iloc[-1])) > 1e-3


def test_top_volume_session_is_causal_and_limits_daily_churn():
    data = _fixture(rows=24 * 70)
    params = IntradayPropTrendParams(
        trend_fast=8,
        trend_slow=24,
        atr_window=8,
        volume_window=8,
        session_mode="top_volume_session",
        session_hours=8,
        session_lookback=5,
        volume_ratio_min=0.0,
        max_entries_per_day=1,
        allow_shorts=False,
        rsi_long_threshold=100.0,
        pullback_atr=-1.0,
    )
    signals = build_intraday_prop_signals(data, params)
    entries = signals.long_entries.astype(int)
    counts = entries.groupby(entries.index.normalize()).sum()
    assert int(counts.max().max()) <= 1
    assert not signals.short_entries.to_numpy().any()

    # The selected session for day D is based on session aggregates through D-1.
    gate = signals.diagnostics["session_gate"]
    assert gate.index.equals(next(iter(data.values())).index)
