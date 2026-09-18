#!/usr/bin/env python3
"""Tests for the Pivot Trend strategy (causal port of ChartPrime Pine v6)."""

import numpy as np
import pandas as pd
import pytest
import vectorbt as vbt

from vectorflow.strategies.pivot_trend import (
    compute_atr_pctile_filter,
    compute_atr_ratio_filter,
    compute_efficiency_ratio,
    compute_trend,
    compute_vol_regime_gate,
    confirmed_pivots,
    create_portfolio,
    funding_adjusted_price,
)


def synthetic_ohlcv(n: int = 3000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.4, n)
    # embed a clear uptrend then downtrend so pivots and trend flips exist
    drift = np.concatenate([np.linspace(-0.2, 0.6, n // 2), np.linspace(0.6, -0.5, n - n // 2)])
    close = 100.0 * np.exp(np.cumsum(steps * 0.01 + drift * 0.01))
    high = close * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.002, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"open": close, "high": high, "low": low,
                         "close": close, "volume": 100.0}, index=idx)


def test_confirmed_pivots_require_confirmation_lag():
    """A pivot at bar p must be NaN before bar p + right_bars and appear at it."""
    idx = pd.date_range("2024-01-01", periods=200, freq="15min", tz="UTC")
    src = pd.Series(np.linspace(0, 1, 200), index=idx)
    src.iloc[100] = 5.0  # isolated spike at bar 100
    left, right = 10, 10
    pivots = confirmed_pivots(src, left, right, is_high=True)
    assert np.isnan(pivots.iloc[99])
    assert np.isnan(pivots.iloc[105])  # before confirmation
    assert pivots.iloc[100 + right] == 5.0  # confirmed exactly at p + right
    assert pivots.dropna().shape[0] == 1


def test_trend_is_causal_against_future_data():
    """Appending future bars must not change any past trend value."""
    df = synthetic_ohlcv(3000, seed=11)
    left, right, atr_len, offset = 20, 20, 200, 2.0
    trend_full = compute_trend(df["high"], df["low"], df["close"], left, right, atr_len, offset)

    df_truncated = df.iloc[:2500].copy()
    trend_trunc = compute_trend(df_truncated["high"], df_truncated["low"],
                                df_truncated["close"], left, right, atr_len, offset)
    np.testing.assert_array_equal(trend_trunc.to_numpy(), trend_full.iloc[:2500].to_numpy())


def test_trend_values_and_long_only():
    df = synthetic_ohlcv(4000, seed=3)
    trend = compute_trend(df["high"], df["low"], df["close"], 20, 20, 200, 2.0)
    assert set(np.unique(trend.to_numpy())).issubset({-1.0, 0.0, 1.0})
    assert (trend != 0).mean() > 0.5  # not stuck in warmup

    pf = create_portfolio({"BTCUSDT": df}, {"direction": "long_only", "atr_window": 100})
    assert isinstance(pf, vbt.Portfolio)
    assert float(pf.stats()["Total Trades"]) > 0

    pf_ls = create_portfolio({"BTCUSDT": df}, {"direction": "long_short", "atr_window": 100})
    assert isinstance(pf_ls, vbt.Portfolio)


def test_create_portfolio_insufficient_history_raises():
    df = synthetic_ohlcv(100)
    with pytest.raises(ValueError):
        create_portfolio({"BTCUSDT": df}, {})


def test_funding_adjusted_price_monotonic_drag():
    idx = pd.date_range("2024-01-01", periods=4, freq="15min", tz="UTC")
    close = pd.Series([100.0, 100.0, 100.0, 100.0], index=idx)
    funding = pd.Series([0.0, 0.01, 0.0, 0.0], index=idx)
    adj = funding_adjusted_price(close, funding)
    assert adj.iloc[0] == 100.0
    assert adj.iloc[1] == pytest.approx(99.0)
    assert adj.iloc[2] == pytest.approx(99.0)  # accrual persists
    assert adj.iloc[3] == pytest.approx(99.0)


def test_efficiency_ratio_bounds():
    df = synthetic_ohlcv(1000, seed=5)
    er = compute_efficiency_ratio(df["close"], 96)
    assert er.between(0.0, 1.0).all()
    # a straight line has ER = 1
    line = pd.Series(np.arange(500, dtype=float),
                     index=pd.date_range("2024-01-01", periods=500, freq="15min", tz="UTC"))
    assert compute_efficiency_ratio(line, 96).iloc[-1] == pytest.approx(1.0)


def test_overlays_change_but_do_not_break_portfolio():
    df = synthetic_ohlcv(4000, seed=9)
    params = {"use_sma50_gate": True, "regime_window_days": 10, "target_vol": 0.15,
              "use_er_filter": True, "er_window": 96, "er_threshold": 0.1,
              "use_kelly": True, "kelly_window_days": 30, "atr_window": 100,
              "use_atr_ratio_filter": True, "atr_ratio_fast": 48, "atr_ratio_slow": 192,
              "use_atr_pctile_filter": True, "atr_pctile_atr_window": 48,
              "atr_pctile_window": 960, "atr_pctile_floor": 0.25}
    pf = create_portfolio({"BTCUSDT": df}, params)
    assert isinstance(pf, vbt.Portfolio)
    assert float(pf.stats()["Total Trades"]) > 0


def test_atr_chop_filters_domain_and_causality():
    """Chop filters are {0,1}, zero during warmup, and causal (past-stable)."""
    df = synthetic_ohlcv(4000, seed=13)

    ratio = compute_atr_ratio_filter(df["high"], df["low"], df["close"], 48, 192, 0.9)
    pctile = compute_atr_pctile_filter(df["high"], df["low"], df["close"], 48, 960, 0.25)

    for gate in (ratio, pctile):
        assert set(np.unique(gate.to_numpy())).issubset({0.0, 1.0})
        assert gate.iloc[:190].eq(0).all()  # warmup (ATR 192 + min_periods) -> no trading
        assert gate.mean() > 0.2  # not permanently blocking

    # causality: truncating future bars leaves past gate values unchanged
    ratio_trunc = compute_atr_ratio_filter(df["high"].iloc[:3000], df["low"].iloc[:3000],
                                           df["close"].iloc[:3000], 48, 192, 0.9)
    np.testing.assert_array_equal(ratio_trunc.to_numpy(), ratio.iloc[:3000].to_numpy())


def test_vol_regime_gate_hysteresis():
    """Schmitt gate enters quiet in sustained low-vol blocks and exits on vol return."""
    # alternating 5-day vol regimes: quiet (0.05% moves) / loud (1% moves)
    bars, rng = [], np.random.default_rng(21)
    for _ in range(10):  # 10 cycles x 10 days = 100 days
        bars += list(rng.normal(0, 0.0005, 5 * 96))   # 5 quiet days
        bars += list(rng.normal(0, 0.01, 5 * 96))     # 5 loud days
    close = pd.Series(100.0 * np.exp(np.cumsum(bars)),
                      index=pd.date_range("2024-01-01", periods=len(bars), freq="15min", tz="UTC"))

    gate = compute_vol_regime_gate(close, 96, 30, 0.40, 3, 0.60, 2)

    assert set(np.unique(gate.to_numpy())).issubset({0.0, 1.0})
    assert gate.nunique() == 2                       # visits both states
    toggles = int((gate.diff().fillna(0) != 0).sum())
    # 10 cycles -> ~1 enter + 1 exit each; hysteresis bounds it well below 40
    assert toggles <= 40
    assert 0.05 < gate.mean() < 0.95                 # blocks something, not everything

    # causality: past gate values unchanged when future bars are appended
    gate_trunc = compute_vol_regime_gate(close.iloc[:5000], 96, 30, 0.40, 3, 0.60, 2)
    np.testing.assert_array_equal(gate_trunc.to_numpy(), gate.iloc[:5000].to_numpy())
