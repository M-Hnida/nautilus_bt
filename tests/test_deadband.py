#!/usr/bin/env python3
"""
Unit Tests for Inertia Deadband & VectorBT NaN Hold Semantics
============================================================
Verifies Robert Carver's inertia deadband churn filter, NaN masking on inactive bars,
and VectorBT `from_orders` position holding behavior.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
import vectorbt as vbt

from vectorflow.core.indicators import apply_inertia_deadband


def test_apply_inertia_deadband_mask_inactive_produces_nans():
    # 5 bars, 2 assets
    dates = pd.date_range("2024-01-01", periods=5, freq="1D")
    weights = pd.DataFrame(
        [
            [0.20, 0.20],
            [0.20, 0.21],  # churn = 0.01 <= 0.05 tolerance -> inactive
            [0.20, 0.22],  # churn = 0.02 <= 0.05 tolerance -> inactive
            [0.30, 0.10],  # churn = |0.3-0.2| + |0.1-0.2| = 0.20 > 0.05 -> active update
            [0.30, 0.10],  # churn = 0.0 -> inactive
        ],
        index=dates,
        columns=["BTC", "ETH"],
    )

    filtered = apply_inertia_deadband(weights, tolerance=0.05, mask_inactive=True)

    # Bar 0: initial active allocation
    assert not np.isnan(filtered.iloc[0].values).any()
    assert np.allclose(filtered.iloc[0].values, [0.20, 0.20])

    # Bar 1 & 2: inactive -> masked with NaN
    assert np.isnan(filtered.iloc[1].values).all()
    assert np.isnan(filtered.iloc[2].values).all()

    # Bar 3: active reallocation
    assert not np.isnan(filtered.iloc[3].values).any()
    assert np.allclose(filtered.iloc[3].values, [0.30, 0.10])

    # Bar 4: inactive -> masked with NaN
    assert np.isnan(filtered.iloc[4].values).all()


def test_vectorbt_from_orders_nan_holds_existing_units():
    # Demonstrates that passing NaN in VectorBT targetpercent orders holds position
    # without generating unnecessary churn or orders.
    dates = pd.date_range("2024-01-01", periods=5, freq="1D")
    closes = pd.DataFrame(
        {
            "BTC": [100.0, 105.0, 102.0, 108.0, 110.0],
            "ETH": [50.0, 52.0, 51.0, 55.0, 54.0],
        },
        index=dates,
    )

    # Continuous repeated target weights (causes rebalance orders every bar on price drift)
    repeated_weights = pd.DataFrame(
        [
            [0.20, 0.20],
            [0.20, 0.20],
            [0.20, 0.20],
            [0.20, 0.20],
            [0.20, 0.20],
        ],
        index=dates,
        columns=["BTC", "ETH"],
    )

    # NaN-masked hold weights
    nan_weights = pd.DataFrame(
        [
            [0.20, 0.20],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [np.nan, np.nan],
        ],
        index=dates,
        columns=["BTC", "ETH"],
    )

    pf_continuous = vbt.Portfolio.from_orders(
        close=closes,
        size=repeated_weights,
        size_type="targetpercent",
        init_cash=25000.0,
        cash_sharing=True,
    )

    pf_nan_hold = vbt.Portfolio.from_orders(
        close=closes,
        size=nan_weights,
        size_type="targetpercent",
        init_cash=25000.0,
        cash_sharing=True,
    )

    # Continuous targets generated rebalance orders on every bar (10 total orders: 2 assets x 5 bars)
    assert pf_continuous.orders.count() == 10

    # NaN-masked targets generated only initial orders on bar 0 (2 total orders: 1 per asset)
    assert pf_nan_hold.orders.count() == 2

    # Initial units held throughout
    assert pf_nan_hold.asset_value().iloc[-1].sum() > 0


def test_deadband_mandatory_exit_emits_zero():
    dates = pd.date_range("2024-01-01", periods=3, freq="1D")
    weights = pd.DataFrame(
        [
            [0.25, 0.25],
            [0.25, 0.25],  # hold
            [0.0, 0.0],    # mandatory risk liquidation
        ],
        index=dates,
        columns=["BTC", "ETH"],
    )

    filtered = apply_inertia_deadband(weights, tolerance=0.05, mask_inactive=True)

    # Bar 0: active [0.25, 0.25]
    assert np.allclose(filtered.iloc[0].values, [0.25, 0.25])
    # Bar 1: hold [NaN, NaN]
    assert np.isnan(filtered.iloc[1].values).all()
    # Bar 2: liquidation to 0.0 must be emitted (churn = 0.50 > 0.05)
    assert not np.isnan(filtered.iloc[2].values).any()
    assert np.allclose(filtered.iloc[2].values, [0.0, 0.0])
