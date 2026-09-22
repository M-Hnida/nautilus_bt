#!/usr/bin/env python3
"""
Unit Tests for Downside Jump Ratio (DJR) & Intraday Realized Semi-Variance
========================================================================
Verifies DJR computation on synthetic hourly panels, 0/0 neutral volatility guard (0.50),
exposure-weighted portfolio aggregation, causal .shift(1) lag, and throttle scale mapping.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from vectorflow.core.indicators import (
    compute_downside_jump_ratio,
    compute_djr_scale,
)


def test_downside_jump_ratio_known_synthetic_series():
    # 2 days of hourly data (48 hours)
    hourly_index = pd.date_range("2024-01-01 00:00:00", periods=48, freq="1h")
    daily_index = pd.date_range("2024-01-01", periods=2, freq="1D")

    # Day 1: strictly decreasing (only downside semi-variance -> DJR = 1.0)
    # Day 2: strictly increasing (only upside semi-variance -> DJR = 0.0)
    px_day1 = 100.0 - np.linspace(0, 10, 24)
    px_day2 = 90.0 + np.linspace(0, 10, 24)
    px = np.concatenate([px_day1, px_day2])

    df_hourly = pd.DataFrame({"close": px}, index=hourly_index)
    djr = compute_downside_jump_ratio(
        hourly_df_dict={"ASSET": df_hourly},
        daily_index=daily_index,
        window_days=1,
    )

    # Causal shift guarantee:
    # Bar 0 (2024-01-01): has no prior day, filled with 0.50 neutral
    assert np.isclose(djr.iloc[0], 0.50)

    # Bar 1 (2024-01-02): receives day 1 measurement (strictly negative returns -> 1.0)
    assert np.isclose(djr.iloc[1], 1.0)


def test_downside_jump_ratio_zero_volatility_neutral_guard():
    # Completely flat series (0 total realized semi-variance -> 0/0 indeterminate)
    hourly_index = pd.date_range("2024-01-01 00:00:00", periods=48, freq="1h")
    daily_index = pd.date_range("2024-01-01", periods=2, freq="1D")

    df_flat = pd.DataFrame({"close": np.full(48, 100.0)}, index=hourly_index)
    djr = compute_downside_jump_ratio(
        hourly_df_dict={"ASSET": df_flat},
        daily_index=daily_index,
        window_days=1,
    )

    # Both bars should evaluate to the symmetric neutral value of 0.50
    assert np.isclose(djr.iloc[0], 0.50)
    assert np.isclose(djr.iloc[1], 0.50)


def test_downside_jump_ratio_exposure_weighted():
    # 2 assets: A has strictly down returns (DJR=1.0), B has strictly up returns (DJR=0.0)
    hourly_index = pd.date_range("2024-01-01 00:00:00", periods=48, freq="1h")
    daily_index = pd.date_range("2024-01-01", periods=2, freq="1D")

    df_a = pd.DataFrame({"close": 100.0 - np.linspace(0, 10, 48)}, index=hourly_index)
    df_b = pd.DataFrame({"close": 100.0 + np.linspace(0, 10, 48)}, index=hourly_index)

    # Portfolio holds 75% A and 25% B on day 0
    weights = pd.DataFrame(
        [
            [0.75, 0.25],
            [0.75, 0.25],
        ],
        index=daily_index,
        columns=["A", "B"],
    )

    djr = compute_downside_jump_ratio(
        hourly_df_dict={"A": df_a, "B": df_b},
        daily_index=daily_index,
        weights=weights,
        window_days=1,
    )

    # Bar 1 receives Day 0's exposure-weighted DJR:
    # 0.75 * 1.0 + 0.25 * 0.0 = 0.75
    assert np.isclose(djr.iloc[1], 0.75)


def test_djr_scale_monotonic_penalty():
    djr_vals = pd.Series([0.50, 0.65, 0.70, 0.80, 0.90, 1.00])
    scales = compute_djr_scale(djr_vals, threshold=0.65, min_scale=0.50)

    # At or below threshold: 1.0 (no penalty)
    assert scales.iloc[0] == 1.0
    assert scales.iloc[1] == 1.0

    # Above threshold: monotonic decrease
    assert scales.iloc[2] < 1.0
    assert scales.iloc[3] < scales.iloc[2]
    assert scales.iloc[4] == 0.50  # 1.0 - 2.0 * (0.90 - 0.65) = 1.0 - 0.50 = 0.50
    assert scales.iloc[5] == 0.50  # clipped at min_scale
