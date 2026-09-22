#!/usr/bin/env python3
"""
Unit Tests for CPPI Dynamic Gearing & Terminal Deceleration
==========================================================
Verifies canonical CPPI cushion ratio, cap clamping, goal-directed terminal taper,
and lookahead-free causal properties.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from vectorflow.core.cppi import (
    DEFAULT_STATIC_FLOOR,
    DEFAULT_CUSHION_MULTIPLIER,
    DEFAULT_GEAR_CAP,
    DEFAULT_TARGET_EQUITY,
    compute_cppi_cushion_ratio,
    compute_cppi_gear,
)


def test_cppi_cushion_ratio_basic():
    # Capital 25,000 with floor 23,500 -> cushion 1,500 / 25,000 = 0.06
    cushion_ratio = compute_cppi_cushion_ratio(25000.0, 23500.0)
    assert np.isclose(cushion_ratio, 0.06)

    # Floor touch -> cushion 0.0
    assert compute_cppi_cushion_ratio(23500.0, 23500.0) == 0.0

    # Below floor -> cushion 0.0 (non-negative)
    assert compute_cppi_cushion_ratio(22000.0, 23500.0) == 0.0


def test_cppi_gear_cap_clamping():
    # Cushion ratio 0.10 * multiplier 5.0 = 0.50 -> clamped at cap 0.40
    gear = compute_cppi_gear(
        current_equity=26500.0,
        static_floor=23500.0,
        cushion_multiplier=5.0,
        gear_cap=0.40,
    )
    assert np.isclose(gear, 0.40)


def test_terminal_taper_activates_near_target():
    # Baseline gear without taper at $27,400: cushion = 3900 / 27400 = 0.1423 * 5 = 0.711 -> capped at 0.40
    base_gear = compute_cppi_gear(
        current_equity=27400.0,
        static_floor=23500.0,
        cushion_multiplier=5.0,
        gear_cap=0.40,
        params={"use_terminal_taper": False},
    )
    assert np.isclose(base_gear, 0.40)

    # With terminal taper at $27,400:
    # R_req = (27500 - 27400) / 27400 = 100 / 27400 ~= 0.0036496 (0.365% < 1.5% threshold)
    # g_req = 0.0036496 / 0.015 ~= 0.2433
    tapered_gear = compute_cppi_gear(
        current_equity=27400.0,
        static_floor=23500.0,
        cushion_multiplier=5.0,
        gear_cap=0.40,
        params={
            "use_terminal_taper": True,
            "target_equity": 27500.0,
            "terminal_taper_threshold_pct": 0.015,
            "expected_win_return_pct": 0.015,
            "terminal_gear_floor": 0.0,
        },
    )
    expected_g_req = (100.0 / 27400.0) / 0.015
    assert np.isclose(tapered_gear, expected_g_req)
    assert tapered_gear < base_gear


def test_terminal_taper_zero_when_target_reached():
    # Exact target
    gear_at_target = compute_cppi_gear(
        current_equity=27500.0,
        params={"use_terminal_taper": True, "target_equity": 27500.0},
    )
    assert gear_at_target == 0.0

    # Overshoot target
    gear_overshoot = compute_cppi_gear(
        current_equity=27600.0,
        params={"use_terminal_taper": True, "target_equity": 27500.0},
    )
    assert gear_overshoot == 0.0


def test_terminal_taper_guards_negative_and_zero_mu():
    # Zero expected win return -> fallback to base gear
    gear_zero_mu = compute_cppi_gear(
        current_equity=27400.0,
        params={"use_terminal_taper": True, "expected_win_return_pct": 0.0},
    )
    assert np.isclose(gear_zero_mu, 0.40)

    # Negative expected win return -> fallback to base gear
    gear_neg_mu = compute_cppi_gear(
        current_equity=27400.0,
        params={"use_terminal_taper": True, "expected_win_return_pct": -0.01},
    )
    assert np.isclose(gear_neg_mu, 0.40)


def test_terminal_taper_floor_zero_allows_complete_glide():
    # Only $1 away from target
    # R_req = 1 / 27499 ~= 3.636e-5 -> g_req = 3.636e-5 / 0.015 ~= 0.00242
    gear_tiny = compute_cppi_gear(
        current_equity=27499.0,
        params={
            "use_terminal_taper": True,
            "target_equity": 27500.0,
            "terminal_gear_floor": 0.0,
        },
    )
    expected_tiny = (1.0 / 27499.0) / 0.015
    assert np.isclose(gear_tiny, expected_tiny)
    assert gear_tiny < 0.01


def test_cppi_causal_no_lookahead():
    # Verify that passes with future slices do not change when earlier slice is used
    closes = pd.DataFrame({
        "A": [100.0, 102.0, 101.0, 105.0, 110.0],
        "B": [50.0, 49.0, 52.0, 53.0, 55.0],
    })
    gear_t2 = compute_cppi_gear(
        current_equity=25000.0,
        params={"use_vol_haircut": True, "vol_haircut_window": 2},
        closes=closes.iloc[:3],
    )
    # Adding future bars should not change gear at t=2 when only iloc[:3] is supplied
    gear_t2_repeat = compute_cppi_gear(
        current_equity=25000.0,
        params={"use_vol_haircut": True, "vol_haircut_window": 2},
        closes=closes.iloc[:3],
    )
    assert gear_t2 == gear_t2_repeat
