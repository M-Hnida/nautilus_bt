#!/usr/bin/env python3
import pytest
import numpy as np
import pandas as pd
from vectorflow.validation.prop_score import (
    compute_prop_score,
    evaluate_daily_returns_for_prop,
    DEFAULT_DD_MAX,
    DEFAULT_DAILY_MAX,
)

def test_compute_prop_score_ranking():
    candidates = [
        {
            "key": "safe_fast_pass",
            "pass_prob": 0.95,
            "max_dd": 0.035,
            "worst_day": 0.012,
            "median_days": 25.0,
            "max_daily_gain": 0.025,
        },
        {
            "key": "safe_slow_pass",
            "pass_prob": 0.85,
            "max_dd": 0.045,
            "worst_day": 0.018,
            "median_days": 75.0,
            "max_daily_gain": 0.020,
        },
        {
            "key": "breached_dd",
            "pass_prob": 0.30,
            "max_dd": 0.065,  # breaches 0.06
            "worst_day": 0.015,
            "median_days": 40.0,
            "max_daily_gain": 0.020,
        },
        {
            "key": "breached_daily",
            "pass_prob": 0.40,
            "max_dd": 0.040,
            "worst_day": 0.035,  # breaches 0.03
            "median_days": 30.0,
            "max_daily_gain": 0.020,
        },
    ]

    ranked = compute_prop_score(candidates)
    assert len(ranked) == 4
    
    # First candidate should pass all constraints and rank #1
    assert ranked[0]["key"] == "safe_fast_pass"
    assert ranked[0]["passed"] is True
    assert ranked[0]["failed_constraints"] == []

    # Second candidate passes but with lower Q_prop due to slower speed and smaller headroom
    assert ranked[1]["key"] == "safe_slow_pass"
    assert ranked[1]["passed"] is True

    # Failed candidates must be ranked below passing candidates and marked failed
    assert ranked[2]["passed"] is False
    assert ranked[3]["passed"] is False
    assert "static_drawdown_breached" in [c for r in ranked if not r["passed"] for c in r["failed_constraints"]]
    assert "daily_loss_limit_breached" in [c for r in ranked if not r["passed"] for c in r["failed_constraints"]]

def test_evaluate_daily_returns_for_prop():
    dates = pd.date_range("2025-01-01", periods=100, freq="1D")
    rng = np.random.default_rng(42)
    # Steady upward drift with small downside volatility
    rets = rng.normal(0.002, 0.005, size=100)
    rets = np.clip(rets, -0.015, 0.025)
    s = pd.Series(rets, index=dates)

    metrics = evaluate_daily_returns_for_prop(s, n_simulations=100, horizon_days=90, seed=42)
    assert "pass_prob" in metrics
    assert "max_dd" in metrics
    assert "worst_day" in metrics
    assert "median_days" in metrics
    assert "max_daily_gain" in metrics
    assert 0.0 <= metrics["pass_prob"] <= 1.0
    assert metrics["worst_day"] <= 0.016
