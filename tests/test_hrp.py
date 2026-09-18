#!/usr/bin/env python3
"""
Unit tests for Hierarchical Risk Parity (HRP) module.
"""

import numpy as np
import pandas as pd
import pytest

from vectorflow.core.hrp import (
    compute_correlation_distance,
    compute_hrp_weights,
    quasi_diagonalize,
)


def test_correlation_distance():
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    dist = compute_correlation_distance(corr)
    assert dist[0, 0] == 0.0
    assert dist[1, 1] == 0.0
    expected = np.sqrt(0.5 * (1.0 - 0.5))
    assert np.isclose(dist[0, 1], expected)
    assert np.isclose(dist[1, 0], expected)


def test_hrp_weights_sum_to_one():
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=100, freq="1D")
    returns = pd.DataFrame(
        np.random.randn(100, 5) * 0.02,
        index=dates,
        columns=["BTC", "ETH", "SOL", "AVAX", "LINK"],
    )
    weights = compute_hrp_weights(returns, downside_only=True)
    assert len(weights) == 5
    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= 0.0).all()


def test_hrp_weights_collinear_assets():
    """Verify HRP diversifies properly across collinear asset clusters."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=100, freq="1D")
    base = np.random.randn(100) * 0.02
    # Create 3 highly correlated assets (Cluster A) and 1 independent asset (Cluster B)
    returns = pd.DataFrame(
        {
            "A1": base + np.random.randn(100) * 0.001,
            "A2": base + np.random.randn(100) * 0.001,
            "A3": base + np.random.randn(100) * 0.001,
            "B1": np.random.randn(100) * 0.02,
        },
        index=dates,
    )
    weights = compute_hrp_weights(returns, downside_only=False)
    # Cluster A should not monopolize the portfolio; B1 should get significant weight
    assert weights["B1"] > 0.25
    assert np.isclose(weights.sum(), 1.0)
