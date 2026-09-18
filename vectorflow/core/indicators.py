#!/usr/bin/env python3
"""
Quantitative Technical & Statistical Indicators
================================================
Reusable, institutional indicator implementations:
1. Ernie Chan (Machine Trading, 2017):
   - Kalman Filter State-Space Velocity (window-free adaptive trend slope)
2. Perry Kaufman (Trading Systems, 2013):
   - Kaufman Adaptive Moving Average (KAMA) & Efficiency Ratio (ER)
   - Normalized KAMA distance (in ATR units)
3. Larry Connors & Chris Cain (The Alpha Formula, 2019):
   - 2-period RSI for capitulation flush detection
4. Da, Gurun, Warachka (Frog-in-the-Pan, 2014):
   - Information Discreteness (continuous vs jump momentum quality)
5. Robert Carver (Systematic Trading, 2015):
   - Inertia Deadband (churn-filtering turnover buffer)
"""

from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd


def cross_sectional_zscore(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Standardize features cross-sectionally across assets for each timestamp."""
    row_mean = dataframe.mean(axis=1)
    row_std = dataframe.std(axis=1).replace(0.0, np.nan)
    return dataframe.sub(row_mean, axis=0).div(row_std, axis=0).fillna(0.0)


def compute_kalman_velocity(
    series: pd.Series,
    q_ratio: float = 0.05,
) -> Tuple[pd.Series, pd.Series]:
    """
    1D Kalman filter tracking level and velocity (trend slope).
    State vector: x_t = [level, velocity]^T

    Args:
        series: Price series (typically log-price).
        q_ratio: Process noise multiplier (higher = faster adaptation).

    Returns:
        Tuple of (smoothed_level, velocity).
    """
    n = len(series)
    prices = series.to_numpy(dtype=np.float64)

    dt = 1.0
    transition_matrix = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    observation_matrix = np.array([[1.0, 0.0]], dtype=np.float64)

    process_noise = np.array(
        [[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]], dtype=np.float64
    ) * q_ratio
    measurement_noise = np.array([[1.0]], dtype=np.float64)

    state_estimate = np.array([[prices[0]], [0.0]], dtype=np.float64)
    covariance_estimate = np.eye(2, dtype=np.float64) * 1000.0

    levels = np.zeros(n, dtype=np.float64)
    velocities = np.zeros(n, dtype=np.float64)

    for t in range(n):
        # Predict step
        state_pred = transition_matrix @ state_estimate
        cov_pred = transition_matrix @ covariance_estimate @ transition_matrix.T + process_noise

        # Measurement residual
        innovation = np.array([[prices[t]]], dtype=np.float64) - observation_matrix @ state_pred
        innovation_cov = observation_matrix @ cov_pred @ observation_matrix.T + measurement_noise
        kalman_gain = cov_pred @ observation_matrix.T @ np.linalg.inv(innovation_cov)

        # Update step
        state_estimate = state_pred + kalman_gain @ innovation
        covariance_estimate = (np.eye(2) - kalman_gain @ observation_matrix) @ cov_pred

        levels[t] = state_estimate[0, 0]
        velocities[t] = state_estimate[1, 0]

    return pd.Series(levels, index=series.index), pd.Series(velocities, index=series.index)


def compute_kama(
    series: pd.Series,
    er_window: int = 10,
    fast_span: int = 2,
    slow_span: int = 30,
) -> pd.Series:
    """
    Kaufman's Adaptive Moving Average (KAMA).

    Args:
        series: Price series.
        er_window: Efficiency ratio lookback window.
        fast_span: Fastest EMA smoothing span.
        slow_span: Slowest EMA smoothing span.

    Returns:
        KAMA Series.
    """
    change = series.diff(er_window).abs()
    volatility = series.diff().abs().rolling(er_window).sum()
    efficiency_ratio = (change / volatility.replace(0.0, np.nan)).fillna(0.0).clip(0.0, 1.0)

    smoothing_fast = 2.0 / (fast_span + 1.0)
    smoothing_slow = 2.0 / (slow_span + 1.0)
    smooth_constant = (efficiency_ratio * (smoothing_fast - smoothing_slow) + smoothing_slow) ** 2

    kama_values = np.zeros(len(series), dtype=np.float64)
    price_values = series.to_numpy(dtype=np.float64)
    sc_values = smooth_constant.to_numpy(dtype=np.float64)

    if len(series) >= er_window:
        kama_values[er_window - 1] = price_values[er_window - 1]
        for t in range(er_window, len(series)):
            kama_values[t] = kama_values[t - 1] + sc_values[t] * (price_values[t] - kama_values[t - 1])

    return pd.Series(kama_values, index=series.index)


def compute_kama_distance(
    series: pd.Series,
    high: pd.Series,
    low: pd.Series,
    er_window: int = 10,
    atr_window: int = 14,
) -> pd.Series:
    """Normalized distance from KAMA in units of ATR."""
    kama = compute_kama(series, er_window=er_window)
    atr = (high - low).rolling(atr_window).mean()
    distance = (series - kama) / atr.replace(0.0, np.nan)
    return distance.fillna(0.0)


def compute_rsi(series: pd.Series, window: int = 2) -> pd.Series:
    """Relative Strength Index (RSI)."""
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    mean_up = up.ewm(alpha=1.0 / window, adjust=False).mean()
    mean_down = down.ewm(alpha=1.0 / window, adjust=False).mean()
    rs = mean_up / mean_down.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_information_discreteness(series: pd.Series, window: int = 20) -> pd.Series:
    """
    Frog-in-the-Pan Information Discreteness (Da, Gurun, Warachka 2014).
    ID = sgn(Return_L) * (% positive daily returns - % negative daily returns).
    High positive ID signals smooth, continuous institutional accumulation.
    """
    daily_returns = series.pct_change()
    period_return_sign = np.sign(series.pct_change(window))

    positive_share = (daily_returns > 0.0).rolling(window).mean()
    negative_share = (daily_returns < 0.0).rolling(window).mean()

    info_disc = period_return_sign * (positive_share - negative_share)
    return info_disc.fillna(0.0)


def apply_inertia_deadband(
    weights: pd.DataFrame,
    tolerance: float = 0.05,
) -> pd.DataFrame:
    """
    Robert Carver's Inertia Deadband churn filter.
    Only updates portfolio weights when aggregate target drift exceeds tolerance.
    """
    n_bars, n_assets = weights.shape
    weights_in = weights.to_numpy(dtype=np.float64)
    weights_out = np.zeros_like(weights_in)
    current_weights = np.zeros(n_assets, dtype=np.float64)

    for t in range(n_bars):
        target = weights_in[t]
        churn = np.sum(np.abs(target - current_weights))
        if churn > tolerance:
            current_weights = target.copy()
        weights_out[t] = current_weights

    return pd.DataFrame(weights_out, index=weights.index, columns=weights.columns)
