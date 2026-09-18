#!/usr/bin/env python3
"""
Adaptive Trend & Mean Reversion Strategy (ATMR)
==============================================
Multi-book quantitative synthesis combining:
1. Ernie Chan (Machine Trading, 2017):
   - Kalman Filter Adaptive State-Space Velocity (window-free trend velocity)
2. Perry Kaufman (Trading Systems, 2013):
   - KAMA Efficiency Ratio Noise Filter (flattens during chop, eliminating whipsaw)
3. Structural Carry Premia:
   - Perpetual Funding Rate Carry Tilt (harvests carry, avoids crowded longs)
4. Larry Connors & Chris Cain (The Alpha Formula, 2019):
   - Tactical Capitulation Flush Mean-Reversion Engine (RSI(2) oversold bounce hedge)
5. Robert Carver (Systematic Trading, 2015):
   - Inverse-volatility risk parity sizing & 5% inertia deadband (churn control)
6. Execution:
   - Causal 1-bar execution lag (.shift(1)), realistic taker fees and slippage
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.indicators import (
    apply_inertia_deadband,
    compute_kalman_velocity,
    compute_kama_distance,
    compute_rsi,
    cross_sectional_zscore,
)

# Strategy Defaults
DEFAULT_TIMEFRAME = "1D"
DEFAULT_GROSS_EXPOSURE = 0.30
DEFAULT_TOP_ASSETS_COUNT = 3
DEFAULT_KALMAN_Q_RATIO = 0.05
DEFAULT_KAMA_ER_WINDOW = 10
DEFAULT_FLUSH_RSI_WINDOW = 2
DEFAULT_FLUSH_RSI_THRESHOLD = 10.0
DEFAULT_FLUSH_ALLOCATION_SHARE = 0.25
DEFAULT_MACRO_REGIME_WINDOW = 50
DEFAULT_REBALANCE_TOLERANCE = 0.05
DEFAULT_FEE_RATE = 0.00055
DEFAULT_SLIPPAGE = 0.0001
DEFAULT_INITIAL_CASH = 10000.0


def extract_aligned_panels(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    timeframe: str = DEFAULT_TIMEFRAME,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract aligned close, high, low, and funding panels resampled to timeframe."""
    freq_rule = timeframe.upper() if timeframe.lower() == "1d" else timeframe.lower()

    if isinstance(data, dict):
        closes_dict: Dict[str, pd.Series] = {}
        highs_dict: Dict[str, pd.Series] = {}
        lows_dict: Dict[str, pd.Series] = {}
        fundings_dict: Dict[str, pd.Series] = {}

        for symbol, df in data.items():
            df_copy = df.copy()
            if not isinstance(df_copy.index, pd.DatetimeIndex):
                df_copy.index = pd.to_datetime(df_copy.index, utc=True)
            elif df_copy.index.tz is None:
                df_copy.index = df_copy.index.tz_localize("UTC")

            closes_dict[symbol] = df_copy["close"].resample(freq_rule).last()
            highs_dict[symbol] = df_copy["high"].resample(freq_rule).max() if "high" in df_copy else closes_dict[symbol]
            lows_dict[symbol] = df_copy["low"].resample(freq_rule).min() if "low" in df_copy else closes_dict[symbol]
            fundings_dict[symbol] = df_copy["funding"].resample(freq_rule).sum() if "funding" in df_copy else pd.Series(0.0, index=closes_dict[symbol].index)

        closes = pd.DataFrame(closes_dict).dropna()
        highs = pd.DataFrame(highs_dict).reindex(closes.index).ffill()
        lows = pd.DataFrame(lows_dict).reindex(closes.index).ffill()
        fundings = pd.DataFrame(fundings_dict).reindex(closes.index).fillna(0.0)
        return closes, highs, lows, fundings

    elif isinstance(data, pd.DataFrame):
        df_copy = data.copy()
        if not isinstance(df_copy.index, pd.DatetimeIndex):
            df_copy.index = pd.to_datetime(df_copy.index, utc=True)
        elif df_copy.index.tz is None:
            df_copy.index = df_copy.index.tz_localize("UTC")

        c = df_copy[["close"]].resample(freq_rule).last().dropna()
        h = df_copy[["high"]].resample(freq_rule).max().reindex(c.index) if "high" in df_copy else c
        l = df_copy[["low"]].resample(freq_rule).min().reindex(c.index) if "low" in df_copy else c
        f = df_copy[["funding"]].resample(freq_rule).sum().reindex(c.index).fillna(0.0) if "funding" in df_copy else pd.DataFrame(0.0, index=c.index, columns=c.columns)
        return c, h, l, f

    raise TypeError(f"Unsupported data structure: {type(data)}")


def create_portfolio(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Instantiate VectorBT Portfolio for the Adaptive Trend & Mean Reversion Strategy.

    Args:
        data: Dict of DataFrames or single DataFrame
        params: Strategy configuration dictionary
        **kwargs: Additional arguments for vbt.Portfolio.from_orders

    Returns:
        vbt.Portfolio backtest instance
    """
    if params is None:
        params = {}

    timeframe = str(params.get("timeframe", DEFAULT_TIMEFRAME)).upper()
    gross_exposure = float(params.get("gross_exposure", DEFAULT_GROSS_EXPOSURE))
    top_assets_count = int(params.get("top_assets_count", DEFAULT_TOP_ASSETS_COUNT))
    kalman_q = float(params.get("kalman_q_ratio", DEFAULT_KALMAN_Q_RATIO))
    kama_window = int(params.get("kama_er_window", DEFAULT_KAMA_ER_WINDOW))
    flush_window = int(params.get("flush_rsi_window", DEFAULT_FLUSH_RSI_WINDOW))
    flush_thresh = float(params.get("flush_rsi_threshold", DEFAULT_FLUSH_RSI_THRESHOLD))
    flush_share = float(params.get("flush_allocation_share", DEFAULT_FLUSH_ALLOCATION_SHARE))
    macro_window = int(params.get("macro_regime_window", DEFAULT_MACRO_REGIME_WINDOW))
    rebalance_tolerance = float(params.get("rebalance_tolerance", DEFAULT_REBALANCE_TOLERANCE))
    fee_rate = float(params.get("fee_rate", DEFAULT_FEE_RATE))
    slippage = float(params.get("slippage", DEFAULT_SLIPPAGE))
    initial_cash = float(params.get("initial_cash", DEFAULT_INITIAL_CASH))

    closes, highs, lows, fundings = extract_aligned_panels(data, timeframe=timeframe)
    asset_names = list(closes.columns)
    asset_returns = closes.pct_change().fillna(0.0)

    # 1. Ernie Chan Kalman state-space velocity
    kalman_velocities = pd.DataFrame(index=closes.index, columns=asset_names, dtype=np.float64)
    for asset in asset_names:
        _, vel = compute_kalman_velocity(np.log(closes[asset]), q_ratio=kalman_q)
        vol20 = asset_returns[asset].rolling(20).std().replace(0.0, np.nan)
        kalman_velocities[asset] = (vel / vol20).fillna(0.0)

    # 2. Perry Kaufman KAMA distance (noise-dampened trend)
    kama_distances = pd.DataFrame(index=closes.index, columns=asset_names, dtype=np.float64)
    for asset in asset_names:
        kama_distances[asset] = compute_kama_distance(closes[asset], highs[asset], lows[asset], er_window=kama_window)

    # 3. Perpetual funding carry tilt
    funding_carry = -fundings.rolling(3).mean().fillna(0.0)

    # Standardize factors cross-sectionally
    z_kalman = cross_sectional_zscore(kalman_velocities)
    z_kama = cross_sectional_zscore(kama_distances)
    z_carry = cross_sectional_zscore(funding_carry)

    composite_directional_score = 0.40 * z_kalman + 0.35 * z_kama + 0.25 * z_carry

    # 4. Inverse-volatility risk parity sizing
    annual_vol = asset_returns.rolling(20).std() * np.sqrt(365.25)
    inv_vol = (1.0 / annual_vol.replace(0.0, np.nan)).fillna(0.0)

    # Rank top assets
    ranks = composite_directional_score.rank(axis=1, ascending=False)
    selected_mask = (ranks <= top_assets_count).astype(np.float64)

    raw_trend_weights = selected_mask * inv_vol
    sum_trend = raw_trend_weights.sum(axis=1).replace(0.0, np.nan)
    normalized_trend_weights = raw_trend_weights.div(sum_trend, axis=0).fillna(0.0)

    # Macro regime filter (BTC > SMA50)
    macro_reference = "BTCUSDT" if "BTCUSDT" in closes.columns else asset_names[0]
    macro_sma = closes[macro_reference].rolling(macro_window).mean()
    macro_gate = (closes[macro_reference] > macro_sma).astype(np.float64)

    trend_leg_weights = normalized_trend_weights.multiply(macro_gate, axis=0) * gross_exposure

    # 5. Larry Connors Capitulation Flush Reversion Engine
    rsi_frames = pd.DataFrame(index=closes.index, columns=asset_names, dtype=np.float64)
    for asset in asset_names:
        rsi_frames[asset] = compute_rsi(closes[asset], window=flush_window)

    macro_bull = closes.gt(closes.rolling(macro_window).mean())
    flush_signal = (rsi_frames < flush_thresh) & macro_bull

    raw_flush_weights = flush_signal.astype(np.float64) * inv_vol
    sum_flush = raw_flush_weights.sum(axis=1).replace(0.0, np.nan)
    normalized_flush_weights = raw_flush_weights.div(sum_flush, axis=0).fillna(0.0)
    flush_leg_weights = normalized_flush_weights * gross_exposure

    # 6. Synthesize Dual-Engine: (1 - flush_share) * Trend + (flush_share) * Flush
    combined_weights = (1.0 - flush_share) * trend_leg_weights + flush_share * flush_leg_weights

    # 7. Robert Carver Inertia Deadband churn filter
    buffered_weights = apply_inertia_deadband(combined_weights, tolerance=rebalance_tolerance)

    # 8. Strictly Causal Execution Lag: Decisions at close t fill at bar t+1
    causal_executed_weights = buffered_weights.shift(1).fillna(0.0)

    # Build VectorBT Portfolio
    portfolio = vbt.Portfolio.from_orders(
        close=closes,
        size=causal_executed_weights,
        size_type="targetpercent",
        fees=fee_rate,
        slippage=slippage,
        freq=timeframe,
        init_cash=initial_cash,
        cash_sharing=True,
        **kwargs,
    )

    return portfolio
