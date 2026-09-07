#!/usr/bin/env python3
"""
Risk Parity Portfolio Strategy

Multi-asset portfolio construction using inverse volatility weighting
with monthly rebalancing.

Logic:
    1. Calculate rolling volatility per asset
    2. Compute inverse-volatility weights (long-only)
    3. Normalize weights to sum to 1.0
    4. Rebalance monthly (NaN fill between rebalance dates)

Parameters:
    - vol_lookback: Rolling window for volatility (default: 60)
    - rebalance_freq: Rebalancing frequency (default: "M" for monthly)
    - initial_cash: Starting capital (default: 100000)
    - fee: Transaction fee percentage (default: 0.001)
"""

import pandas as pd
import vectorbt as vbt
import numpy as np
from typing import Dict, Any

from vectorflow.core.data_loader import to_close_panel


def compute_inverse_volatility_weights(
    close: pd.DataFrame, vol_lookback: int = 60
) -> pd.DataFrame:
    """Compute inverse-volatility weights (long-only, sums to 1.0)."""
    returns = close.pct_change()
    rolling_vol = returns.rolling(vol_lookback).std()

    inv_vol = 1.0 / rolling_vol.replace(0, np.nan)

    row_sum = inv_vol.sum(axis=1)
    weights = inv_vol.div(row_sum, axis=0)

    # SHIFT to avoid lookahead bias - use yesterday's weights to trade today
    return weights.shift(1).fillna(0)


def create_portfolio(
    data: pd.DataFrame,
    params: Dict[str, Any] = None,
    **kwargs,
) -> vbt.Portfolio:
    """
    Create a VectorBT Portfolio for the Risk Parity strategy.

    Args:
        data: DataFrame of close prices (multi-asset) or OHLCV DataFrame
        params: Strategy parameters
        **kwargs: Additional arguments passed to from_orders

    Returns:
        VectorBT Portfolio object
    """
    if params is None:
        params = {}

    vol_lookback = params.get("vol_lookback", 60)
    rebalance_freq = params.get("rebalance_freq", "M")
    initial_cash = params.get("initial_cash", 100000)
    fee = params.get("fee", 0.001)
    freq = params.get("freq", "1d")

    # Normalize any supported shape (single OHLCV frame, wide panel, or dict) to a close panel
    close = to_close_panel(data)

    # Compute raw weights on every bar
    raw_weights = compute_inverse_volatility_weights(close, vol_lookback)

    # Build rebalance mask — first bar of each period
    rb_mask = ~close.index.to_period(rebalance_freq).duplicated()

    # NaN everywhere except rebalance dates (NaN = hold current position)
    rb_size = np.full_like(raw_weights.values, np.nan, dtype=np.float64)
    rb_size[rb_mask, :] = raw_weights.values[rb_mask, :]

    rb_size_df = pd.DataFrame(rb_size, index=close.index, columns=close.columns)

    # Create portfolio with proper multi-asset settings
    portfolio = vbt.Portfolio.from_orders(
        close=close,
        size=rb_size_df,
        size_type="targetpercent",
        group_by=True,
        cash_sharing=True,
        call_seq="auto",
        init_cash=initial_cash,
        fees=fee,
        freq=freq,
        **kwargs,
    )

    return portfolio
